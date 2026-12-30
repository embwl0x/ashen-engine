"""A shutter laid out at a few times. The card makes the rows at any time between them.

Laying out a pose costs this side far more than drawing it. A span lays out three poses, at the opening, the middle and
the closing of the shutter, keeps their rows on the card and fills in any time between by a curve through the three.
More poses, an odd number of them, make one curve for each pair of stretches. A thing that keeps its own points and only
moves as a whole goes by its matrix, so that it turns and is not squeezed.

    span = renderer.span([(scene, camera), ...], times, curves=[(-.5, 0, .5), ...], height=dots)
    renderer.submit(((span.at(u), None) for u in times_of_the_samples), frame_time)

A curve through three poses can miss what turns sharply. So more poses can be laid out than a curve goes through, and the
others check it. The first of `curves` whose rows filled in at those other times lie within a dot of theirs, in a picture
`dots` high, and look alike serves, and span.times says which. Where none does, span raises Unlike.

Of the lens, only the place and aim of the camera and what it takes in follow from the rows. The focus, the aperture and
the time of the surfaces go along the same curve for every time between, and the other poses check the focus and the
aperture too: span.lens(time) is the scene as it is drawn then. What else a pose says about the picture and is not
checked here must be the same in all poses. Lamps, sun, sky and fog are for the caller to compare.

All the laid out poses stay on the card. Where they would take more than ASHEN_THREE_POSES_MIB (2048 unless set), more
than the card says it has free, or the card refuses, span raises Unlike and gives the memory back.

The poses must lay out the same rows, in the same order: the same parts and corners, and nothing but places, normals,
colours and openness that change. When they do not, span raises Unlike and the poses have to be made one by one. A blink,
a cut or a touch that starts within the shutter does not follow a curve. Only the caller can know that."""
from copy import copy
import ctypes as ct
from dataclasses import replace
from functools import cache
from numbers import Real
import os

import moderngl
import numpy as np
from scipy.spatial.transform import Rotation

MOVES = 13                  # numbers of a row that follow the curve: point, normal, colour, the finish, reflection and glow
KEPT = (11, 14, 15)         # codes among the first sixteen. Numbers from the sixteenth on say what a part is, too
PIECE = 1 << 20             # rows that one dispatch takes
MOST = 2048                 # MiB of card memory the kept poses may take, unless ASHEN_THREE_POSES_MIB says
SPARE = 512 << 20           # left free for everything else, where the card says what is free
SAME = ("all_sharp", "lens_even", "reflection_z", "area_radius", "softness", "panels", "world")   # what a pose says beside its rows

SHADER = """#version 430
layout(local_size_x=64) in;
layout(std430, binding=0) buffer Rows { uint rows[]; };
layout(std430, binding=1) buffer Still { float still[]; };
layout(std430, binding=2) buffer Offsets { float offsets[]; };
layout(std430, binding=3) buffer Low { uint low[]; };          // the rows of the three poses, `size` words a row
layout(std430, binding=4) buffer Mid { uint mid[]; };
layout(std430, binding=5) buffer High { uint high[]; };
layout(std430, binding=6) buffer Found { uint found; };
uniform uint count, base, width, size, streams;
uniform uint local_at;      // the column where a row's own coordinates start, or 0 where rows have none
uniform int job;            // 0 keeps a pose, 1 counts rows that two poses give other codes, 2 fills in a time, 3 turns a part,
                            // 4 counts rows that a filled in time draws elsewhere than a kept pose
uniform mat4 drawn_view, laid_view;
uniform vec2 half_picture;  // half the picture in dots
uniform float early, late;  // weights of the outer poses. The middle one has the rest
uniform mat3 turn;
uniform vec3 from_, to_;

const uint MOVES = %d, SEEN = 10u;                   // of a checked pose: the point, the colour, the finish, reflection and glow

uint words(uint i, uint k) {               // number k of what follows the curve in row i of the pose just loaded
    if (k < 11u) return rows[i*width+k];
    if (k < MOVES) return rows[i*width+k+1u];
    if (k < MOVES+4u) return floatBitsToUint(still[i*4u+k-MOVES]);
    if (k < MOVES+4u+3u*streams) return floatBitsToUint(offsets[i*3u+k-MOVES-4u]);
    return rows[i*width+local_at+k-(MOVES+4u+3u*streams)];
}

// Of a checked pose: the point, the colour, the finish, reflection and glow, and the row's own coordinates if it has them.
uint seen(uint c) { return c < 3u ? c : c < SEEN ? c+3u : MOVES+4u+3u*streams+c-SEEN; }

float filled(uint at) {
    float m = uintBitsToFloat(mid[at]);
    return m+early*(uintBitsToFloat(low[at])-m)+late*(uintBitsToFloat(high[at])-m);
}

void place(uint i, uint k, float value) {
    if (k < 11u) rows[i*width+k] = floatBitsToUint(value);
    else if (k < MOVES) rows[i*width+k+1u] = floatBitsToUint(value);
    else if (k < MOVES+4u) still[i*4u+k-MOVES] = value;
    else if (k < MOVES+4u+3u*streams) offsets[i*3u+k-MOVES-4u] = value;
    else rows[i*width+local_at+k-(MOVES+4u+3u*streams)] = floatBitsToUint(value);
}

void main() {
    if (gl_GlobalInvocationID.x >= count) return;
    uint i = base+gl_GlobalInvocationID.x, own = local_at == 0u ? 0u : 3u;
    uint moving = MOVES+4u+3u*streams+own;
    if (job == 0) {
        for (uint k = 0u; k < moving; ++k) low[i*size+k] = words(i, k);
        uint h = 2166136261u;
        for (uint c = 11u; c < width; ++c)
            if ((c == 11u || c >= 14u) && (local_at == 0u || c < local_at)) h = (h^rows[i*width+c])*16777619u;
        low[i*size+moving] = h;
    } else if (job == 4) {
        vec4 a = drawn_view*vec4(uintBitsToFloat(uvec3(words(i, 0u), words(i, 1u), words(i, 2u))), 1.0);
        vec4 b = laid_view*vec4(uintBitsToFloat(uvec3(low[i*size], low[i*size+1u], low[i*size+2u])), 1.0);
        // What lies well outside the picture does not count, nor what lies behind the lens in both.
        bool inside = b.w > 1e-6 && all(lessThan(abs(b.xy), vec2(1.2*b.w))) || a.w > 1e-6 && all(lessThan(abs(a.xy), vec2(1.2*a.w)));
        bool off = inside && (a.w <= 1e-6 || b.w <= 1e-6 || length((a.xy/a.w-b.xy/b.w)*half_picture) > 1.0);
        for (uint c = 3u; c < SEEN+own; ++c) {
            float x = uintBitsToFloat(words(i, seen(c))), y = uintBitsToFloat(low[i*size+seen(c)]);
            off = off || abs(x-y) > (c < SEEN ? .02*max(abs(x), abs(y)) : 0.0)+.004;
        }
        if (off) atomicAdd(found, 1u);
    } else if (job == 1) {
        if (low[i*size+moving] != mid[i*size+moving]) atomicAdd(found, 1u);
    } else if (job == 2) {
        for (uint k = 0u; k < moving; ++k) place(i, k, filled(i*size+k));
        vec3 n = vec3(filled(i*size+3u), filled(i*size+4u), filled(i*size+5u));
        float was = length(uintBitsToFloat(uvec3(mid[i*size+3u], mid[i*size+4u], mid[i*size+5u])));
        if (was > 0.0 && length(n) > 0.0) {
            n = normalize(n)*was;
            for (uint c = 0u; c < 3u; ++c) rows[i*width+3u+c] = floatBitsToUint(n[c]);
        }
    } else {
        vec3 p = uintBitsToFloat(uvec3(mid[i*size], mid[i*size+1u], mid[i*size+2u]));
        vec3 n = uintBitsToFloat(uvec3(mid[i*size+3u], mid[i*size+4u], mid[i*size+5u]));
        p = turn*(p-from_)+to_;
        n = turn*n;
        for (uint c = 0u; c < 3u; ++c) {
            rows[i*width+c] = floatBitsToUint(p[c]);
            rows[i*width+3u+c] = floatBitsToUint(n[c]);
        }
        for (uint s = 0u; s < streams; ++s) {
            uint at = i*size+MOVES+4u+3u*s;
            vec3 o = turn*uintBitsToFloat(uvec3(mid[at], mid[at+1u], mid[at+2u]));
            for (uint c = 0u; c < 3u; ++c) offsets[i*3u+c] = o[c];
        }
    }
}
""" % MOVES


class Unlike(ValueError):
    """The poses cannot be filled in between."""


@cache
def _integers():
    try:
        library = ct.CDLL("libOpenGL.so.0")
    except OSError:
        library = ct.CDLL("libGL.so.1")
    library.glGetIntegerv.restype, library.glGetIntegerv.argtypes = None, (ct.c_uint, ct.POINTER(ct.c_int))
    return library.glGetIntegerv


def free(ctx):
    """Bytes of memory the card of the current context has free, none of it too, or None where its driver does not say."""
    for extension, name in (("GL_NVX_gpu_memory_info", 0x9049), ("GL_ATI_meminfo", 0x87FB)):
        if extension in ctx.extensions:
            said = (ct.c_int*4)(-1)                  # one gives one number, the other four, the first of which counts
            try:
                _integers()(name, said)
            except (OSError, AttributeError):        # no library to ask through
                return None
            if said[0] >= 0:                         # else the driver wrote nothing
                return said[0]*1024
    return None


def room(ctx, held, ask=True):
    """Bytes that kept poses may take on the card, of which they hold `held` already. `ask` the driver what is free."""
    most = int(os.environ.get("ASHEN_THREE_POSES_MIB") or MOST) << 20
    spare = free(ctx) if ask else None
    return most if spare is None else min(most, spare+held-SPARE)


def _alike(a, b):
    """Whether two values are the same, numbers to within a hundredth."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(_alike(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        return np.shape(a) == np.shape(b) and all(_alike(x, y) for x, y in zip(a, b))
    if isinstance(a, Real) and isinstance(b, Real):
        return abs(float(a)-float(b)) <= .01*max(abs(float(a)), abs(float(b)))+1e-4
    return type(a) is type(b) and a == b


class Frame:
    """A time within a span, for Renderer.submit to draw."""
    def __init__(self, span, time):
        self.span, self.time = span, time


def weights(times, time):
    """The three of `times` whose curve gives `time`, and the weights of the outer two. The times are odd in number, and
    each pair of stretches has a curve of its own."""
    first = 0
    while first+3 < len(times) and time > times[first+2]:
        first += 2
    a, b, c = times[first:first+3]
    return first, (time-b)*(time-c)/((a-b)*(a-c)), (time-a)*(time-b)/((c-a)*(c-b))


def _curve(values, times, time):
    first, early, late = weights(times, time)
    low, mid, high = (np.asarray(v, float) for v in values[first:first+3])
    return mid+early*(low-mid)+late*(high-mid)


class Span:
    """See the module. `poses` are (scene, camera) at `times`, ascending."""

    def __init__(self, renderer, poses, times, shadows=True, curves=None, height=None):
        times = [float(t) for t in times]
        curves = [times] if curves is None else [[float(t) for t in curve] for curve in curves]
        if len(poses) != len(times) or sorted(set(times)) != times:
            raise ValueError("Give poses and their times in order")
        middle = curves[0][len(curves[0])//2] if curves and curves[0] else None
        for curve in curves:
            if len(curve) < 3 or not len(curve) % 2 or sorted(set(curve)) != curve or not set(curve) <= set(times):
                raise ValueError("A curve goes through an odd number of the posed times, three or more, in order")
            if curve[len(curve)//2] != middle:
                raise ValueError("All curves have the same pose in their middle, which is the one that is drawn")
        if renderer.ctx.version_code < 430:
            raise Unlike("This OpenGL has no compute shaders")
        self.renderer, self.now = renderer, None
        cameras = self.cameras = [camera for _, camera in poses]
        self.scenes = [scene for scene, _ in poses]
        for name in SAME:
            if not all(_alike(getattr(scene, name, None), getattr(self.scenes[0], name, None)) for scene in self.scenes[1:]):
                raise Unlike(f"the poses differ in {name}")
        lenses = [self._opening(scene, camera) for scene, camera in poses]
        if any(radius for radius, _ in lenses) and len({getattr(scene, "focus_m", None) is None for scene in self.scenes}) > 1:
            raise Unlike("the focus is found another way in one pose than in another")
        self.posed = times
        if renderer._between is None:
            renderer._between = renderer._keep(renderer.ctx.compute_shader(SHADER))
        self.program = renderer._between
        self.kept, metas = [None]*len(times), [None]*len(times)
        center = times.index(middle)
        # The middle pose is loaded last: its buffers are the ones that are filled in and drawn.
        for k in [i for i in range(len(times)) if i != center]+[center]:
            metas[k] = self._lay_out(k, shadows)
        self._compare(metas, center)
        for curve in curves:
            at = [times.index(t) for t in curve]
            self._use(curve, at, cameras, metas)
            renderer._span = self               # from here on the rows can be filled in
            stray, blurred = 0, False
            for k in range(len(times)):
                if not stray and not blurred and k not in at:
                    blurred = self._blurred(times[k], cameras[k], lenses[k], height or renderer.height)
                    if not blurred:
                        stray = self._check(times[k], cameras[k], self.kept[k], height or renderer.height)
            if not stray and not blurred:
                return
        renderer._span = None
        raise Unlike("the focus does not follow a curve through the poses" if blurred else
                     f"{stray} rows stray from a curve through the poses")

    def _opening(self, scene, camera):
        """The radius of the opening in metres and how far away is sharp, as the renderer takes them for a pose."""
        r = self.renderer
        aperture = getattr(scene, "aperture_mm", 0) if r._aperture is None else r._aperture
        if r._auto_aperture and getattr(scene, "all_sharp", False):
            aperture = 0
        focus = r._focus or getattr(scene, "focus_m", None)
        return .0005*aperture, focus or float(np.linalg.norm(np.subtract(camera.target, camera.eye)))

    def _blurred(self, time, camera, lens, height):
        """Whether the focus and opening along the curve blur a dot or more apart from those of the pose of that time."""
        radius, focus = self._opening(self.lens(time), self.camera(time))
        true_radius, true_focus = lens
        dots = height/(2*np.tan(np.radians(camera.fov)/2))
        return dots*(abs(radius/focus-true_radius/true_focus)+abs(radius-true_radius)/true_focus) > 1

    def lens(self, time):
        """The scene that is drawn at a time: the middle pose, with its focus, aperture and surfaces moved along."""
        moved = {}
        for name, least in (("focus_m", .001), ("aperture_mm", 0), ("surface_time", None)):
            values = [getattr(scene, name, None) for scene in self.scenes]
            if any(v is None for v in values) or all(v == values[0] for v in values):
                continue
            value = float(_curve([values[self.posed.index(t)] for t in self.times], self.times, time))
            moved[name] = value if least is None else max(least, value)
        if not moved:
            return self.scene
        scene = copy(self.scene)
        vars(scene).update(moved)
        return scene

    def _lay_out(self, k, shadows):
        """Lay out one pose, take down what must not differ and keep what follows the curve on the card."""
        from .renderer import mirror
        r = self.renderer
        scene, camera = self.scenes[k], self.cameras[k]
        geometry = r._geometry(scene, shadows, camera, shown=mirror(scene, camera.eye))
        if geometry.errors is not None:
            raise Unlike("a pose is so far off that float32 rows lose too much")
        if getattr(geometry, "card", None):
            raise Unlike("the card bends it already")
        if geometry.vertices is None:               # one still scene for all poses, which is laid out once and stays on the card
            raise Unlike("nothing moves but the camera")
        meta = {name: getattr(geometry, name) for name in
                ("sizes", "starts", "casts", "light", "glass", "shiny", "untraced", "smoky", "city", "grow", "matter", "land",
                 "paint", "caster_paint", "solid", "tints", "shades", "local", "data", "nature", "recipes", "glass_levels",
                 "picture_levels")}
        meta["life"] = dict(geometry.life)
        meta["index"] = None if geometry.index is None else geometry.index.copy()
        meta["extra"] = None if geometry.extra is None else geometry.extra.copy()
        meta["paints"] = [id(p) for p in geometry.paints]
        meta["batches"] = [id(b) for b in geometry.batches]
        meta["rows"] = geometry.vertices.shape
        count, width = meta["rows"]
        streams = len(geometry.strands)
        size = MOVES+4+3*streams+1+(3 if geometry.local else 0)
        held = sum(buffer.size for buffer in r._keys.values())
        # llvmpipe answers to the same names with numbers that mean nothing.
        if len(self.kept)*count*size*4+count*16 > room(r.ctx, held, not r._software):
            raise Unlike("no room on the card for the poses")
        placed, bounds = geometry.placed, geometry.bounds
        r._load(geometry)
        vertices, still, offsets = r._buffers
        if vertices is None or len(offsets) > 1:
            raise Unlike("a pose has no rows, or more than one stream of offsets")
        meta["streams"] = len(offsets), still is not None
        own = 3 if geometry.local else 0
        size = MOVES+4+3*len(offsets)+1+own
        key = self.kept[k] = r._key(k, count*size*4)
        if still is None:
            still = r._key("still", count*16)       # nothing lives here, and the shader reads and writes four numbers a row anyway
        self._over(0, count, width, size, len(offsets), [vertices, still, *offsets[:1]], [key], local=own)
        if r.ctx.error == "GL_OUT_OF_MEMORY":       # some drivers give the memory only once it is written to
            raise Unlike("no room on the card for the poses")
        meta.update(geometry=geometry, placed=placed, bounds=bounds, buffers=(vertices, still, offsets), size=size)
        return meta

    def _compare(self, metas, center):
        mid = metas[center]
        count, width = mid["rows"]
        size = mid["size"]
        for k, meta in enumerate(metas):
            if k == center:
                continue
            for name, one in mid.items():
                if name in ("geometry", "placed", "bounds", "buffers", "size"):
                    continue
                if not _same(one, meta[name]):
                    raise Unlike(f"the poses lay out other rows: their {name} differ")
        found = self.renderer.ctx.buffer(np.zeros(1, "u4"))
        for k in range(len(metas)):
            if k != center:
                self._over(1, count, width, size, mid["streams"][0], [None, None, None], [self.kept[k], self.kept[center]], found,
                           local=3 if mid["local"] else 0)
        differ = int(np.frombuffer(found.read(), "u4")[0])
        found.release()
        if differ:
            raise Unlike(f"the poses give {differ} rows other codes")

    def _use(self, times, at, cameras, metas):
        """Take the curve through the poses numbered `at`, which were posed at these times."""
        self.times, self.now, self.center = times, None, len(at)//2
        self.keys, self.cameras = [self.kept[k] for k in at], [cameras[k] for k in at]
        chosen = [metas[k] for k in at]
        self._turning(chosen)
        self._frame(chosen, metas, self.scenes[at[self.center]])

    def _check(self, time, camera, key, height):
        """Fill in one time and count the rows that the pose kept for then draws elsewhere or in another colour."""
        r, program = self.renderer, self.program
        self.lay(time)
        vertices, still, offsets = self.buffers
        aspect = r.width/r.height
        for name, seen in (("drawn_view", self.camera(time)), ("laid_view", camera)):
            program[name].write(seen.matrix(aspect).T.astype("f4").tobytes())          # by columns
        program["half_picture"].value = (height*aspect/2, height/2)
        found = r.ctx.buffer(np.zeros(1, "u4"))
        self._over(4, self.rows, self.width, self.size, self.streams, [vertices, still, *offsets[:1]], [key], found, local=self.own)
        stray = int(np.frombuffer(found.read(), "u4")[0])
        found.release()
        return stray

    def _turning(self, metas):
        """The parts that keep their points and go as a whole, with what turns and carries them in each pose."""
        self.turning = []
        for j, (item, start, rows) in enumerate(metas[self.center]["placed"]):
            others = [meta["placed"][j][0] for meta in metas]
            points = getattr(item.mesh, "positions", None)
            if not rows or hasattr(item.mesh, "rest") or any(o.mesh.positions is not points for o in others):
                continue
            inverse = np.linalg.inv(np.asarray(item.transform, float))
            deltas = [np.asarray(o.transform, float) @ inverse for o in others]
            if all(np.abs(d-np.eye(3)).max() < 1e-9 for d in deltas):
                continue                    # it only moves along, and its points follow the curve exactly
            if all(np.abs(d @ d.T-np.eye(3)).max() < 1e-5 and np.linalg.det(d) > 0 for d in deltas):
                self.turning.append((start, rows, [Rotation.from_matrix(d).as_rotvec() for d in deltas],
                                     [np.asarray(o.position, float) for o in others]))

    def _frame(self, metas, every, scene):
        """What is drawn: the middle pose, with bounds and sun maps that hold the parts at any time."""
        from .renderer import _Sun
        mid = metas[self.center]
        self.geometry = copy(mid["geometry"])
        self.scene, self.buffers = scene, mid["buffers"]
        self.rows, self.width = mid["rows"]
        self.streams, self.own, self.size = mid["streams"][0], 3 if mid["local"] else 0, mid["size"]
        if self.geometry.sun is None:
            return
        low, high = (np.stack([meta["bounds"][side] for meta in metas]) for side in (0, 1))
        # A curve through three places goes past them by at most an eighth of how much it bends.
        bend = sum((np.abs(v[0:-2:2]-2*v[1:-1:2]+v[2::2]).max(0)/8 for v in (low, high)))
        low, high = (np.stack([meta["bounds"][side] for meta in every]) for side in (0, 1))
        low, high = low.min(0)-bend, high.max(0)+bend
        spheres = np.column_stack(((low+high)/2, np.linalg.norm(high-low, axis=1)/2)).astype(float)
        casts = self.geometry.casts
        pick = slice(None) if casts.all() else casts
        self.geometry.spheres = spheres
        self.geometry.sun = _Sun(low[pick].min(axis=0), high[pick].max(axis=0), spheres[pick], self.geometry.sizes[pick]/3)

    def _over(self, job, count, width, size, streams, rows, keys, found=None, local=0):
        """Run one job of the shader over `count` rows, in pieces that fit a block of the card."""
        r, program = self.renderer, self.program
        program["job"].value = job
        for name, value in (("width", width), ("size", size), ("streams", streams), ("local_at", local and width-local)):
            if name in program:
                program[name].value = value
        piece = min(PIECE, r.ctx.info["GL_MAX_SHADER_STORAGE_BLOCK_SIZE"]//(4*max(width, size)))//64*64
        for base in range(0, count, piece):
            n = min(piece, count-base)
            program["count"].value = n
            program["base"].value = 0           # each piece is bound from its own place
            for slot, buffer, words in zip((0, 1, 2), rows, (width, 4, 3)):
                if buffer is not None:
                    buffer.bind_to_storage_buffer(slot, offset=base*words*4, size=n*words*4)
            for slot, buffer in zip((3, 4, 5), keys):
                buffer.bind_to_storage_buffer(slot, offset=base*size*4, size=n*size*4)
            if found is not None:
                found.bind_to_storage_buffer(6)
            program.run((n+63)//64)
        r.ctx.memory_barrier(moderngl.SHADER_STORAGE_BARRIER_BIT)

    def at(self, time):
        if not self.times[0] <= time <= self.times[-1]:
            raise ValueError("A span holds only the times between its first pose and its last")
        return Frame(self, float(time))

    def camera(self, time):
        """The camera at a time, along the same curve as the rows."""
        values = {name: _curve([getattr(c, name) for c in self.cameras], self.times, time)
                  for name in ("eye", "target", "fov", "near", "far", "roll") if hasattr(self.cameras[0], name)}
        return replace(self.cameras[self.center], **{k: tuple(map(float, v)) if v.ndim else float(v) for k, v in values.items()})

    def lay(self, time):
        """Fill the buffers that are drawn with the rows of `time`, and give what draws them."""
        r = self.renderer
        if r._loaded is not self.geometry:
            if self.now is not None or r._span is not self:
                raise RuntimeError("Another pose was drawn since this span was laid out")
            r._loaded = self.geometry
            r._geometry_key = None              # the buffers no longer hold the pose that was loaded
        if time == self.now:
            return self.geometry
        vertices, still, offsets = self.buffers
        first, early, late = weights(self.times, time)
        rows = [vertices, still, *offsets[:1]]
        keys = self.keys[first:first+3]
        for name, value in (("early", early), ("late", late)):
            self.program[name].value = value
        self._over(2, self.rows, self.width, self.size, self.streams, rows, keys, local=self.own)
        for start, count, turns, places in self.turning:
            middle = self.keys[self.center]
            turn = Rotation.from_rotvec(_curve(turns, self.times, time)).as_matrix()
            self.program["turn"].write(turn.T.astype("f4").tobytes())          # by columns
            self.program["from_"].value = tuple(places[self.center])
            self.program["to_"].value = tuple(_curve(places, self.times, time))
            self._turn(start, count, self.size, rows, middle)
        # Drawn from, and whatever else takes the rows with the same context may copy them out first.
        r.ctx.memory_barrier(moderngl.VERTEX_ATTRIB_ARRAY_BARRIER_BIT | moderngl.SHADER_STORAGE_BARRIER_BIT | moderngl.BUFFER_UPDATE_BARRIER_BIT)
        r._sunlit = r._lamplit = None
        self.now = time
        return self.geometry

    def _turn(self, start, count, size, rows, key):
        program = self.program
        program["job"].value = 3
        for slot, buffer in zip((0, 1, 2), rows):
            buffer.bind_to_storage_buffer(slot)
        key.bind_to_storage_buffer(4)
        for base in range(start, start+count, PIECE):
            n = min(PIECE, start+count-base)
            program["count"].value, program["base"].value = n, base
            program.run((n+63)//64)
        self.renderer.ctx.memory_barrier(moderngl.SHADER_STORAGE_BARRIER_BIT)


def _same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    return a == b
