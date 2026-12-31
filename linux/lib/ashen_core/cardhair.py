"""Sculptures bent and laid out on the card, with compute shaders. See hair.glsl.

On only with a context of OpenGL 4.3 or newer: ASHEN_CARD_HAIR=1 for hair and ASHEN_CARD_FACES=1 for large parts with
faces, such as thick hair or clothes, of ASHEN_CARD_FROM points and more (2 million unless set). ASHEN_CARD_KEEP is
how many MiB of parts at rest stay on the card (2048 unless set). With ASHEN_CARD_SHAPES=1 the card also adds shapes such
as a smile to the parts it takes; else this side mixes them. With ASHEN_CARD_SKIN=1 as well as ASHEN_CARD_FACES=1 it
also takes large skin: the lips are measured on the card and it hands back the skin around the eyes, where the lids are
found. Eyes, and skin without that setting, stay on this side. Everything else goes the usual way, as it does when this
is off. The pictures differ from the usual way only in the last bits of
the numbers, and the same card gives the same picture every time."""
from copy import copy
import ctypes as ct
from functools import cache
from operator import is_
import os
from pathlib import Path
from types import SimpleNamespace
import weakref

import moderngl
import numpy as np

SOURCE = Path(__file__).with_name("hair.glsl")
# Moving and Look in hair.glsl. Shapes and folds give a part new points; the rest of each row stays on the card.
MOVING = np.dtype([("point", "f4", 3), ("open", "f4"), ("normal", "f4", 3), ("pad", "f4")])
LOOK = np.dtype([("bind", "u4", 9), ("surface", "f4", 6), ("still", "f4", 3), ("spare", "f4", 2)])
CHANGE = np.dtype([("at", "u4"), ("push", "f4", 3), ("tilt", "f4", 3), ("tint", "f4", 3)])      # Change in hair.glsl
AROUND = .02             # metres around the eyes at rest within which a skin is read back for the lids
PIECE = 1 << 20          # rows that one dispatch takes, fewer where the card allows only smaller blocks
KEPT = 2 << 30           # bytes of rows and points at rest that stay on the card
FACES = 2_000_000        # points from which a part with faces is worth bending on the card; small ones cost little here
ENDS = np.array([0x7fffffff]*3+[-0x80000000]*3, "i4")
# copy_buffer and read see what shaders wrote only after this barrier, and a following dispatch after the other one.
# https://registry.khronos.org/OpenGL-Refpages/gl4/html/glMemoryBarrier.xhtml
BARRIERS = moderngl.BUFFER_UPDATE_BARRIER_BIT | moderngl.SHADER_STORAGE_BARRIER_BIT


def wanted():
    return "1" in (os.environ.get("ASHEN_CARD_HAIR"), os.environ.get("ASHEN_CARD_FACES"))


@cache
def _flush():
    try:
        library = ct.CDLL("libOpenGL.so.0")
    except OSError:
        library = ct.CDLL("libGL.so.1")
    library.glFlush.restype, library.glFlush.argtypes = None, ()
    return library.glFlush


def _sent():
    """Send the card the commands a driver may still hold back, so that it starts on them at once."""
    _flush()()


def mixable(rest, card):
    """The part as it was made, where `card` adds the shapes of `rest` to it itself, else None."""
    from studio.shapes import Formed
    if not (card.shapes and isinstance(rest, Formed) and ("changes" in vars(rest) or hasattr(type(rest), "card_changes"))
            and getattr(rest, "alive", 0) != 11):
        return None
    base = rest.base
    return None if isinstance(base, Formed) else base


def _changes(formed):
    """The shapes of a part as (how much, points, steps, normals, colours). A kind of Formed that keeps them its own way
    gives them by card_changes; the arrays of a shape have to be the same ones from pose to pose."""
    return formed.card_changes() if hasattr(type(formed), "card_changes") else formed.changes


def _lacking(normals):
    """The points whose normal gives them no side."""
    return np.flatnonzero(~(np.einsum("ij,ij->i", normals, normals) > 1e-12))


def _turned(lacking, changes):
    """Those of the points without a side that a shape turns, so that they have one once it is mixed in."""
    from studio.shapes import shared
    some = np.zeros(len(lacking), bool)
    for much, at, _, tilt, _ in changes:
        if tilt is not None and much and len(at):
            k, i = shared(lacking, at)
            some[k] |= (np.asarray(tilt)[i] != 0).any(1)
    return lacking[some]


def proxy(mesh, card=None):
    """A posed mesh that stays at rest on this side. The card bends it while the rows are laid out."""
    from studio.flatten import once_for
    rest, formed, changes = mesh.rest, None, None
    # What moves points before the bones do, such as an elbow: each run of rows in `looks` and how much of it.
    acts = [(much, (rows := mesh.rest.looks[start:start+size])["at"], rows["p"]) for start, size, much in getattr(mesh, "amounts", ())]
    if card is not None and (base := mixable(mesh.rest, card)) is not None:
        rest, formed = base, rest       # the card adds its shapes to the part as it was made
    rest.positions, rest.normals        # a shaped part makes them on first use: on itself, so that every pose shares them
    out = copy(rest)
    out.still = getattr(rest, "still", rest.positions)
    if formed is not None:
        rest.surface                    # on the part, as its points and normals
        out.__dict__["surface"] = rest.surface
        out.__dict__.pop("open", None)
        if "open" in vars(formed):
            out.open = formed.open
        out.mixes = changes = _changes(formed)
        out.rest_normals = rest.normals         # what the card mixes from
        # The rows are laid out by which points lack a side, and a shape can give one to a point of the part at rest.
        if len(lacking := once_for(rest.normals, _lacking)) and len(turned := _turned(lacking, changes)):
            out.__dict__["normals"] = card.sided(rest.normals, turned)
    out.acts = acts
    out.card = rest, np.ascontiguousarray(mesh.bones, "f4"), mesh.bind
    return out


def takes(item, card):
    """Whether `card` may bend this part: hair by itself or a large part with faces, near enough that float32 keeps it."""
    from studio.bones import MARK as LEANS, Bent
    from studio.curtain import ending
    from studio.flatten import finishes
    from .deform import sculpted
    mesh = item.mesh
    if not isinstance(mesh, Bent) or "bind" in vars(mesh) or hasattr(item, "records") or getattr(item, "count", 1) != 1:
        return False
    if finishes(mesh):
        return False                                    # several materials in one part are inked on the processor
    rest = mesh.rest
    # hair.glsl does not bend these: pictured light, a join of arms and trunk, a lean to the side a camera sees, rows of a
    # curtain behind the bones, and a finish that a shot chose for a part. Points moved ahead of the bones it adds to parts
    # with faces; hair that has them stays here.
    if (getattr(mesh, "amounts", ()) and (not card.mix or getattr(rest, "alive", 0) == 11)
            or getattr(mesh, "lit", False) or getattr(rest, "join", None) is not None
            or getattr(item, "finish_mask", 0) or mesh.bones[-1, 0, 0] == LEANS or ending(mesh.bones) is not None):
        return False
    if (base := mixable(rest, card)) is not None:
        rest = base
    alive = getattr(rest, "alive", 0)
    if getattr(rest, "paint", None) is not None or getattr(item.material, "matter", 0):
        return False
    if alive == 11:
        if not card.hair:
            return False
    elif alive not in ((0, 9, 12) if card.skin else (0, 12)) or not card.faces or len(rest.positions) < card.smallest or not sculpted(rest) or not card.holds(rest):
        return False
    bones, bind = mesh.bones, mesh.bind
    if bones.shape[1:] != (18, 4) or len(bind) != len(rest.positions) or bind.dtype.itemsize != 36 or card.top_bone(bind) >= len(bones):
        return False                                    # bent() says what is wrong
    return max(abs(float(x)) for x in item.position) < 128      # farther, the usual way keeps the bits float32 loses


class CardHair:
    @classmethod
    def made(cls, ctx):
        """None where the card cannot, and then everything goes the usual way."""
        if ctx.version_code < 430:
            return None
        return cls(ctx)

    def __init__(self, ctx):
        self.ctx = ctx
        self.hair, self.faces, self.shapes = (os.environ.get(f"ASHEN_CARD_{kind}") == "1" for kind in ("HAIR", "FACES", "SHAPES"))
        self.skin = self.faces and os.environ.get("ASHEN_CARD_SKIN") == "1"
        self.smallest = int(os.environ.get("ASHEN_CARD_FROM") or FACES)
        self.keeps = int(os.environ["ASHEN_CARD_KEEP"]) << 20 if os.environ.get("ASHEN_CARD_KEEP") else KEPT
        source = SOURCE.read_text()
        version, _, rest = source.partition("\n")
        build = lambda define: ctx.compute_shader(f"{version}\n#define {define}\n{rest}")
        self.program = ctx.compute_shader(source)
        self.bend, self.rows = (build("BEND_POINTS"), build("FACE_ROWS")) if self.faces else (None, None)
        self.mix = build("MIX") if self.shapes or self.faces else None
        self.pick = build("PICK") if self.skin else None
        self.limit = ctx.info.get("GL_MAX_SHADER_STORAGE_BLOCK_SIZE", 16 << 20)      # what OpenGL 4.3 guarantees
        self.piece = max(64, min(PIECE, self.limit//LOOK.itemsize//64*64))
        self.rest, self.held, self.pool, self.prints, self.slots, self.sides = {}, 0, {}, {}, {}, {}
        self.tops = {}
        self.ends = ctx.buffer(ENDS.tobytes())
        self.token, self.started = 0, None

    def top_bone(self, bind):
        """The last bone that the points of a part name. It reads an array once: whoever moves a point to another bone
        hands a new array."""
        found = self.tops.get(id(bind))
        if found is None or found[0]() is not bind:
            found = self.tops[id(bind)] = weakref.ref(bind), bind["bone"].max(initial=0)
            if len(self.tops) > 64:
                self.tops = {k: v for k, v in self.tops.items() if v[0]() is not None}
        return found[1]

    def holds(self, rest):
        """Whether the points of a part with faces and what meets where fit into blocks of this card."""
        points, corners = len(rest.positions), len(rest.corners)
        return max(points*LOOK.itemsize, (2*corners+points+1+max(points, corners))*4) <= self.limit

    def release(self):
        for _, buffers, _, _ in self.rest.values():
            for buffer in buffers:
                buffer.release()
        for buffer in self.pool.values():
            buffer.release()
        self.rest, self.pool, self.held, self.prints, self.slots, self.started, self.sides = {}, {}, 0, {}, {}, None, {}
        self.tops = {}
        self.ends.release()
        for program in (self.program, self.bend, self.rows, self.mix, self.pick):
            if program:
                program.release()

    def sided(self, normals, turned):
        """The normals with a side at the points `turned`, the same array for the same points, for the rows to be laid out."""
        key = id(normals), turned.tobytes()
        if key not in self.sides:
            out = normals.copy()
            out[turned] = 0, 0, 1
            out.setflags(write=False)
            self.sides[key] = normals, out
        return self.sides[key][1]

    def _buffer(self, name, size):
        """Room that a part keeps from pose to pose. All that changes with the pose, points and rows, is made here."""
        buffer = self.pool.get(name)
        if buffer is None or buffer.size != size:
            if buffer is not None:
                buffer.release()
            buffer = self.pool[name] = self.ctx.buffer(reserve=size)
        return buffer

    def _kept(self, make, parts, *numbers, told=None, slot=None):
        """What `make` uploads of some arrays. It stays on the card as long as the same arrays and numbers come, or with
        `told` the same contents it names. Holding the arrays keeps another from taking their place in memory, so who is
        who is enough to tell them apart. Of what comes to one `slot`, the points of one part, only the two newest stay."""
        key = make.__name__, *(map(id, parts) if told is None else told), *numbers
        if (found := self.rest.pop(key, None)) is None:
            content, buffers = make(*parts, *numbers)
            size = sum(buffer.size for buffer in buffers)
            found = content, buffers, size, parts
            self.held += size
        self.rest[key] = found                          # the newest last
        if slot is not None:
            newest = self.slots.setdefault(slot, [])
            if key in newest:
                newest.remove(key)
            newest.append(key)
        return found[0]

    def _print(self, array):
        """What an array holds. It is worked out once for each array, so a shape that makes the same bytes anew each time
        costs a reading of them and no upload."""
        from studio.clay import _at, _native
        found = self.prints.pop(id(array), None)
        if found is None:
            library = _native()
            library.ashen_print.restype = ct.c_uint64
            data = np.ascontiguousarray(array)
            found = array, (data.nbytes, library.ashen_print(_at(data), ct.c_int64(data.nbytes)))
        self.prints[id(array)] = found
        while len(self.prints) > 64:
            del self.prints[next(iter(self.prints))]
        return found[1]

    @staticmethod
    def _moving(positions, normals, at, share):
        """The points and normals of the rows `at`, open as `share` says or else all the way."""
        rows = np.empty((len(positions) if at is None else len(at), 8), "f4")
        pick = (lambda a: a) if at is None else (lambda a: a.take(at, axis=0))
        rows[:, 0:3], rows[:, 4:7], rows[:, 7] = pick(np.asarray(positions, "f4")), pick(np.asarray(normals, "f4")), 0
        rows[:, 3] = 1 if share is None else pick(np.asarray(share, "f4"))
        return rows

    @staticmethod
    def _look(bind, surface, still, at):
        """What the rows `at` keep while the points move."""
        points = len(still)
        surface = np.ascontiguousarray(surface, "f4").reshape(points, 6)
        bound = np.ascontiguousarray(bind).view("u4").reshape(points, 9)
        pick = (lambda a: a) if at is None else (lambda a: a.take(at, axis=0))
        rows = np.zeros(points if at is None else len(at), LOOK)
        rows["bind"], rows["surface"], rows["still"] = pick(bound), pick(surface), pick(np.asarray(still, "f4"))
        return rows

    def _change(self, at, push, tilt, tint, points):
        """One shape of a part: which points it changes and what it adds to each."""
        at = np.asarray(at)
        if at.min() < 0 or at.max() >= points:
            raise ValueError("A shape changes a point past the last vertex")
        rows = np.zeros(len(at), CHANGE)
        rows["at"] = at
        for name, values in (("push", push), ("tilt", tilt), ("tint", tint)):
            if values is not None:
                rows[name] = values
        buffer = self.ctx.buffer(rows)
        return buffer, [buffer]

    def _over(self, program, count):
        """Run `program` over `count` of its rows, in pieces."""
        for base in range(0, count, self.piece):
            n = min(self.piece, count-base)
            program["count"].value, program["base"].value = n, base
            program.run((n+63)//64)
        self.ctx.memory_barrier(moderngl.SHADER_STORAGE_BARRIER_BIT)

    def _mixed(self, name, rest, looks, changes, points):
        """The points, normals and colours of a part with its shapes added to it, as Formed in studio/shapes.py does.
        Each shape goes to the card once, and then only how much of it there is."""
        mixed = self._buffer(("mixed", *name), points*MOVING.itemsize)
        toned = self._buffer(("toned", *name), points*LOOK.itemsize)
        shapes = []
        for much, *parts in changes:
            if len(parts[0]):
                told = tuple(None if a is None else self._print(a) for a in parts)
                shapes.append((much, len(parts[0]), self._kept(self._change, parts, points, told=told), parts))
        for slot, buffer in ((0, rest), (7, looks), (5, mixed), (3, toned)):
            buffer.bind_to_storage_buffer(slot)
        tinted = any(parts[3] is not None for *_, parts in shapes)
        self.mix["turn_of"].value = 0
        self._over(self.mix, points)
        for much, count, buffer, (_, push, tilt, tint) in shapes:     # one after another, for sums in the same order
            buffer.bind_to_storage_buffer(6)
            self.mix["turn_of"].value, self.mix["much"].value = 1, float(np.float32(much))
            self.mix["pushes"].value, self.mix["tilts"].value, self.mix["tints"].value = push is not None, tilt is not None, tint is not None
            self._over(self.mix, count)
        self.mix["turn_of"].value, self.mix["tints"].value = 2, tinted
        self._over(self.mix, points)
        return mixed, toned

    def _acted(self, name, rest, looks, acts, points):
        """The points of a part moved as its `amounts` say, as bent() in deform.py does before the bones take them. The
        part at rest stays as it was, for the faces measure how far they stretch from it."""
        shapes = []
        for much, at, push in acts:
            if len(at):
                told = self._print(at), self._print(push), None, None
                shapes.append((much, len(at), self._kept(self._change, (at, push, None, None), points, told=told)))
        moved = self._buffer(("acted", *name), points*MOVING.itemsize)
        for slot, buffer in ((0, rest), (7, looks), (5, moved), (3, self._buffer(("untoned", *name), points*LOOK.itemsize))):
            buffer.bind_to_storage_buffer(slot)
        self.mix["turn_of"].value = 0
        self._over(self.mix, points)
        self.mix["turn_of"].value = 1
        self.mix["pushes"].value, self.mix["tilts"].value, self.mix["tints"].value = True, False, False
        for much, count, buffer in shapes:
            buffer.bind_to_storage_buffer(6)
            self.mix["much"].value = float(np.float32(much))
            self._over(self.mix, count)
        return moved

    def _pieces(self, rows_of, corners, first):
        """What `rows_of` gives for the point of each row, in pieces on the card."""
        points = np.asarray(corners) if first is None else np.asarray(corners)[first]
        pieces = []
        for a in range(0, len(points), self.piece):
            k = points[a:a+self.piece]
            pieces.append((len(k), self.ctx.buffer(rows_of(k))))
        return pieces, [buffer for _, buffer in pieces]

    def _hair_moving(self, positions, normals, share, corners, first):
        return self._pieces(lambda k: self._moving(positions, normals, k, share), corners, first)

    def _hair_look(self, bind, surface, still, corners, first):
        return self._pieces(lambda k: self._look(bind, surface, still, k), corners, first)

    def _whole_moving(self, positions, normals, share):
        buffer = self.ctx.buffer(self._moving(positions, normals, None, share))
        return buffer, [buffer]

    def _whole_look(self, bind, surface, still):
        buffer = self.ctx.buffer(self._look(bind, surface, still, None))
        return buffer, [buffer]

    def _meeting(self, corners, first, points):
        """Which faces meet in each point of a part, its corners and the corner of each row. That stays while shapes or
        folds move the points."""
        from studio.clay import _at, _native
        corners = np.ascontiguousarray(corners, "u4")
        if len(corners) and corners.max() >= points:
            raise ValueError("A corner points past the last vertex")
        first = np.arange(len(corners), dtype="u4") if first is None else np.ascontiguousarray(first, "u4")
        start, met = np.empty(points+1, "u4"), np.empty(len(corners)//3*3, "u4")
        _native().ashen_meet(_at(corners), ct.c_int64(len(corners)//3), ct.c_int64(points), _at(start), _at(met))
        topology = self.ctx.buffer(reserve=4*(len(corners)+len(start)+len(met)+len(first)))
        offset, offsets = 0, []
        for part in (corners, start, met, first):
            offsets.append(offset//4)
            topology.write(part, offset=offset)
            offset += part.nbytes
        return (topology, offsets), [topology]

    def _around(self, still, corners, eye):
        """The faces of a skin that a lid can be found on: those with a corner within AROUND of the box the eye takes up
        at rest. Their points, their corners counted among those points, and how many there are."""
        low, high = np.min(eye, axis=0)-AROUND, np.max(eye, axis=0)+AROUND
        still = np.asarray(still, "f4")
        close = ((still > low) & (still < high)).all(1)
        faces = np.asarray(corners, "u4").reshape(-1, 3)
        points, among = np.unique(faces[close[faces].any(1)], return_inverse=True)
        if not len(points):
            points, among = np.zeros(1, "u4"), np.zeros(0, "u4")
        buffer = self.ctx.buffer(np.ascontiguousarray(points, "u4"))
        return (buffer, np.ascontiguousarray(among, "u4").ravel(), len(points)), [buffer]

    def _picked(self, j, k, job, eye, bent):
        """Have the card gather the posed points of a skin around one eye, right after it has bent them."""
        mesh = job["mesh"]
        still, told = mesh.still, np.asarray(getattr(eye, "still", eye.positions), "f4")
        box = tuple(np.round(np.r_[told.min(0), told.max(0)], 3).tolist())       # to a millimetre, well inside AROUND
        picked, among, count = self._kept(self._around, (still, mesh.corners, told), told=(id(still), id(mesh.corners), box))
        out = self._buffer(("near", j, k), count*12)
        for slot, buffer in ((5, bent), (6, picked), (2, out)):
            buffer.bind_to_storage_buffer(slot)
        for base in range(0, count, self.piece):
            n = min(self.piece, count-base)
            self.pick["count"].value, self.pick["base"].value = n, base
            self.pick.run((n+63)//64)
        return out, among

    def around(self, mesh, eye):
        """The posed points and corners of the faces of a skin near an eye, or None where the card was not asked for them.
        The skin stays at rest on this side, so what looks for the lids takes these in its place."""
        for job in self.started[0] if self.started else ():
            if job["mesh"] is mesh and (found := job.get("near", {}).get(id(eye))):
                out, among = found
                return SimpleNamespace(positions=np.frombuffer(out.read(), "f4").reshape(-1, 3), corners=among)

    def _drop(self, key):
        if found := self.rest.pop(key, None):
            self.held -= found[2]
            for buffer in found[1]:
                buffer.release()

    def _forget(self, used):
        for newest in self.slots.values():              # shapes of earlier film frames
            while len(newest) > 2:
                self._drop(newest.pop(0))
        while self.held > self.keeps and len(self.rest) > used:
            self._drop(next(iter(self.rest)))

    def _set(self, program, job, wide):
        """The uniforms of a program that writes rows."""
        program["wide"].value = wide
        program["place"].write(job["place"].tobytes())
        program["turn"].write(job["turn"].tobytes())
        material = np.zeros(32, "f4")
        material[12:wide] = job["row"][12:wide]
        program["material"].write(material.tobytes())

    def run(self, jobs, wide):
        """Bend and lay out the rows of every job into buffers of the card, and give each its least and greatest corner.
        For jobs the card was told by start it only waits."""
        told = self.started
        if not (told and told[1] == wide and len(told[0]) == len(jobs) and all(map(is_, told[0], jobs))):
            self.start(jobs, wide)
        groups, self.started = self.started[2], None
        out = []
        for job, (done, ends) in zip(jobs, groups):
            job["pieces"] = done
            keys = np.frombuffer(ends.read(), "i4")
            keys = np.where(keys < 0, keys ^ 0x7fffffff, keys).astype("i4")
            out.append(keys.view("f4").reshape(2, 3).copy())
        self._forget(self.used)                 # what this pose took stays
        return out

    def start(self, jobs, wide):
        """Give the card the work of run before its results are wanted, so that it goes on meanwhile. The next run of the
        same jobs takes what this one made."""
        self.started = None
        self.token += 1
        groups = [None]*len(jobs)
        # Skins first, for this side waits for their points near the eyes before it goes on.
        for j, job in sorted(enumerate(jobs), key=lambda pair: not pair[1].get("eyes")):
            mesh, first, share = job["mesh"], job["first"], job["share"]
            hair = getattr(mesh, "alive", 0) == 11
            points = len(mesh.positions)
            moving = mesh.positions, getattr(mesh, "rest_normals", mesh.normals), share
            look = job["bind"], mesh.surface, mesh.still
            told = tuple(map(self._print, look))
            if hair:
                content = self._kept(self._hair_moving, (*moving, mesh.corners, first), slot=(id(mesh.corners), id(first)))
                looks = self._kept(self._hair_look, (*look, mesh.corners, first), told=(*told, id(mesh.corners), id(first)))
            else:
                rest = self._kept(self._whole_moving, moving, slot=(id(mesh.corners), points))
                looks = self._kept(self._whole_look, look, told=told)
                topology, offsets = self._kept(self._meeting, (mesh.corners, first), points)
                if (changes := vars(mesh).get("mixes")) is not None:
                    rest, looks = self._mixed((id(mesh.corners), points), rest, looks, changes, points)
            bones = self._buffer(("bones", j), job["bones"].nbytes)
            bones.write(job["bones"])
            ends = self._buffer(("ends", j), 24)
            ends.write(ENDS)
            bones.bind_to_storage_buffer(1)
            ends.bind_to_storage_buffer(4)
            done, a = [], 0
            if hair:
                program = self.program
                program["bone_count"].value = len(job["bones"])
                self._set(program, job, wide)
                sizes = [n for n, _ in content]
            else:
                bent = self._buffer(("bent", j), points*24)
                acts = vars(mesh).get("acts")
                (self._acted((id(mesh.corners), points), rest, looks, acts, points) if acts else rest).bind_to_storage_buffer(0)
                looks.bind_to_storage_buffer(7)
                bent.bind_to_storage_buffer(5)
                self.bend["bone_count"].value = len(job["bones"])
                for base in range(0, points, self.piece):
                    n = min(self.piece, points-base)
                    self.bend["count"].value, self.bend["base"].value = n, base
                    self.bend.run((n+63)//64)
                self.ctx.memory_barrier(moderngl.SHADER_STORAGE_BARRIER_BIT)
                if eyes := job.get("eyes"):
                    job["near"] = {id(eye): self._picked(j, k, job, eye, bent) for k, eye in enumerate(eyes)}
                    self.ctx.memory_barrier(moderngl.BUFFER_UPDATE_BARRIER_BIT)
                rest.bind_to_storage_buffer(0)
                program = self.rows
                program["starts_at"].value, program["met_at"].value, program["firsts_at"].value = offsets[1:]
                program["shared_open"].value = job["opened"]
                program["skin"].value = getattr(mesh, "alive", 0) == 9
                program["lips"].value = job["lips"]
                self._set(program, job, wide)
                topology.bind_to_storage_buffer(6)
                sizes = [min(self.piece, job["rows"]-base) for base in range(0, job["rows"], self.piece)]
            for i, n in enumerate(sizes):
                rows, still = self._buffer(("rows", j, i), n*wide*4), self._buffer(("still", j, i), n*16)
                if hair:
                    content[i][1].bind_to_storage_buffer(0)
                    looks[i][1].bind_to_storage_buffer(7)
                else:
                    program["base"].value = a
                rows.bind_to_storage_buffer(2)
                still.bind_to_storage_buffer(3)
                program["count"].value = n
                program.run((n+63)//64)
                done.append((a, n, rows, still))
                a += n
            if a != job["rows"]:
                raise RuntimeError("The card has other rows than the layout")
            groups[j] = done, ends
        self.ctx.memory_barrier(BARRIERS)
        _sent()
        self.started = list(jobs), wide, groups
        self.used = 3*len(jobs)+sum(len(vars(job["mesh"]).get("mixes") or ())+len(vars(job["mesh"]).get("acts") or ())+len(job.get("near", ())) for job in jobs)     # kept for this pose, at most

    def put(self, jobs, wide, vertices, still):
        """Copy what run made into the rows of the buffers that are drawn."""
        for job in jobs:
            for a, n, rows, beside in job["pieces"]:
                self.ctx.copy_buffer(vertices, rows, n*wide*4, 0, (job["start"]+a)*wide*4)
                if still is not None:
                    self.ctx.copy_buffer(still, beside, n*16, 0, (job["start"]+a)*16)
