"""Sculptures bent and laid out on the card, with compute shaders. See hair.glsl.

On only with a context of OpenGL 4.3 or newer: ASHEN_CARD_HAIR=1 for hair and ASHEN_CARD_FACES=1 for large parts with
faces, such as thick hair or clothes. Everything else goes the usual way, as it does when this is off. Skin and eyes stay
on this side, for the lids are found on the posed skin. The pictures differ from the usual way only in the last bits of
the numbers, and the same card gives the same picture every time."""
from copy import copy
import ctypes as ct
import os
from pathlib import Path

import moderngl
import numpy as np

SOURCE = Path(__file__).with_name("hair.glsl")
REST = np.dtype([("point", "f4", 3), ("open", "f4"), ("normal", "f4", 3), ("pad", "f4"), ("bind", "u4", 9),
                 ("surface", "f4", 6), ("still", "f4", 3), ("spare", "f4", 2)])     # Rest in hair.glsl
PIECE = 1 << 20          # rows that one dispatch takes, fewer where the card allows only smaller blocks
KEPT = 2 << 30           # bytes of rows and points at rest that stay on the card
FACES = 2_000_000        # points from which a part with faces is worth bending on the card; small ones cost little here
ENDS = np.array([0x7fffffff]*3+[-0x80000000]*3, "i4")
# copy_buffer and read see what shaders wrote only after this barrier, and a following dispatch after the other one.
# https://registry.khronos.org/OpenGL-Refpages/gl4/html/glMemoryBarrier.xhtml
BARRIERS = moderngl.BUFFER_UPDATE_BARRIER_BIT | moderngl.SHADER_STORAGE_BARRIER_BIT


def wanted():
    return "1" in (os.environ.get("ASHEN_CARD_HAIR"), os.environ.get("ASHEN_CARD_FACES"))


def proxy(mesh):
    """A posed mesh of hair that stays at rest on this side. The card bends it while the rows are laid out."""
    rest = mesh.rest
    out = copy(rest)
    out.still = getattr(rest, "still", rest.positions)
    out.card = rest, np.ascontiguousarray(mesh.bones, "f4"), mesh.bind
    return out


def takes(item, card):
    """Whether `card` may bend this part: hair by itself or a large part with faces, near enough that float32 keeps it."""
    from studio.bones import Bent
    from studio.flatten import finishes
    from .deform import sculpted
    mesh = item.mesh
    if not isinstance(mesh, Bent) or "bind" in vars(mesh) or hasattr(item, "records") or getattr(item, "count", 1) != 1:
        return False
    if finishes(mesh):
        return False                                    # several materials in one part are inked on the processor
    rest = mesh.rest
    alive = getattr(rest, "alive", 0)
    if getattr(rest, "paint", None) is not None or getattr(item.material, "matter", 0):
        return False
    if alive == 11:
        if not card.hair:
            return False
    elif alive not in (0, 12) or not card.faces or len(rest.positions) < FACES or not sculpted(rest) or not card.holds(rest):
        return False
    bones, bind = mesh.bones, mesh.bind
    if bones.shape[1:] != (18, 4) or len(bind) != len(rest.positions) or bind.dtype.itemsize != 36 or bind["bone"].max(initial=0) >= len(bones):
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
        self.hair, self.faces = (os.environ.get(f"ASHEN_CARD_{kind}") == "1" for kind in ("HAIR", "FACES"))
        source = SOURCE.read_text()
        version, _, rest = source.partition("\n")
        build = lambda define: ctx.compute_shader(f"{version}\n#define {define}\n{rest}")
        self.program = ctx.compute_shader(source)
        self.bend, self.rows = (build("BEND_POINTS"), build("FACE_ROWS")) if self.faces else (None, None)
        self.limit = ctx.info.get("GL_MAX_SHADER_STORAGE_BLOCK_SIZE", 16 << 20)      # what OpenGL 4.3 guarantees
        self.piece = max(64, min(PIECE, self.limit//REST.itemsize//64*64))
        self.rest, self.held, self.pool = {}, 0, {}
        self.ends = ctx.buffer(ENDS.tobytes())
        self.token = 0

    def holds(self, rest):
        """Whether the points of a part with faces and what meets where fit into blocks of this card."""
        points, corners = len(rest.positions), len(rest.corners)
        return max(points*REST.itemsize, (2*corners+points+1+max(points, corners))*4) <= self.limit

    def release(self):
        for _, buffers, _, _ in self.rest.values():
            for buffer in buffers:
                buffer.release()
        for buffer in self.pool.values():
            buffer.release()
        self.rest, self.pool, self.held = {}, {}, 0
        self.ends.release()
        for program in (self.program, self.bend, self.rows):
            if program:
                program.release()

    def _buffer(self, name, size):
        buffer = self.pool.get(name)
        if buffer is None or buffer.size != size:
            if buffer is not None:
                buffer.release()
            buffer = self.pool[name] = self.ctx.buffer(reserve=size)
        return buffer

    def _kept(self, make, parts, *numbers):
        """What `make` uploads of some arrays. It stays on the card as long as the same arrays and numbers come. Holding
        the arrays keeps another from taking their place in memory, so who is who is enough to tell them apart."""
        key = make.__name__, *map(id, parts), *numbers
        if (found := self.rest.pop(key, None)) is None:
            content, buffers = make(*parts, *numbers)
            size = sum(buffer.size for buffer in buffers)
            found = content, buffers, size, parts
            self.held += size
        self.rest[key] = found                          # the newest last
        return found[0]

    def _points(self, positions, normals, bind, surface, still, at, share):
        """The rows at rest of the points `at`, open as `share` says or else all the way."""
        positions, normals, still = (np.asarray(a, "f4") for a in (positions, normals, still))
        surface = np.ascontiguousarray(surface, "f4").reshape(len(positions), 6)
        bound = np.ascontiguousarray(bind).view("u4").reshape(len(positions), 9)
        rows = np.zeros(len(positions[at]), REST)
        rows["point"], rows["normal"], rows["bind"] = positions[at], normals[at], bound[at]
        rows["surface"], rows["still"] = surface[at], still[at]
        rows["open"] = 1 if share is None else np.asarray(share, "f4")[at]
        return rows

    def _hair(self, positions, normals, bind, surface, still, corners, first, share):
        """The rows of hair at rest, in pieces on the card."""
        points = corners if first is None else np.asarray(corners)[first]
        pieces = []
        for a in range(0, len(points), self.piece):
            k = points[a:a+self.piece]
            pieces.append((len(k), self.ctx.buffer(self._points(positions, normals, bind, surface, still, k, share).tobytes())))
        return pieces, [buffer for _, buffer in pieces]

    def _whole(self, positions, normals, bind, surface, still, share):
        """The points of a part with faces at rest."""
        buffer = self.ctx.buffer(self._points(positions, normals, bind, surface, still, slice(None), share).tobytes())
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

    def _forget(self, used):
        while self.held > KEPT and len(self.rest) > used:
            _, buffers, size, _ = self.rest.pop(next(iter(self.rest)))
            self.held -= size
            for buffer in buffers:
                buffer.release()

    def _set(self, program, job, wide):
        """The uniforms of a program that writes rows."""
        program["wide"].value = wide
        program["place"].write(job["place"].tobytes())
        program["turn"].write(job["turn"].tobytes())
        material = np.zeros(32, "f4")
        material[12:wide] = job["row"][12:wide]
        program["material"].write(material.tobytes())

    def run(self, jobs, wide):
        """Bend and lay out the rows of every job into buffers of the card, and give each its least and greatest corner."""
        self.token += 1
        groups = []
        for j, job in enumerate(jobs):
            mesh, first, share = job["mesh"], job["first"], job["share"]
            hair = getattr(mesh, "alive", 0) == 11
            points = len(mesh.positions)
            look = mesh.positions, mesh.normals, job["bind"], mesh.surface, mesh.still
            if hair:
                content = self._kept(self._hair, (*look, mesh.corners, first, share))
            else:
                rest = self._kept(self._whole, (*look, share))
                topology, offsets = self._kept(self._meeting, (mesh.corners, first), points)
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
                rest.bind_to_storage_buffer(0)
                bent.bind_to_storage_buffer(5)
                self.bend["bone_count"].value = len(job["bones"])
                for base in range(0, points, self.piece):
                    n = min(self.piece, points-base)
                    self.bend["count"].value, self.bend["base"].value = n, base
                    self.bend.run((n+63)//64)
                self.ctx.memory_barrier(moderngl.SHADER_STORAGE_BARRIER_BIT)
                program = self.rows
                program["starts_at"].value, program["met_at"].value, program["firsts_at"].value = offsets[1:]
                program["shared_open"].value = job["opened"]
                self._set(program, job, wide)
                topology.bind_to_storage_buffer(6)
                sizes = [min(self.piece, job["rows"]-base) for base in range(0, job["rows"], self.piece)]
            for i, n in enumerate(sizes):
                rows, still = self._buffer(("rows", j, i), n*wide*4), self._buffer(("still", j, i), n*16)
                if hair:
                    content[i][1].bind_to_storage_buffer(0)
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
            groups.append((done, ends))
        self.ctx.memory_barrier(BARRIERS)
        out = []
        for job, (done, ends) in zip(jobs, groups):
            job["pieces"] = done
            keys = np.frombuffer(ends.read(), "i4")
            keys = np.where(keys < 0, keys ^ 0x7fffffff, keys).astype("i4")
            out.append(keys.view("f4").reshape(2, 3).copy())
        self._forget(2*len(jobs))               # at most two for each job of this pose
        return out

    def put(self, jobs, wide, vertices, still):
        """Copy what run made into the rows of the buffers that are drawn."""
        for job in jobs:
            for a, n, rows, beside in job["pieces"]:
                self.ctx.copy_buffer(vertices, rows, n*wide*4, 0, (job["start"]+a)*wide*4)
                if still is not None:
                    self.ctx.copy_buffer(still, beside, n*16, 0, (job["start"]+a)*16)
