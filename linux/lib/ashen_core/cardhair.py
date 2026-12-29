"""Hair bent and laid out on the card, with compute shaders. See hair.glsl.

On only with ASHEN_CARD_HAIR=1 and a context of OpenGL 4.3 or newer. Everything else goes the usual way, as it does when
this is off. The pictures differ from the usual way only in the last bits of the numbers, and the same card gives the same
picture every time."""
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
KEPT = 2 << 30           # bytes of rows at rest that stay on the card
ENDS = np.array([0x7fffffff]*3+[-0x80000000]*3, "i4")
# copy_buffer and read see what shaders wrote only after this barrier, and a following dispatch after the other one.
# https://registry.khronos.org/OpenGL-Refpages/gl4/html/glMemoryBarrier.xhtml
BARRIERS = moderngl.BUFFER_UPDATE_BARRIER_BIT | moderngl.SHADER_STORAGE_BARRIER_BIT


def wanted():
    return os.environ.get("ASHEN_CARD_HAIR") == "1"


def proxy(mesh):
    """A posed mesh of hair that stays at rest on this side. The card bends it while the rows are laid out."""
    rest = mesh.rest
    out = copy(rest)
    out.still = getattr(rest, "still", rest.positions)
    out.card = rest, np.ascontiguousarray(mesh.bones, "f4"), mesh.bind
    return out


def takes(item):
    """Whether the card may bend this part: hair by itself, near enough that float32 keeps it."""
    from studio.bones import Bent
    from studio.flatten import finishes
    mesh = item.mesh
    if not isinstance(mesh, Bent) or "bind" in vars(mesh) or hasattr(item, "records") or getattr(item, "count", 1) != 1:
        return False
    if finishes(mesh):
        return False                                    # several materials in one part are inked on the processor
    rest = mesh.rest
    if getattr(rest, "alive", 0) != 11 or getattr(rest, "paint", None) is not None or getattr(item.material, "matter", 0):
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
        self.program = ctx.compute_shader(SOURCE.read_text())
        limit = ctx.info.get("GL_MAX_SHADER_STORAGE_BLOCK_SIZE", 16 << 20)      # what OpenGL 4.3 guarantees
        self.piece = max(64, min(PIECE, limit//REST.itemsize//64*64))
        self.rest, self.held, self.pool = {}, 0, {}
        self.ends = ctx.buffer(ENDS.tobytes())
        self.token = 0

    def release(self):
        for entry in self.rest.values():
            for _, buffer in entry[0]:
                buffer.release()
        for buffer in self.pool.values():
            buffer.release()
        self.rest, self.pool, self.held = {}, {}, 0
        self.ends.release()
        self.program.release()

    def _buffer(self, name, size):
        buffer = self.pool.get(name)
        if buffer is None or buffer.size != size:
            if buffer is not None:
                buffer.release()
            buffer = self.pool[name] = self.ctx.buffer(reserve=size)
        return buffer

    def _rest(self, job):
        """The rows of a part at rest, in pieces on the card. They stay there as long as the same arrays come. Holding
        the arrays keeps another from taking their place in memory, so who is who is enough to tell them apart."""
        mesh, bind, first, share = job["mesh"], job["bind"], job["first"], job["share"]
        parts = mesh.positions, mesh.normals, bind, mesh.surface, mesh.still, mesh.corners, first, share
        key = tuple(map(id, parts))
        if (found := self.rest.pop(key, None)) is None:
            points = mesh.corners if first is None else np.asarray(mesh.corners)[first]
            positions, normals, still = (np.asarray(a, "f4") for a in (mesh.positions, mesh.normals, mesh.still))
            surface = np.ascontiguousarray(mesh.surface, "f4").reshape(len(positions), 6)
            share = np.ones(len(positions), "f4") if share is None else np.asarray(share, "f4")
            bound = np.ascontiguousarray(bind).view("u4").reshape(len(positions), 9)
            pieces = []
            for a in range(0, len(points), self.piece):
                k = points[a:a+self.piece]
                rows = np.zeros(len(k), REST)
                rows["point"], rows["open"], rows["normal"], rows["bind"] = positions[k], share[k], normals[k], bound[k]
                rows["surface"], rows["still"] = surface[k], still[k]
                pieces.append((len(k), self.ctx.buffer(rows.tobytes())))
            found = pieces, parts
            self.held += len(points)*REST.itemsize
        self.rest[key] = found                          # the newest last
        return found[0]

    def _forget(self, used):
        while self.held > KEPT and len(self.rest) > used:
            pieces, _ = self.rest.pop(next(iter(self.rest)))
            for n, buffer in pieces:
                self.held -= n*REST.itemsize
                buffer.release()

    def run(self, jobs, wide):
        """Bend and lay out the rows of every job into buffers of the card, and give each its least and greatest corner."""
        self.token += 1
        groups = []
        for j, job in enumerate(jobs):
            pieces = self._rest(job)
            bones = self._buffer(("bones", j), job["bones"].nbytes)
            bones.write(job["bones"])
            ends = self._buffer(("ends", j), 24)
            ends.write(ENDS)
            program = self.program
            program["bone_count"].value, program["wide"].value = len(job["bones"]), wide
            program["place"].write(job["place"].tobytes())
            program["turn"].write(job["turn"].tobytes())
            material = np.zeros(32, "f4")
            material[12:wide] = job["row"][12:wide]
            program["material"].write(material.tobytes())
            bones.bind_to_storage_buffer(1)
            ends.bind_to_storage_buffer(4)
            done, a = [], 0
            for i, (n, rest) in enumerate(pieces):
                rows, still = self._buffer(("rows", j, i), n*wide*4), self._buffer(("still", j, i), n*16)
                rest.bind_to_storage_buffer(0)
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
        self._forget(len(jobs))
        return out

    def put(self, jobs, wide, vertices, still):
        """Copy what run made into the rows of the buffers that are drawn."""
        for job in jobs:
            for a, n, rows, beside in job["pieces"]:
                self.ctx.copy_buffer(vertices, rows, n*wide*4, 0, (job["start"]+a)*wide*4)
                if still is not None:
                    self.ctx.copy_buffer(still, beside, n*16, 0, (job["start"]+a)*16)
