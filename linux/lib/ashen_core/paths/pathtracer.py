"""The Vulkan side of light along paths on sculpted people: structures of the scene and the kernels of paths.slang."""
import math
from pathlib import Path

import numpy as np

from . import device as make_device

SOURCE = Path(__file__).with_name("paths.slang")
GBUFFER = ("own", "where", "colour", "ways", "round", "shares")
# Instance mask bits of paths.slang.
CASTS, SEEN, SKIN, FAR, FORE = 1, 2, 4, 8, 16
# Kinds of a surface in the G-buffer, as paths.slang names them.
NONE, WATER, THING, SKIN_KIND, EYE, CLOTH, MOUTH = 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0
# Rows of one dispatch. A long dispatch would freeze the desktop that shares the card.
BAND = 128


def _float4(a, w=0.0):
    a = np.asarray(a, "f4")
    if a.ndim == 2 and a.shape[1] == 4:
        return np.ascontiguousarray(a)
    out = np.empty((len(a), 4), "f4")
    out[:, :3] = a[:, :3]
    out[:, 3] = w
    return out


class PathTracer:
    """Keeps one scene, one sky, the lamps and the picture in the making on the card."""

    def __init__(self):
        self.spy, self.device = make_device()
        spy = self.spy
        source = SOURCE.read_text()
        module = self.device.load_module_from_source("ashen_paths", source)
        self.kernels = {name: self.device.create_compute_kernel(
            self.device.link_program([module], [module.entry_point(name)]))
            for name in ("walk", "settle", "take")}
        self.read = spy.BufferUsage.shader_resource
        self.write = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource
        self.tlas = None
        self.size = None
        self.env_size = (1, 1)
        self.env = self.env_shiny = None
        self.sky(np.zeros((1, 1, 3), "f4"))
        self.lamps(np.zeros((0, 16), "f4"))

    def _data(self, array, struct, extra=0):
        array = np.ascontiguousarray(array)
        if array.nbytes == 0:
            return self.device.create_buffer(size=struct, struct_size=struct, usage=self.read)
        return self.device.create_buffer(data=array, struct_size=struct, usage=self.read | extra)

    def _build(self, inputs, kind):
        """One structure, finished before this returns. The scratch memory must outlive the build, and a structure
        over other structures must not start before they are written."""
        spy = self.spy
        desc = spy.AccelerationStructureBuildDesc()
        desc.inputs = inputs
        desc.flags = spy.AccelerationStructureBuildFlags.prefer_fast_trace
        sizes = self.device.get_acceleration_structure_sizes(desc)
        scratch = self.device.create_buffer(size=sizes.scratch_size, usage=spy.BufferUsage.unordered_access)
        made = self.device.create_acceleration_structure(kind=kind, size=sizes.acceleration_structure_size)
        encoder = self.device.create_command_encoder()
        encoder.global_barrier()
        encoder.build_acceleration_structure(desc=desc, dst=made, src=None, scratch_buffer=scratch)
        encoder.global_barrier()
        self.device.submit_command_buffer(encoder.finish())
        self.device.wait_for_idle()
        return made

    def scene(self, positions, normals, colours, others, kinds, triangles, parts):
        """Upload the scene. `positions` (V,4) relative to the G-buffer's origin with metal as rays.slang reads it,
        `colours` (V,4) linear base and roughness, `others` (V,4) metal, emission, mirror, thinness, `triangles`
        (T,3) and `parts` as (first triangle, count, instance mask)."""
        spy = self.spy
        points = _float4(positions)
        facing = _float4(normals)
        facing[:, 3] = kinds
        triangles = np.ascontiguousarray(triangles, "u4").reshape(-1, 3)
        parts = self._checked(triangles, parts, len(points))
        if not np.isfinite(points).all():
            raise ValueError("Points of the scene are not finite numbers.")
        self.device.wait_for_idle()         # work on the old scene may still be running
        self.positions = self._data(points, 16)
        self.normals = self._data(facing, 16)
        self.colours = self._data(_float4(colours), 16)
        self.others = self._data(_float4(others), 16)
        # The colours again with the light of their own where paths have the roughness, for rays.slang.
        shown = _float4(colours).copy()
        shown[:, 3] = others[:, 1]
        self.shown = self._data(shown, 16)
        self.indices = self._data(triangles.reshape(-1), 4)
        self.blas = [self._bottom(points, triangles[first:first + count]) for first, count, _ in parts]
        instances = self.device.create_acceleration_structure_instance_list(len(parts))
        for i, ((first, _, mask), blas) in enumerate(zip(parts, self.blas)):
            # The ID is the first triangle, so that rays.slang can walk the same structures.
            instances.write(i, {"transform": spy.float3x4.identity(), "instance_id": first, "instance_mask": mask,
                                "instance_contribution_to_hit_group_index": 0,
                                "flags": spy.AccelerationStructureInstanceFlags.none,
                                "acceleration_structure": blas.handle})
        self.tlas = self._build([instances.build_input_instances()], spy.AccelerationStructureKind.top_level)

    def _bottom(self, points, triangles):
        spy = self.spy
        # Each corner stands on its own, without indices: SlangPy 0.43.1 counts the triangles of indexed input
        # from the number of points, and so read past the indices of a part with fewer triangles than that.
        stood = self._data(points[triangles.reshape(-1), :3], 12, spy.BufferUsage.acceleration_structure_build_input)
        inputs = spy.AccelerationStructureBuildInputTriangles()
        inputs.vertex_buffers = [spy.BufferOffsetPair(stood)]
        inputs.vertex_format = spy.Format.rgb32_float
        inputs.vertex_count = len(triangles) * 3
        inputs.vertex_stride = 12
        inputs.flags = spy.AccelerationStructureGeometryFlags.opaque
        return self._build([inputs], spy.AccelerationStructureKind.bottom_level)

    @staticmethod
    def _checked(triangles, parts, points):
        parts = [(int(a), int(n), int(mask)) for a, n, mask in parts if n]
        # Nothing that could send the card past the end of a buffer or into numbers it cannot walk goes to it.
        if not parts:
            raise ValueError("Paths need at least one triangle.")
        if any(a < 0 or n < 0 or a + n > len(triangles) for a, n, _ in parts):
            raise ValueError("A part of the scene reaches past its triangles.")
        if int(triangles.max()) >= points:
            raise ValueError("A triangle names a point that is not there.")
        return parts

    def sky(self, plain, shiny=None):
        """Linear equirectangular pictures, (H,W,3 or 4), rows from the bottom up."""
        self.device.wait_for_idle()
        plain = np.asarray(plain, "f4")
        height, width = plain.shape[:2]
        self.env_size = (width, height)
        self.env = self._data(_float4(plain.reshape(-1, plain.shape[2])), 16)
        self.env_shiny = self.env if shiny is None else self._data(_float4(np.asarray(shiny, "f4").reshape(-1, shiny.shape[2])), 16)

    def lamps(self, lamps):
        """(L,16): from and radius, to, energy, aim, as CoreLamp of core.glsl."""
        lamps = np.asarray(lamps, "f4").reshape(-1, 16)
        self.device.wait_for_idle()
        self.lamp_count = len(lamps)
        self.lamp_buffer = self._data(lamps, 64)

    def target(self, width, height):
        if self.size == (width, height):
            return
        self.device.wait_for_idle()
        self.size = width, height
        n = width * height
        new = lambda count: self.device.create_buffer(size=count * 16, struct_size=16, usage=self.write)
        self.gbuffer = {name: new(n) for name in GBUFFER}
        self.sums = new(n * 8)
        self.settling = [new(n * 4), new(n * 4)]
        self.image = new(n)

    def take(self, transport, shift):
        """The G-buffer of one subframe from `transport` (interop.py): the layers of GBUFFER one after another, each
        (H,W,4) floats with rows from the bottom up, filled by OpenGL. `shift` is added to the places of surfaces."""
        spy = self.spy
        width, height = self.size
        n = width * height
        if len(GBUFFER) * n * 16 > transport.buffer.size:
            raise ValueError("The G-buffer handed over is smaller than the picture.")
        shift = np.asarray(shift, "f4")
        self.device.wait_for_idle()         # the last subframe may still be read
        encoder = self.device.create_command_encoder()
        transport.acquire(encoder)
        for k, name in enumerate(GBUFFER):
            values = dict(first=k * n, count=n, moved=int(name == "where" and bool(shift.any())),
                          shift=spy.float3(*(float(x) for x in shift)))
            self.kernels["take"].dispatch(thread_count=[n, 1, 1], command_encoder=encoder, vars={
                "t": values, "drawn": transport.buffer, "taken": self.gbuffer[name]})
        transport.release(encoder)
        encoder.global_barrier()
        transport.submit(encoder.finish())

    def params(self, **given):
        """The uniform struct of paths.slang with every member set."""
        width, height = self.size
        values = dict(eye=(0, 0, 0), fine=0.001, sun=(0, 0, 1), sunCap=0.0, beam=(0, 0, 0), most=1e30,
                      fogColor=(0, 0, 0), fog=0.0, width=width, height=height, row=0, lamps=self.lamp_count,
                      pathIndex=0, pathTotal=1, envWidth=self.env_size[0], envHeight=self.env_size[1],
                      settleStep=0, settlePaths=1, panelled=int(self.env_shiny is not self.env), lift=1.0,
                      openSky=0.0)
        unknown = set(given) - set(values)
        if unknown:
            raise ValueError(f"Unknown path parameters {sorted(unknown)}.")
        values.update(given)
        for name in ("eye", "sun", "beam", "fogColor"):
            values[name] = self.spy.float3(*(float(x) for x in values[name]))
        return values

    def _dispatch(self, name, params, bindings):
        width, height = self.size
        for row in range(0, height, BAND):
            params["row"] = row
            self.kernels[name].dispatch(thread_count=[width, min(BAND, height - row), 1],
                                        vars={"u": params, **bindings})

    def _scene_bindings(self):
        if self.tlas is None:
            raise RuntimeError("Give the tracer a scene first.")
        return dict(scene=self.tlas, positions=self.positions, normals=self.normals, colours=self.colours,
                    others=self.others, indices=self.indices, lampList=self.lamp_buffer,
                    env=self.env, envShiny=self.env_shiny,
                    gOwn=self.gbuffer["own"], gWhere=self.gbuffer["where"], gColour=self.gbuffer["colour"],
                    gWays=self.gbuffer["ways"], gRound=self.gbuffer["round"], gShares=self.gbuffer["shares"])

    def walk(self, first, count, total, **params):
        """`count` paths per dot from path `first` of `total`, added to the sums."""
        values = self.params(**params)
        values["pathTotal"] = total
        bindings = dict(self._scene_bindings(), sums=self.sums)
        for k in range(first, first + count):
            values["pathIndex"] = k
            self._dispatch("walk", values, bindings)

    def settle(self, total, fog=0.0, fogColor=(0, 0, 0)):
        """The finished picture of at least two paths a dot, (H,W,4) float32 linear light, rows from the bottom up.
        `fog` of linear `fogColor` lies between the eye and the surfaces. The fourth number of a dot is the share of
        its paths that met a figure."""
        width, height = self.size
        values = self.params(fog=fog, fogColor=fogColor)
        values["settlePaths"] = total
        a, b = self.settling
        for step in range(8):
            values["settleStep"] = step
            self._dispatch("settle", values, dict(sums=self.sums, from4=a, to4=b, image=self.image))
            a, b = b, a
        self.device.wait_for_idle()
        return self.image.to_numpy().view("f4").reshape(height, width, 4).copy()

    def close(self):
        """Let go of what lies on the card now; the tracer itself may live on until it is collected."""
        self.device.wait_for_idle()
        self.tlas = self.blas = self.gbuffer = self.sums = self.settling = self.image = None
        self.positions = self.normals = self.colours = self.others = self.indices = self.shown = None
        self.env = self.env_shiny = self.lamp_buffer = self.size = None
        self.device.wait_for_idle()
