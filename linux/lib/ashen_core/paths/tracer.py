"""The Vulkan side of ray tracing: the structures of the scene and the kernels of rays.slang."""
from pathlib import Path

import numpy as np

from . import device as make_device

SOURCE = Path(__file__).with_name("rays.slang")
# Rows of one dispatch.
BAND = 128


class Tracer:
    """Keeps one scene, the lamps and what the rays last found on the card."""

    def __init__(self):
        self.spy, self.device = make_device()
        module = self.device.load_module_from_source("ashen_rays", SOURCE.read_text())
        self.kernel, self.shader = (self.device.create_compute_kernel(
            self.device.link_program([module], [module.entry_point(name)])) for name in ("walk", "shadows"))
        self.read = self.spy.BufferUsage.shader_resource
        self.tlas = self.size = None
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

    def scene(self, positions, colours, triangles, casting=None):
        """Upload the scene. `positions` (V,4) about the origin of the scene with metal, `colours` (V,4) linear
        base with the light of its own, `triangles` (T,3), of which the first `casting` throw shadows, all unless
        told."""
        spy = self.spy
        points = np.ascontiguousarray(positions, "f4").reshape(-1, 4)
        triangles = np.ascontiguousarray(triangles, "u4").reshape(-1, 3)
        # Nothing that could send the card past the end of a buffer or into numbers it cannot walk goes to it.
        if not len(triangles):
            raise ValueError("Rays need at least one triangle.")
        casting = len(triangles) if casting is None else int(casting)
        if not 0 <= casting <= len(triangles):
            raise ValueError("More triangles cast shadows than there are.")
        if int(triangles.max()) >= len(points):
            raise ValueError("A triangle names a point that is not there.")
        if not np.isfinite(points).all():
            raise ValueError("Points of the scene are not finite numbers.")
        self.device.wait_for_idle()         # work on the old scene may still be running
        self.positions = self._data(points, 16)
        self.colours = self._data(np.ascontiguousarray(colours, "f4").reshape(-1, 4), 16)
        self.corners = self._data(triangles.reshape(-1), 4)
        parts = [(first, count, mask) for first, count, mask in
                 ((0, casting, 1), (casting, len(triangles) - casting, 2)) if count]
        self.blas = [self._bottom(points, triangles[first:first + count]) for first, count, _ in parts]
        instances = self.device.create_acceleration_structure_instance_list(len(parts))
        for k, (first, _, mask) in enumerate(parts):
            instances.write(k, {"transform": spy.float3x4.identity(), "instance_id": first, "instance_mask": mask,
                                "instance_contribution_to_hit_group_index": 0,
                                "flags": spy.AccelerationStructureInstanceFlags.none,
                                "acceleration_structure": self.blas[k].handle})
        self.tlas = self._build([instances.build_input_instances()], spy.AccelerationStructureKind.top_level)

    def borrow(self, scene, positions, colours, corners):
        """Walk structures that another tracer made, as scene() would have them."""
        self.device.wait_for_idle()
        self.tlas, self.blas = scene, None
        self.positions, self.colours, self.corners = positions, colours, corners

    def _bottom(self, points, triangles):
        spy = self.spy
        # Each corner stands on its own, without indices: SlangPy 0.43.1 counts the triangles of indexed input
        # from the number of points, and so read past the indices where there are fewer triangles than that.
        stood = self._data(points[triangles.reshape(-1), :3], 12, spy.BufferUsage.acceleration_structure_build_input)
        inputs = spy.AccelerationStructureBuildInputTriangles()
        inputs.vertex_buffers = [spy.BufferOffsetPair(stood)]
        inputs.vertex_format = spy.Format.rgb32_float
        inputs.vertex_count = len(triangles) * 3
        inputs.vertex_stride = 12
        inputs.flags = spy.AccelerationStructureGeometryFlags.opaque
        return self._build([inputs], spy.AccelerationStructureKind.bottom_level)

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
        usage = self.spy.BufferUsage.unordered_access | self.read
        self.around, self.seen = (self.device.create_buffer(size=width * height * 8, struct_size=8, usage=usage)
                                  for _ in range(2))
        self.shade = self.device.create_buffer(size=width * height * 4, struct_size=4, usage=usage)
        # What comes back is read from memory the processor keeps in its cache. Reading it where the kernels
        # write it took 70 ms for 16 MB on an RTX 4090.
        self.back = [self.device.create_buffer(size=width * height * 8, memory_type=self.spy.MemoryType.read_back,
                                               usage=self.spy.BufferUsage.copy_destination) for _ in range(2)]

    def walk(self, transport, values):
        """Follow rays from the picture `transport` (interop.py) holds: four layers of (H,W,4) floats, rows from
        the bottom up. `values` are the members of Params in rays.slang, without the size, row and lamps.
        Returns the half floats of `around` and `seen`, (H,W,4) each."""
        around, seen = self._run(self.kernel, transport, values, lambda: dict(positions=self.positions,
            colours=self.colours, corners=self.corners, lampList=self.lamp_buffer, around=self.around, seen=self.seen),
            ("around", "seen"), 8)
        width, height = self.size
        return tuple(out.view("f2").reshape(height, width, 4) for out in (around, seen))

    def shadows(self, transport, values):
        """The share of the sun or the round lamp that each dot sees, (H,W) floats. Of the picture only its depths
        and normals are read."""
        shade, = self._run(self.shader, transport, values, lambda: dict(shade=self.shade), ("shade",), 4)
        width, height = self.size
        return shade.view("f4").reshape(height, width)

    def _run(self, kernel, transport, values, own, outputs, each):
        """Run a kernel over every dot and give the bytes of its `outputs`, `each` of them a dot."""
        if self.tlas is None:
            raise RuntimeError("Give the tracer a scene first.")
        spy = self.spy
        width, height = self.size
        if 4 * width * height * 16 > transport.buffer.size:
            raise ValueError("The picture handed over is smaller than it should be.")
        values = dict(values, width=width, height=height, lamps=self.lamp_count)
        for name, value in values.items():
            if name in ("local", "back"):
                values[name] = [spy.float4(*(float(x) for x in row)) for row in value]
            elif name in ("eye", "shift", "sun", "light", "area"):
                values[name] = spy.float3(*(float(x) for x in value))
            elif name in ("along", "across"):
                values[name] = spy.float4(*value)
        bindings = dict(scene=self.tlas, drawn=transport.buffer, **own())
        self.device.wait_for_idle()
        encoder = self.device.create_command_encoder()
        transport.acquire(encoder)
        for row in range(0, height, BAND):
            kernel.dispatch(thread_count=[width, min(BAND, height - row), 1], command_encoder=encoder,
                            vars={"u": dict(values, row=row), **bindings})
        transport.release(encoder)
        encoder.global_barrier()
        for back, name in zip(self.back, outputs):
            encoder.copy_buffer(back, 0, bindings[name], 0, width * height * each)
        transport.submit(encoder.finish())
        self.device.wait_for_idle()
        return [back.to_numpy()[:width * height * each].copy() for back, _ in zip(self.back, outputs)]

    def close(self):
        """Let go of what lies on the card now; the tracer itself may live on until it is collected."""
        self.device.wait_for_idle()
        self.tlas = self.blas = self.around = self.seen = self.shade = self.back = self.size = None
        self.positions = self.colours = self.corners = self.lamp_buffer = None
        self.device.wait_for_idle()
