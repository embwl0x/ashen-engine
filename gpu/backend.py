"""Headless ray renderer for the shared Ashen scene and camera API."""
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
import warp as wp

from ashen_core.scene import unit, vector
from studio.flatten import flatten, material_row
import kernels


def device_for(name):
    # stdout belongs to the CLI / stdio MCP, including during first-time JIT.
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    if name == "cpu":
        return wp.get_device("cpu")
    prefix, _, index = name.partition(":")
    if prefix != "cuda" or not index.isdecimal():
        raise ValueError("Select cuda:N or cpu")
    if int(index) >= wp.get_cuda_device_count():
        raise RuntimeError(f"{name} unavailable. Check nvidia-smi, driver and CUDA_VISIBLE_DEVICES. "
                           "For an explicit CPU reference run use --device cpu.")
    return wp.get_device(name)


def view_for(scene, camera, aspect):
    vp = camera.matrix(aspect)
    view = kernels.View()
    view.eye = wp.vec3(*camera.eye)
    # A perspective camera's first two rows include the inverse frustum scale.
    view.forward = wp.vec3(*vp[3, :3])
    for name, axis in zip(("right", "up"), vp[:2, :3]):
        setattr(view, name, wp.vec3(*(axis / np.dot(axis, axis))))
    view.near, view.far = camera.near, camera.far
    view.sun = wp.vec3(*unit(scene.sun.direction, "sun direction"))
    view.sunlight = wp.vec3(*vector(scene.sun.color, "sun color"))
    view.horizon = wp.vec3(*vector(scene.horizon, "horizon"))
    view.zenith = wp.vec3(*vector(scene.zenith, "zenith"))
    clouds, stars = getattr(scene, "clouds", 0), getattr(scene, "stars", 0)
    plane = 0.0 if scene.reflection_z is None else scene.reflection_z
    if (not np.isfinite([scene.ambient, scene.fog, scene.surface_time, clouds, stars, plane]).all()
            or min(scene.ambient, scene.fog) < 0):
        raise ValueError("Use finite lighting, time and plane, and nonnegative ambient and fog")
    view.power, view.ambient, view.fog = scene.sun.power, scene.ambient, scene.fog
    view.time, view.clouds, view.stars = scene.surface_time, clouds, stars
    view.mirror, view.plane = int(scene.reflection_z is not None), plane
    return view


def mesh(points):
    return wp.Mesh(points=wp.array(np.ascontiguousarray(points), dtype=wp.vec3),
                   indices=wp.array(np.arange(len(points), dtype=np.int32), dtype=wp.int32))


def _placements(objects):
    """Snapshot plain Studio meshes. Keep the arrays alive for identity checks."""
    parts = []
    for item in objects:
        m = item.mesh
        if (hasattr(item, "records") or any(hasattr(m, k) for k in ("surface", "smoke", "paint", "rest"))
                or getattr(m, "corners", None) is not None
                or m.positions.flags.writeable or m.normals.flags.writeable):
            return None
        parts.append(SimpleNamespace(points=m.positions, normals=m.normals, casts=item.casts_shadow,
                                     position=np.copy(item.position), transform=np.copy(item.transform)))
    return parts or None


def _same_placements(parts, old):
    if parts is None or old is None or len(parts) != len(old):
        return False
    for a, b in zip(parts, old):
        if a.points is not b.points or a.normals is not b.normals or a.casts != b.casts:
            return False
        for x, y in ((a.position, b.position), (a.transform, b.transform)):
            if x.dtype != y.dtype or not np.array_equal(x, y):
                return False
    return True


class Renderer:
    """One device per renderer. Shadow rays do not use the API's shadow map size."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *,
                 source=None, device="cuda:0", reuse_meshes=False):
        if source is not None:
            raise ValueError("Custom Metal shaders require ./run.sh shot on Apple Silicon")
        if not all(type(n) is int and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if type(samples) is not int or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        self.width, self.height, self.samples = width, height, samples
        self._lock = Lock()
        self._reuse_meshes = reuse_meshes
        self._frozen = None
        self._device = device_for(device)
        self.shader_sha256 = sha256(Path(kernels.__file__).read_bytes()).hexdigest()
        self._pixels = wp.empty((height, width, 3), dtype=wp.uint8, device=self._device)

    @property
    def device(self):
        d = self._device
        return dict(backend="CUDA" if d.is_cuda else "CPU", name=d.name, device=d.alias,
                    arch=d.arch if d.is_cuda else None, warp=wp.__version__, samples=self.samples)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock, wp.ScopedDevice(self._device):
            self._frozen = None
            self._pixels = None

    def _world(self, scene, shadows):
        # Studio shares one token only while geometry and materials are
        # frozen. Ordinary mutable scenes must be packed on every call.
        token = getattr(scene, "_static_token", None)
        parts = _placements(scene.objects) if self._reuse_meshes and token is None else None
        if self._frozen is not None and self._frozen.shadows == shadows:
            if token is not None and self._frozen.token is token:
                return self._frozen
            if _same_placements(parts, self._frozen.parts):
                # Material tracks leave the mesh and its acceleration structure intact.
                rows = np.asarray([material_row(item.material) for item in scene.objects], "f4")
                if not np.isfinite(rows).all():
                    raise ValueError("Expected finite geometry and materials")
                counts = [len(part.points)//3 for part in parts]
                mats = np.repeat(rows, counts, axis=0).reshape(-1, 3, 3)
                self._frozen.world.materials = wp.array(mats, dtype=wp.vec3)
                return self._frozen
        self._frozen = None
        vertices, casters = flatten(scene, shadows)
        if not np.isfinite(vertices).all():
            raise ValueError("Expected finite geometry and materials")
        world = kernels.World()
        geometry = shadow = None
        if len(vertices):
            geometry = mesh(vertices[:, :3])
            world.mesh = geometry.id
            if casters is not None:
                shadow = geometry if len(casters) == len(vertices) else mesh(casters)
                world.casters = shadow.id
            world.normals = wp.array(np.ascontiguousarray(vertices[:, 3:6]), dtype=wp.vec3)
            mats = np.ascontiguousarray(vertices[::3, 6:]).reshape(-1, 3, 3)
            world.materials = wp.array(mats, dtype=wp.vec3)
        # World holds only mesh IDs. Keep both owners through readback.
        packed = SimpleNamespace(token=token, parts=parts, shadows=shadows, world=world, geometry=geometry, shadow=shadow)
        if token is not None or parts is not None:
            self._frozen = packed
        return packed

    def render(self, scene, camera, *, shadows=True):
        view = view_for(scene, camera, self.width / self.height)
        with self._lock, wp.ScopedDevice(self._device):
            if self._pixels is None:
                raise RuntimeError("Renderer has been closed")
            packed = self._world(scene, shadows)
            wp.launch(kernels.render, dim=(self.height, self.width), device=self._device,
                      inputs=[packed.world, view, self.samples], outputs=[self._pixels])
            rgb = self._pixels.numpy()
            return rgb if self._device.is_cuda else rgb.copy()

    def still(self, scene, camera, *, shadows=True):
        """The shared Studio loop collects each frame with a call, as on Metal."""
        rgb = self.render(scene, camera, shadows=shadows)
        return lambda: rgb
