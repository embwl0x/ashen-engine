"""Native Metal port of Ashen Core 0.1.0rc6 renderer.py.

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Geometry is rebuilt per frame. The GPU retains targets and pipeline states.
"""
import ctypes as ct
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np

from .scene import Camera, Scene, unit, vector, view_matrix

_MAC = Path(__file__).resolve().parents[1]


@cache
def _library():
    dylib = _MAC.parent / ".build/ashen.dylib"
    if not dylib.is_file():
        raise RuntimeError("Run the Mac launcher once to build .build/ashen.dylib")
    lib = ct.CDLL(str(dylib))
    ptr, uint, size, char = ct.c_void_p, ct.c_uint, ct.c_size_t, ct.c_char_p
    lib.ashen_core_create.argtypes = [uint, uint, uint, uint, char, char, size]
    lib.ashen_core_create.restype = ptr
    lib.ashen_core_draw.argtypes = [ptr, ptr, size, ptr, size, ptr, ptr, ptr, char, size]
    lib.ashen_core_draw.restype = ct.c_int
    lib.ashen_core_close.argtypes = [ptr]
    lib.ashen_core_close.restype = None
    return lib


def _geometry(scene, shadows):
    items = scene.objects
    if not items:
        return np.empty((0, 15), "f4"), None
    transforms = np.asarray([item.transform for item in items])
    inverse = np.linalg.inv(transforms)
    sizes = [len(item.mesh.positions) for item in items]
    vertices = np.empty((sum(sizes), 15), "f4")
    attributes = {}
    start = 0
    for i, item in enumerate(items):
        mat = item.material
        if mat not in attributes:
            attributes[mat] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                               getattr(mat, 'emission', 0), getattr(mat, 'tag', 0))
        end = start + sizes[i]
        chunk = vertices[start:end]
        chunk[:, :3] = item.mesh.positions @ transforms[i].T + item.position
        chunk[:, 3:6] = item.mesh.normals @ inverse[i]
        chunk[:, 6:] = attributes[mat]
        start = end
    normals = vertices[:, 3:6]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    casters = None
    if shadows:
        mask = np.repeat([item.casts_shadow for item in items], sizes)
        if mask.any():
            casters = np.ascontiguousarray(vertices[mask, :3])
    return vertices, casters


def _sun_matrix(positions, direction):
    if positions is None:
        return np.eye(4)
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre = (low + high) / 2
    span = max(float(np.linalg.norm(high - low)), 1.0)
    view = view_matrix(centre + direction * (span + 1), centre)
    corners = np.array(list(product(*zip(low, high))))
    light_space = corners @ view[:3, :3].T + view[:3, 3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = max(.12, span * .025)
    lower -= pad
    upper += pad
    proj = np.eye(4)
    proj[0, 0], proj[1, 1], proj[2, 2] = np.array([2., 2., -2.]) / (upper - lower)
    proj[:3, 3] = -(upper + lower) / (upper - lower) * np.array([1, 1, -1])
    return proj @ view


class Renderer:
    """Offscreen Metal renderer. A render returns a top-down RGB8 NumPy array."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Metal dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        self._size = (width, height)
        self._lock = Lock()
        self._lib = _library()
        if source is None:
            source = (_MAC / "metal/Core.metal").read_bytes()
        self.shader_sha256 = sha256(source).hexdigest()
        info = ct.create_string_buffer(16384)
        self._handle = self._lib.ashen_core_create(width, height, shadow_size, samples,
                                                   source, info, len(info))
        name = info.value.decode(errors="replace")
        if not self._handle:
            raise RuntimeError(name)
        self._release = finalize(self, self._lib.ashen_core_close, self._handle)
        self._device = dict(backend="Metal", name=name, samples=samples, shadow_size=shadow_size)

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        return self._device.copy()

    def close(self):
        with self._lock:
            self._release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        vertices, casters = _geometry(scene, shadows)
        light = _sun_matrix(casters, direction)

        def view(matrix, position, mirror_mode):
            # Layout matches CoreView in Core.metal, with column-major matrices.
            values = np.empty((19, 4), "f4")
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (self.width, self.height, casters is not None, mirror_mode),
                (getattr(scene, 'clouds', 0), getattr(scene, 'stars', 0), 0, 0),
            ]
            return values

        main = view(vp, eye, int(reflection))
        reflected = None
        if reflection:
            mirror = np.diag([1., 1., -1., 1.])
            mirror[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ mirror, mirrored_eye, -1)

        rgb = np.empty((self.height, self.width, 3), np.uint8)
        error = ct.create_string_buffer(4096)
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("Renderer has been closed")
            status = self._lib.ashen_core_draw(
                self._handle, vertices.ctypes.data, len(vertices),
                None if casters is None else casters.ctypes.data,
                0 if casters is None else len(casters),
                main.ctypes.data, None if reflected is None else reflected.ctypes.data,
                rgb.ctypes.data, error, len(error),
            )
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))
        return rgb
