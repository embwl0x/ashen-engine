"""Native Metal port of Ashen Core 0.1.0rc6 renderer.py.

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Studio can retain immutable scene geometry across camera samples.
"""
import ctypes as ct
from functools import cache
from itertools import product
from pathlib import Path
from threading import RLock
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
    lib.ashen_core_create.argtypes = [uint, uint, uint, uint, char, char, size, uint, uint, uint]
    lib.ashen_core_create.restype = ptr
    lib.ashen_core_draw.argtypes = [ptr, ptr, size, ptr, size, ptr, ptr, ptr, char, size]
    lib.ashen_core_draw.restype = ct.c_int
    lib.ashen_core_close.argtypes = [ptr]
    lib.ashen_core_close.restype = None
    lib.ashen_core_features.argtypes = [char, size]
    lib.ashen_core_features.restype = uint
    lib.ashen_core_stats.argtypes = [ptr, ct.POINTER(uint)]
    lib.ashen_core_stats.restype = None
    return lib


@cache
def capabilities():
    name = ct.create_string_buffer(512)
    flags = _library().ashen_core_features(name, len(name))
    return dict(device=name.value.decode(errors="replace"), ray_tracing=bool(flags & 1),
                metalfx_spatial=bool(flags & 2), hevc_hardware_1080p=bool(flags & 4))


def _geometry(scene, shadows):
    items = scene.objects
    if not items:
        return np.empty((0, 16), "f4"), None
    transforms = np.asarray([item.transform for item in items])
    inverse = np.linalg.inv(transforms)
    sizes = [len(item.mesh.positions) for item in items]
    vertices = np.empty((sum(sizes), 16), "f4")
    attributes = {}
    start = 0
    for i, item in enumerate(items):
        mat = item.material
        key = (mat,item.casts_shadow)
        if key not in attributes:
            packed = (round(getattr(mat,'transmission',0)*255)
                      + 256*round(getattr(mat,'brush',0)*255)
                      + 65536*round(getattr(mat,'thickness',0)*1000))
            attributes[key] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                               getattr(mat, 'emission', 0), getattr(mat, 'tag', 0),
                               packed if item.casts_shadow else -packed-1)
        end = start + sizes[i]
        chunk = vertices[start:end]
        if np.array_equal(transforms[i],np.eye(3)):
            chunk[:,:3] = item.mesh.positions
            chunk[:,3:6] = item.mesh.normals
        else:
            chunk[:, :3] = item.mesh.positions @ transforms[i].T
            chunk[:, 3:6] = item.mesh.normals @ inverse[i]
        if np.any(item.position):
            chunk[:,:3] += item.position
        chunk[:, 6:] = attributes[key]
        if hasattr(item.mesh, "surface"):
            chunk[:, 6:12] = item.mesh.surface
        elif hasattr(item.mesh, "smoke"):
            # Grain is otherwise in [0, 1]. Reserve [2, 3] for plume seeds.
            chunk[:, 11] = 2 + item.mesh.smoke
        start = end
    normals = vertices[:, 3:6]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    casters = None
    if shadows:
        if all(item.casts_shadow for item in items):
            casters = np.ascontiguousarray(vertices[:,:3])
        else:
            mask = np.repeat([item.casts_shadow for item in items], sizes)
            if mask.any():
                casters = vertices[mask,:3]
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
    """Offscreen Metal renderer. Returns top-down RGB8, or packed P010 for HDR video."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=0, focus=None, bloom=None, detail=0):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Metal dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi") or scale not in ("native", "quality", "performance"):
            raise ValueError("Unknown lighting or MetalFX mode")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if hdr and (width % 2 or height % 2):
            raise ValueError("HDR video requires even dimensions")
        factor = {"native": 1, "quality": .75, "performance": .5}[scale]
        self._internal = tuple(max(1, round(n * factor)) for n in (width, height))
        self._size = (width, height)
        self._trace = lighting != "raster"
        self._hdr = hdr
        self._gi = gi_samples if lighting == "gi" else 0
        self._exposure = 2.0**exposure
        if type(subframes)!=int or not 1<=subframes<=32 or not 0<=aperture<=150:
            raise ValueError("Use 1–32 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes<2) or (focus is not None and (not aperture or not .001<=focus<=10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0<=detail<=1 or (bloom is not None and not 0<=bloom<=1):
            raise ValueError("Bloom and detail must be in [0,1]")
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        rank = np.arange(subframes)
        # Stratify each axis. Scramble both relative to time so motion along
        # a horizontal or vertical edge cannot cancel the pixel jitter.
        order = lambda step: np.argsort(np.argsort((rank*step) % 1))
        self._offsets = (np.column_stack((order(.754877666),order(.569840291)))+.5)/subframes-.5
        self._bloom, self._detail = bloom or 0, detail
        film = subframes>1 or bloom is not None or detail>0
        linear = film or self._trace or hdr or scale != "native" or exposure != 0
        flags = int(self._trace) | (2 if self._gi else 0) | (4 if linear else 0) | (8 if hdr else 0)
        flags |= (16 if film else 0) | (32 if subframes>1 else 0)
        self._lock = RLock()
        self._geometry_key = self._packed = self._uploaded = None
        self._lib = _library()
        if source is None:
            source = (_MAC / "metal/Core.metal").read_bytes()
        info = ct.create_string_buffer(16384)
        self._handle = self._lib.ashen_core_create(*self._internal, shadow_size, samples,
                                                   source, info, len(info), width, height, flags)
        name = info.value.decode(errors="replace")
        if not self._handle:
            raise RuntimeError(name)
        self._release = finalize(self, self._lib.ashen_core_close, self._handle)
        self._device = dict(backend="Metal", name=name, samples=samples, shadow_size=shadow_size,
                            lighting=lighting, gi_samples=self._gi, exposure=exposure,
                            scene_format="RGBA16Float" if linear else "RGBA8Unorm",
                            internal_size=self._internal, output_size=self._size,
                            scaler="MetalFX spatial" if self._internal != self._size else "none",
                            pixel_format="P010" if hdr else "RGB8", geometry_packs=0, geometry_reuses=0)
        if film:
            self._device.update(subframes=subframes, aperture_mm=aperture,
                                focus_m=focus or "target", bloom=self._bloom, detail=detail)

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        with self._lock:
            if self._release.alive and self._trace:
                stats = (ct.c_uint * 2)()
                self._lib.ashen_core_stats(self._handle, stats)
                self._device.update(acceleration_builds=stats[0], ray_pass_frames=stats[1])
            return self._device.copy()

    def close(self):
        with self._lock:
            self._release()
            self._packed = self._uploaded = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _prepare(self,scene,shadows):
        # Only immutable Studio geometry gets a token. Any moving pose,
        # material change or sun direction change invalidates reuse.
        stamp = getattr(scene,"_static_token",None)
        key = (stamp,shadows,tuple(scene.sun.direction))
        if stamp is not None and self._geometry_key == key:
            return self._packed
        vertices,casters = _geometry(scene,shadows)
        packed = (vertices,casters,_sun_matrix(casters,unit(scene.sun.direction,"sun direction")))
        self._device["geometry_packs"] += 1
        self._geometry_key = key
        self._packed = packed if stamp is not None else None
        return packed

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        # With a closed shutter only the camera sample changes. Expand the
        # refined meshes once, without caching across edits or moving poses.
        with self._lock:
            geometry = self._prepare(scene,shadows)
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry)
            return result

    def expose(self, poses, frame_time, *, shadows=True):
        """Serialize a complete exposure so two callers cannot mix samples."""
        with self._lock:
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                result = self._sample(scene,camera,shadows,i,frame_time,self._prepare(scene,shadows))
            return result

    def _sample(self, scene, camera, shadows, i, frame_time, geometry=None):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        total = self._subframes
        jitter = np.zeros(2)
        if total > 1:
            # A centred, fixed pattern avoids introducing noise between frames.
            if total==4:
                offset = ((-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125))[i]
            else:
                offset = self._offsets[i]
            jitter = 2*np.asarray(offset)/self._internal
            if self._aperture:
                # Off-axis thin lens. Translate the pupil and counter-shift
                # projection so all rays agree on the chosen focal plane.
                radius = .0005*self._aperture*np.sqrt((i//2+.5)/((total+1)//2))
                angle = (i//2)*2.3999632297+(i%2)*np.pi
                pupil = radius*np.array([np.cos(angle),np.sin(angle)])
                distance = self._focus or getattr(scene,"focus_m",None) or np.linalg.norm(np.asarray(camera.target)-eye)
                focal = np.linalg.norm(vp[:2,:3],axis=1)
                delta = (pupil/focal) @ vp[:2,:3]
                eye = eye+delta
                vp[:,3] -= vp[:,:3] @ delta
                vp[:2] += np.outer(pupil*focal/distance,vp[3])
            vp[:2] -= np.outer(jitter,vp[3])
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        vertices, casters, light = geometry
        repeat = self._uploaded is geometry
        if repeat:
            self._device["geometry_reuses"] += 1

        def view(matrix, position, mirror_mode):
            # Layout matches CoreView in Core.metal, with column-major matrices.
            values = np.empty((22, 4), "f4")
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (*self._internal, casters is not None, mirror_mode),
                (getattr(scene, 'clouds', 0), getattr(scene, 'stars', 0), self._gi, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, int(repeat)),
                (*getattr(scene,"area_position",(0,0,0)),getattr(scene,"area_radius",0)),
            ]
            return values

        main = view(vp, eye, int(reflection))
        reflected = None
        if reflection and not self._trace:
            mirror = np.diag([1., 1., -1., 1.])
            mirror[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ mirror, mirrored_eye, -1)

        rgb = None
        if i+1==total:
            rgb = (np.empty((self.height * 3 // 2, self.width), np.uint16) if self._hdr
                   else np.empty((self.height, self.width, 3), np.uint8))
        error = ct.create_string_buffer(4096)
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("Renderer has been closed")
            self._uploaded = None
            status = self._lib.ashen_core_draw(
                self._handle, vertices.ctypes.data, len(vertices),
                None if casters is None else casters.ctypes.data,
                0 if casters is None else len(casters),
                main.ctypes.data, None if reflected is None else reflected.ctypes.data,
                None if rgb is None else rgb.ctypes.data, error, len(error),
            )
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))
        # Retain a reference only when a later sample can reuse this buffer.
        if self._packed is geometry or i+1<total:
            self._uploaded = geometry
        return rgb
