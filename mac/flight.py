"""Ashen Bridge for Metal. Adapted from Reach passes, ambient and bridge.py.
Original scene and camera by Nick, Copyright 2026 Nick, Apache-2.0.
"""
import ctypes as ct
from hashlib import sha256
from math import cos, sin, sqrt
from pathlib import Path

import numpy as np
from PIL import Image

from ashen_core.ordered_v1 import Sample
from reach import landscape, route
from reach.mesh import STONE, FALL, norm
from reach.resources import ROOT, ART, DEM

MAC = Path(__file__).resolve().parent
SHADER = MAC / "metal/Bridge.metal"
PATTERN = ((-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125),
           (-.438,.188),(.312,-.312),(.062,.438),(-.188,-.062))


def native():
    lib = ct.CDLL(str(MAC.parent / ".build/ashen.dylib"))
    ptr, uint, string = ct.c_void_p, ct.c_uint, ct.c_char_p
    signature = {
        "reachError": (string, []), "reachCreate": (ptr, [string, uint, uint, uint]),
        "reachName": (string, [ptr]), "reachSeconds": (ct.c_double, [ptr]),
        "reachDestroy": (None, [ptr]), "reachTexture": (ct.c_bool, [ptr, uint, ptr, uint, uint, uint]),
        "reachPrepare": (ct.c_bool, [ptr] + [ptr, uint]*5 + [ptr]),
        "reachFrame": (ct.c_bool, [ptr, ptr, ptr, uint, ptr]),
    }
    for name, (result, args) in signature.items():
        f = getattr(lib, name)
        f.argtypes, f.restype = args, result
    return lib


class FlightRenderer:
    def __init__(self, size, samples):
        self.width, self.height = size
        self.samples = samples
        self.lib = native()
        source = SHADER.read_bytes()
        self.handle = self.lib.reachCreate(source, *size, samples)
        self.check(self.handle)
        self.device = dict(name=self.lib.reachName(self.handle).decode(), backend="Metal",
                           shader_sha256=sha256(source).hexdigest())
        self.gpu_s = 0

    def check(self, ok):
        if not ok:
            raise RuntimeError(self.lib.reachError().decode())

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.lib.reachDestroy(self.handle)
        self.handle = None

    def texture(self, slot, data):
        if data.dtype != np.uint8 or not data.flags.c_contiguous:
            raise ValueError("Expected contiguous unsigned bytes")
        if slot == 6:
            layers, h, w = data.shape
        else:
            h, w, channels = data.shape
            if channels != 4:
                raise ValueError("Expected an RGBA texture")
            layers = 1
        self.check(self.lib.reachTexture(self.handle, slot, data.ctypes.data, w, h, layers))

    def prepare(self, arrays, views):
        args = []
        for data, stride in zip(arrays, (12, 12, 3, 6, 8), strict=True):
            if (data.dtype != np.float32 or not data.flags.c_contiguous
                    or data.shape != (len(data), stride) or not len(data)):
                raise ValueError("Invalid vertex buffer")
            args.extend((data.ctypes.data, len(data)))
        self.check(self.lib.reachPrepare(self.handle, *args, views.ctypes.data))

    def frame(self, uniforms, sources):
        if (uniforms.shape != (self.samples, 43, 4) or sources.shape != (self.samples, sources.shape[1], 8)
                or any(not a.flags.c_contiguous or a.dtype != np.float32 for a in (uniforms, sources))):
            raise ValueError("Unexpected Metal constants")
        rgb = np.empty((self.height, self.width, 3), np.uint8)
        self.check(self.lib.reachFrame(self.handle, uniforms.ctypes.data, sources.ctypes.data,
                                       sources.shape[1], rgb.ctypes.data))
        self.gpu_s = self.lib.reachSeconds(self.handle)
        return rgb


def shadow_cameras(sun):
    views = np.zeros((22, 5, 4), np.float32)
    for j in range(20):
        z = (j+.5)/20
        a = j*2.39996323
        d = np.array([sqrt(1-z*z)*cos(a), sqrt(1-z*z)*sin(a), z])
        v, *_ = route.view(np.array([0.,51.,42.])+d*465, -d)
        o = np.diag([1/245, 1/245, -2/960, 1])
        o[2,3] = -1
        views[j,:4] = (o@v).T
        views[j,4,:3] = d
        views[j,4,3] = float(j>0)
    for j, (centre, radius) in enumerate((([0,84,20],215), ([0,-37,40],54)), 20):
        v, *_ = route.view(np.array(centre)+sun*390, -sun)
        o = np.diag([1/radius,1/radius,-2/820,1])
        o[2,3] = -1
        views[j,:4] = (o@v).T
    return views


class Flight:
    version = 1

    def __init__(self, settings, fps, draft):
        self.settings = settings
        self.fps, self.draft = fps, draft
        self.sun = norm(settings["sun_xyz"])
        self.paths = {f"artwork/{a}.png": ROOT / "artwork" / (a+".png") for a in ART}
        self.paths.update({DEM: ROOT/DEM, "Bridge.metal": SHADER})
        self.prepare = self.geometry, self.textures, self.lighting
        self.report = dict(settings=settings, sun=settings["sun_xyz"], stone_rgb=settings["stone_rgb"])

    def bind(self, host):
        self.gpu = host.context
        self.w, self.h = self.gpu.width, self.gpu.height

    def samples(self, k):
        if self.draft:
            return (Sample(k/30),)
        return tuple(Sample(max(0., min(8., (k+((i+.5)/8-.5)*.39)/self.fps)), x, y)
                     for i, (x,y) in enumerate(PATTERN))

    def geometry(self):
        b, self.fire, self.spray = landscape.build(self.paths[DEM])
        ids, sizes = np.unique(b[:,8], return_counts=True)
        self.report.update(triangles=len(b)//3, geometry=sha256(np.ascontiguousarray(b)).hexdigest(),
                           materials={int(m):int(n)//3 for m,n in zip(ids,sizes)},
                           fires=self.fire.tolist(), spray=self.spray.tolist())
        if tuple(self.settings["stone_rgb"]) != (1,1,1):
            b[b[:,8]==STONE,9:12] *= np.asarray(self.settings["stone_rgb"], "f4")
        falls = b[:,8] == FALL
        self.opaque, self.ribbons = b[~falls], b[falls]
        self.report.update(opaque=sha256(self.opaque).hexdigest(), fall=sha256(self.ribbons).hexdigest())

    def textures(self):
        for slot, name in ((0,"ashlar"), (1,"cliff"), (2,"facades"), (3,"sky"),
                           (8,"slate"), (9,"flagstones"), (10,"foliage")):
            with Image.open(self.paths[f"artwork/{name}.png"]) as im:
                data = np.asarray(im.convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM))
                self.gpu.texture(slot, data)
                if name == "slate" and self.settings["slate_blocks"]:
                    self.gpu.texture(0, data)
        self.rng = np.random.default_rng(5639)
        self.gpu.texture(6, self.rng.integers(0,256,(64,64,64),dtype=np.uint8))

    def lighting(self):
        rng, embers = self.rng, []
        for x,y,z,s in self.fire:
            for _ in range(76):
                embers.append([x+rng.normal()*s*1.7,y+rng.normal()*s,z+.8*s,s,
                               rng.random(),rng.uniform(.11,.31),rng.uniform(0,20),rng.random()])
        sources = [[*f,i+.13*i,0,0,0] for i,f in enumerate(self.fire)]
        sources += [[x,y,z,-max(.7,width*.51),float(30+i),0,0,0]
                    for i,(x,y,z,width) in enumerate(self.spray)]
        self.sources = np.array(sources, np.float64)
        views = shadow_cameras(self.sun)
        a = self.opaque
        casters = np.ascontiguousarray(a[a[:,8]<21, :3])
        leaves = np.ascontiguousarray(a[a[:,8]>=21][:,[0,1,2,6,7,8]])
        self.gpu.prepare((a, self.ribbons, casters, leaves, np.asarray(embers, "f4")), views)
        del self.opaque, self.ribbons
        self.report.update(embers=len(embers),targets=[self.w,self.h])
        self.constants = np.zeros((self.gpu.samples,43,4), "f4")
        self.constants[:,9:13] = views[20,:4]
        self.constants[:,13:17] = views[21,:4]
        self.constants[:,17] = (*self.sun,len(self.fire))
        self.constants[:,18:18+len(self.fire)] = self.fire
        self.constants[:,42] = self.w,self.h,1/self.w,1/self.h

    def render_samples(self, samples):
        plumes = np.empty((len(samples),len(self.sources),8), np.float32)
        for i,s in enumerate(samples):
            p,d,r,angle = route.camera(s.seconds)
            u = np.clip(min((s.seconds-3.1)/1.45,(7.15-s.seconds)/1.35),0.,1.)
            p[2] -= self.settings["lower_metres"] * u*u*(3-2*u)
            v, *_ = route.view(p,d,r)
            proj = route.perspective(angle,self.w/self.h)
            proj[0,2] += 2*s.dx/self.w
            proj[1,2] += 2*s.dy/self.h
            vp = proj@v
            self.constants[i,:4] = vp.T
            self.constants[i,4:8] = np.linalg.inv(vp).T
            self.constants[i,8] = *p,s.seconds
            order = np.argsort(-((self.sources[:,:3]-p)@d), kind="stable")
            plumes[i] = self.sources[order]
        return self.gpu.frame(self.constants,plumes)
