"""Bounded, shot-stable refinement of Studio primitives before Metal upload."""
from functools import lru_cache
import math

import numpy as np
from ashen_core import Mesh
from .sculpt import triangle_count
from .world import grid, settle


def rounded_box(scale, steps):
    # Each face owns half of the neighbouring bevels. Project its border
    # onto a sphere swept around a smaller box. Adjacent patch seams match.
    size = np.asarray(scale)
    radius = .045 * min(size)
    core = size * .5 - radius
    edge = np.linspace(0., 1., steps+1)
    axis = np.r_[-edge[::-1], edge]
    sign = np.repeat([-1., 1.], steps+1)
    patches = []
    for k in range(3):
        i, j = (k+1)%3, (k+2)%3
        for side in (-1, 1):
            n = np.empty((len(axis), len(axis), 3))
            c = np.empty_like(n)
            n[...,k], n[...,i], n[...,j] = side, side*axis, axis[:,None]
            c[...,k], c[...,i], c[...,j] = side, side*sign, sign[:,None]
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            # Invert the instance scale here so the fillet is circular in
            # world space. The renderer applies inverse transpose to normals.
            patches.append(grid((c*core+radius*n)/size + (0,0,.5), n*size))
    return Mesh(np.vstack([g.positions for g in patches]), np.vstack([g.normals for g in patches]))


def smooth_drum(scale, sides, steps):
    size = np.asarray(scale)
    radius = .065 * min(size)
    # Quarter-circle rims, straight wall and separate flat caps. For an
    # elliptical section, the outward XY normal differs from the radius.
    phi = np.arange(sides+1) * (math.tau/sides)
    circle = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    out = circle / size[:2]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    # Inset ellipse keeps even very thin oval caps convex.
    inner = circle * (size[:2]*.5-radius)
    a = np.linspace(0., math.pi*.5, steps+1)
    angle = np.r_[a-math.pi*.5, a]
    n = np.empty((len(angle), sides+1, 3))
    n[...,:2] = np.cos(angle)[:,None,None]*out
    n[...,2] = np.sin(angle)[:,None]
    p = n * radius
    p[...,:2] += inner
    p[...,2] += np.repeat([radius, size[2]-radius], steps+1)[:,None]
    wall = grid(p/size, n*size)
    caps = []
    for z in (0, 1):
        cap = np.zeros((sides, 3, 3))
        cap[...,2] = z
        rim = inner / size[:2]
        if not z:
            rim = rim[::-1]
        cap[:,1,:2], cap[:,2,:2] = rim[:-1], rim[1:]
        caps.append(cap.reshape(-1,3))
    return Mesh(np.vstack([wall.positions, *caps]),
                np.vstack([wall.normals, np.tile((0,0,-1), (3*sides,1)),
                           np.tile((0,0,1), (3*sides,1))]))


@lru_cache(maxsize=32)
def surface(kind, tube, scale, sides, steps):
    if kind == "box":
        return rounded_box(scale, steps)
    if kind == "cylinder":
        return smooth_drum(scale, sides, steps)
    lon = np.linspace(0., math.tau, sides+1)
    lat = (np.linspace(-math.pi/2, math.pi/2, steps+1) if kind=="sphere"
           else np.linspace(0., math.tau, steps+1))
    a, b = np.meshgrid(lon, lat)
    n = np.stack([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)], axis=-1)
    if kind == "sphere":
        return grid(n, n)
    p = n*tube
    p[...,0] += np.cos(a)
    p[...,1] += np.sin(a)
    return grid(p, n)


def extent(data, key, height):
    # Bound the entire motion with keyframe ranges, including between keys.
    # A close approach anywhere in the take selects detail for every frame.
    tracks = data.get("tracks", {})
    def values(name, default):
        return np.asarray([v for _, v in tracks[name]] if name in tracks else [default])
    item = data["objects"][key]
    prefix = "objects."+key+"."
    camera = data["camera"]
    eye = values("camera.eye", camera["eye"])
    pos = values(prefix+"position", item.get("position", (0,0,0)))
    gap = np.maximum(0, np.maximum(eye.min(0)-pos.max(0), pos.min(0)-eye.max(0)))
    size = values(prefix+"scale", item.get("scale", (1,1,1))).max(0)
    fov = values("camera.fov", camera.get("fov",45)).min()
    for name,view in data.get("views",{}).items():
        eye = np.vstack((eye,values(f"views.{name}.eye",view["eye"])))
        fov = min(fov,values(f"views.{name}.fov",view.get("fov",45)).min())
    if data.get("views"):
        gap = np.maximum(0,np.maximum(eye.min(0)-pos.max(0),pos.min(0)-eye.max(0)))
    radius = max(size)
    if item["shape"] == "cylinder":
        radius = max(size[:2])*.5
    focal = height*.5/math.tan(math.radians(fov*.5))
    return focal*radius/max(.01, np.linalg.norm(gap)-radius)


def segments(pixels):
    # Approximate chord error R*pi^2/(2*N^2) below 0.12 px, within limits.
    return min(256, max(48, 8*math.ceil(math.sqrt(42*pixels)/8)))


class Refinement:
    def __init__(self, data, height):
        self.objects = data.get("objects")
        self.radii = {} if not self.objects else {
            key: extent(data,key,height) for key,item in self.objects.items()
            if item["shape"] in ("ring","cylinder","sphere","box")}
        # Arbitrary Python animation has no enumerable camera tracks. Use
        # the target size for a stable detail level without running it ahead.
        self.height = height

    def apply(self, scene, names):
        original = sum(triangle_count(obj.mesh) for obj in scene.objects)
        remaining = max(0, 750000-original)
        refined = limited = 0
        for key, obj in zip(names if self.objects else range(len(scene.objects)), scene.objects):
            if self.objects:
                item = self.objects[key]
                kind, tube = item["shape"], item.get("tube",.035)
            else:
                kind, tube = getattr(obj,"studio_primitive",(None,None))
            if kind not in ("ring","cylinder","sphere","box"):
                continue
            pixels = self.radii.get(key, self.height*.45)
            count = segments(pixels)
            scale = ()
            if kind in ("box","cylinder"):
                size = np.linalg.norm(obj.transform, axis=0)
                scale = tuple(np.round(size/size.min(), 7))
                steps = 2 if pixels < 120 else 3 if pixels < 500 else 5
                if kind == "box":
                    count = 0
                else:
                    count = max(80, count)
            elif kind == "sphere":
                count = max(80, count)
                steps = count//2
            else:
                count = max(144, count)
                steps = min(64, max(16, 4*math.ceil(math.sqrt(42*pixels*tube)/4)))
            base = len(obj.mesh.positions)//3
            # Reserve every remaining object's base cost. Avoid an allocation
            # if the requested level would exceed the scene triangle budget.
            cost = (12*(2*steps+1)**2 if kind=="box" else
                    4*count*(steps+1) if kind=="cylinder" else 2*count*steps)
            if cost-base > remaining:
                limited += 1
                continue
            obj.mesh = settle(surface(kind,tube,scale,count,steps))
            remaining -= cost-base
            refined += 1
        return dict(base_triangles=original, refined=refined, budget_limited=limited)
