"""Procedural triangle patches in millimetres. Local +Z is up, the face looks down -Y."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator

from ashen_core import Material

# The negative grain channel selects a built-in surface in Core.metal. The other
# two finish components carry continuous local coordinates for the shader.
SKIN, LIP, HAIR, EYE, FABRIC, LEATHER, INK = range(-1, -8, -1)


@lru_cache(maxsize=128)
def pigment(hexcode):
    return Material(hexcode).linear_rgb().astype("f4")


def norm(a):
    return a / np.maximum(1e-14, np.linalg.norm(a, axis=-1, keepdims=True))


def rotate(x=0, y=0, z=0):
    sx, sy, sz = np.sin(np.radians([x, y, z]))
    cx, cy, cz = np.cos(np.radians([x, y, z]))
    return np.array(((cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx),
                     (sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx),
                     (-sy, cy*sx, cy*cx)), dtype="f4")


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


@lru_cache(maxsize=96)
def indices(h, w):
    a = (np.arange(h-1)[:, None]*w + np.arange(w-1)).ravel()
    return (a[:, None] + [0, 1, w, w, 1, w+1]).ravel()


class Sculpt:
    def __init__(self):
        self.parts = []

    def patch(self, p, color, kind, *, uv=None, loop=False, flip=False):
        """Keep the grid indexed until the last pose transform."""
        h, w = p.shape[:2]
        u, v = np.gradient(p, axis=1), np.gradient(p, axis=0)
        if loop:
            u[:, 0] = u[:, -1] = (p[:, 1]-p[:, -2])*.5
        n = norm(np.cross(u, v))
        n[np.linalg.norm(n, axis=-1) < .1] = (0, 0, 1)
        if flip:
            n = -n
        attr = np.empty((h, w, 6), "f4")
        attr[:, :, :3] = color
        if uv is None:
            uv = p[..., 0] + .37*p[..., 1], p[..., 2] - .57*p[..., 1]
        attr[..., 3], attr[..., 4] = uv
        attr[..., 5] = kind
        self.parts.append((np.asarray(p, "f4").reshape(-1, 3), n.astype("f4").reshape(-1, 3),
                           attr.reshape(-1, 6), indices(h, w).reshape(-1, 3)[:, ::-1].ravel()
                           if flip else indices(h, w)))

    def place(self, piece, offset, rotation):
        for p, n, attr, ids in piece.parts:
            self.parts.append((p @ rotation.T + offset, n @ rotation.T, attr, ids))

    def ribbons(self, paths, half_width, color):
        """Batch thin tapered locks without connecting neighbouring strips."""
        h, count = paths.shape[:2]
        p = np.repeat(paths.transpose(1,0,2)[:, :, None], 2, axis=2)
        p[...,0] += half_width*[-1,1]
        tangent = np.gradient(paths, axis=0)
        n = norm(np.cross(tangent, [1,0,0])).transpose(1,0,2)
        attrs = np.tile([*color,0,0,INK], (count*h*2,1))
        ids = indices(h,2)[None,:]+np.arange(count)[:,None]*h*2
        self.parts.append((p.reshape(-1,3).astype("f4"), n.reshape(-1,3).repeat(2,0).astype("f4"),
                           attrs.astype("f4"), ids.ravel()))

    def arrays(self):
        p, n, a, ids = zip(*self.parts)
        starts = np.cumsum([0]+[len(v) for v in p[:-1]])
        order = np.concatenate([i+start for i, start in zip(ids, starts)])
        return tuple(np.concatenate(v)[order] for v in (p, n, a))

    def oval(self, center, radii, color, kind, rot=None, steps=16):
        a = np.linspace(0, np.pi*2, steps+1)
        b = np.linspace(-1.564, 1.564, steps//2+1)[:, None]
        p = xyz(np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b))*radii
        if rot is not None:
            p = p @ rot.T
        self.patch(p + center, color, kind, loop=True)

    def tube(self, points, radii, color, kind, steps=10, guide=(1, 0, 0), deform=None):
        """Sweep elliptical rings along a continuous path, including bent limbs."""
        p = np.asarray(points, float)
        d = norm(np.gradient(p, axis=0))
        b = norm(np.cross(d, guide))
        a = np.cross(b, d)
        angles = np.linspace(0, 2*np.pi, steps+1)[None, :, None]
        r = np.asarray(radii)
        if r.ndim == 1:
            r = np.column_stack((r, r))
        grid = p[:, None] + (a*r[:, :1])[:, None]*np.cos(angles) + (b*r[:, 1:])[:, None]*np.sin(angles)
        if deform is not None:
            grid = deform(grid)
        self.patch(grid, color, kind, loop=True)


def profile(table, samples=3):
    values = np.array(table)
    x = np.arange(len(table))
    return PchipInterpolator(x, values)(np.linspace(0, x[-1], x[-1]*samples+1)).T
