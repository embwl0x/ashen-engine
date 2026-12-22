"""Deterministic geometry shared by the editor, stills and movie exports."""
import numpy as np

from ashen_core import Mesh, box, cylinder, ring


def grid(points, normals):
    h, w = points.shape[:2]
    first = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)).ravel()
    ids = (first[:, None] + [0, 1, w, w, 1, w + 1]).ravel()
    return Mesh(points.reshape(-1, 3)[ids], normals.reshape(-1, 3)[ids])


def sphere():
    lon, lat = np.meshgrid(np.linspace(0, np.pi * 2, 81), np.linspace(-np.pi/2, np.pi/2, 41))
    p = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)
    return grid(p, p)


def terrain(rng):
    from scipy.ndimage import zoom
    # Ridged noise on a two-metre tile. Leave a valley along its centre.
    n = 129
    x, y = np.meshgrid(*[np.linspace(-1, 1, n)] * 2)
    noise = sum(zoom(rng.normal(size=(q, q)), n/q) * .53**i
                for i, q in enumerate((5, 10, 20, 40, 80)))
    z = np.maximum(0, np.abs(x + .07*np.sin(6*y)) - .14)**.75 * (.58 + .24*noise)
    dy, dx = np.gradient(z, 2/(n-1))
    normals = np.stack([-dx, -dy, np.ones_like(x)], axis=-1)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    return grid(np.stack([x, y, z], axis=-1), normals)


def city(rng, count):
    side = int(np.ceil(np.sqrt(count)))
    cells = rng.permutation(side**2)[:count]
    xy = (np.stack([cells % side, cells // side], axis=1) + .5) * (2 / side) - 1
    heights = rng.uniform(.15, 1, count)**2 * (1.1 - .52*np.linalg.norm(xy, axis=1))
    sizes = np.column_stack([rng.uniform(.6, 1.65, (count, 2))/side, heights])
    tower = box()
    points = tower.positions * sizes[:, None, :]
    points[:, :, :2] += xy[:, None, :]
    return Mesh(points.reshape(-1, 3), np.tile(tower.normals, (count, 1)))


class Sparks:
    """One batched mesh, evaluated directly at a given time under gravity."""
    def __init__(self, rng, count):
        self.phase = rng.random((count, 1))
        self.velocity = rng.normal(size=(count, 3)) * [.42, .42, .36] + [0, 0, 2]
        self.size = rng.uniform(.002, .009, (count, 1, 1))
        tips = np.array([[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,2], [0,0,-2]])
        self.points = tips[[4,0,2,4,2,1,4,1,3,4,3,0,5,2,0,5,1,2,5,3,1,5,0,3]]
        self.normals = np.tile(self.points, (count, 1))

    def at(self, time):
        age = (time + self.phase) % 1
        xyz = self.velocity * age
        xyz[:, 2] -= 2 * age[:, 0]**2
        p = xyz[:, None, :] + self.points * self.size * (1 - age[:, None, :])
        return Mesh(p.reshape(-1, 3), self.normals)


def geometry(item):
    shape = item["shape"]
    rng = np.random.default_rng(item.get("seed", 0))
    if shape == "terrain":
        return terrain(rng)
    if shape == "city":
        return city(rng, item.get("count", 225))
    if shape == "sparks":
        return Sparks(rng, item.get("count", 512))
    if shape == "ring":
        return ring(1, item.get("tube", .035), 144, 16)
    return {"sphere": sphere, "box": box, "cylinder": cylinder}[shape]()
