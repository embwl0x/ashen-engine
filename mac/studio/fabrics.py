"""Cloth given by what the fabric is: mass by area, stretch, shear and bending in physical units.

    spec = fabrics.fabric("denim", points, faces, fixed=pinned)
    cloth.Cloth(points, **spec, skin=body, apart=.005)

Every particle gets the mass of the area around it, so the same fabric behaves alike on a coarse and a fine mesh.
Stretch is the stiffness of the fabric in N/m along each edge, bending is its stiffness in N·m at the angle between
two triangles. Scenes that give Cloth its own links are not affected.

A fine mesh needs more steps than the 24 that Cloth.step takes unless told, or it stretches. For points about 1 cm
apart give step(..., steps=96). At 24 a 1 m cotton sheet of 81 x 81 points held along its top hangs 1.5 cm too long,
and in a wind of 9.5 m/s its worst edge gets 2.3 times as long; at 96 that is 0.1 cm and 1.3 times. Held by two
corners it is 9 cm and 16 times at 24, 2 cm and 2.8 times at 96.

The numbers in FABRICS are taken from Physika (physika_fabrics.py, MIT OR Apache-2.0, Copyright (c) 2026 Nullframe, Inc.),
which names their sources: cotton, the thesis of Kuijpers, University of Manchester 2017; denim, Soni, Kolhatkar and Laddha 2021;
jersey, Ramaiah et al.; leather, Materials 14, 4553 (2021). The values below were copied, no code was. For leather only bending and
thickness were measured; its weight, stretch, shear and friction are ordinary values its authors assumed."""
import numpy as np

from .schema import Problem

# density kg/m2, stretch N/m (warp, weft), shear N/m, bend N·m (warp, weft), friction, thickness m
FABRICS = {
    "cotton": dict(density=.081, stretch=(3726., 1557.), shear=31.538, bend=(5.492e-6, 2.158e-6), friction=.45, thickness=.285e-3, measured=("density", "stretch", "shear", "bend", "friction", "thickness")),
    "denim": dict(density=.3536, stretch=5810., shear=197.2, bend=26.77e-6, friction=.207, thickness=.803e-3, measured=("density", "stretch", "shear", "bend", "friction", "thickness")),
    "jersey": dict(density=.1255, stretch=2363., shear=26.4, bend=.6472e-6, friction=.205, thickness=.919e-3, measured=("density", "stretch", "shear", "bend", "friction", "thickness")),
    "leather": dict(density=.65, stretch=5000., shear=1700., bend=124.55e-6, friction=.4, thickness=.96e-3, measured=("bend", "thickness")),
}
# How much a hinge must resist for a strip of triangles to hang as far as its bending stiffness says, fitted on clamped
# strips of near equilateral triangles of 7 and 10 mm, as in a garment, at 32 steps; turned different ways they differ by
# about a quarter. A grid of right triangles bent along its own lines hangs about 1.6 times further.
HINGE = 1.


def _pair(value):
    return np.broadcast_to(np.float64(value), 2)


def _area(p, faces):
    return np.linalg.norm(np.cross(p[faces[:, 1]]-p[faces[:, 0]], p[faces[:, 2]]-p[faces[:, 0]]), axis=1)/2


def hinges(faces):
    """Every edge shared by two triangles as (end, end, the point opposite in the first, in the second)."""
    t = np.asarray(faces, np.int64)
    half = np.concatenate((t[:, [0, 1, 2]], t[:, [1, 2, 0]], t[:, [2, 0, 1]]))      # edge and the point across
    key = np.sort(half[:, :2], 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    half, key = half[order], key[order]
    same = np.flatnonzero((key[1:] == key[:-1]).all(1))
    same = same[np.r_[True, np.diff(same) > 1]] if len(same) else same      # an edge of three triangles bends once
    a, b = half[same], half[same+1]
    return np.column_stack((a[:, 0], a[:, 1], a[:, 2], b[:, 2])).astype("u4")


def fabric(name, points, faces, *, fixed=None, warp=(0, 0, 1)):
    """Arguments for Cloth: links, faces, freedom, give, weight, hinges, hinge_give, slide and grip.

    name is one of FABRICS, or a dictionary of the same numbers. faces are triangles. fixed says which particles follow their pins. warp is the direction
    the threads of the warp run in the points as given; it matters only where warp and weft differ."""
    if not isinstance(name, dict) and name not in FABRICS:
        raise Problem("cloth.fabric", f"Choose one of {', '.join(FABRICS)}")
    f = name if isinstance(name, dict) else FABRICS[name]
    p = np.asarray(points, np.float64)
    t = np.ascontiguousarray(faces, "u4").reshape(-1, 3)
    if not len(t):
        raise Problem("cloth.faces", "A fabric needs triangles for its area")
    area = _area(p, t)
    mass = np.bincount(t.ravel(), np.repeat(area/3, 3), len(p))*f["density"]
    mass = np.maximum(mass, mass[mass > 0].mean()*.02)       # a particle of a sliver still weighs something
    mean = float(mass.mean())
    freedom = mean/mass
    if fixed is not None:
        held = np.asarray(fixed, bool)
        if held.ndim and held.size != len(p): raise Problem("cloth.fixed", f"Say for each of the {len(p)} points whether it follows its pin")
        freedom = np.where(held.ravel(), 0., freedom)

    up = np.asarray(warp, np.float64)/np.linalg.norm(warp)
    edges = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
    across = np.concatenate((t[:, 2], t[:, 0], t[:, 1]))
    a, b = p[edges[:, 0]]-p[across], p[edges[:, 1]]-p[across]
    cot = (a*b).sum(1)/np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12)
    links, which = np.unique(np.sort(edges, 1), axis=0, return_inverse=True)
    weight = np.bincount(which.ravel(), cot, len(links))/2       # cotangent weight: 1 along a square grid, 0 across it
    way = p[links[:, 1]]-p[links[:, 0]]
    along = ((way @ up)/np.maximum(np.linalg.norm(way, axis=1), 1e-12))**2
    stretch, shear = _pair(f["stretch"]), f["shear"]
    straight = np.clip(weight, 0, 1.5)*(along*stretch[0]+(1-along)*stretch[1])
    slant = 4*along*(1-along)                                     # an edge across the threads holds by shear
    stiff = np.maximum(straight*(1-slant)+shear*slant, shear)

    h = hinges(t)
    e = p[h[:, 1]]-p[h[:, 0]]
    length2 = (e*e).sum(1)
    one, other = _area(p, h[:, [0, 1, 2]]), _area(p, h[:, [0, 1, 3]])
    good = np.minimum(one, other) > .05*length2      # a sliver has no steady angle
    h, e, length2, two = h[good], e[good], length2[good], (one+other)[good]
    bend = _pair(f["bend"])
    # Bending along the warp turns around an edge that runs across it.
    cross = 1-((e @ up)**2)/np.maximum(length2, 1e-24)
    k = HINGE*(bend[0]*cross+bend[1]*(1-cross))*length2/np.maximum(two, 1e-12)
    order = np.random.default_rng(0).permutation(len(links))
    horder = np.random.default_rng(1).permutation(len(h))
    return dict(links=links[order].astype("u4"), faces=t, freedom=freedom.astype("f4"), give=(mean/stiff[order]).astype("f4"),        # Cloth's links take compliance times the mean weight
                weight=mean, hinges=h[horder], hinge_give=(1/np.maximum(k[horder], 1e-12)).astype("f4"),
                slide=f["friction"], grip=f["friction"])
