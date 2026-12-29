"""Fabrics given by measured properties: mass goes by area, bending by the angle between triangles."""
import sys
import unittest

import numpy as np
from scipy.spatial import Delaunay

if sys.platform == "linux":
    from studio import cloth, fabrics

G = 9.81


def strip(length, width, step, turn=0., seed=1):
    """A horizontal strip along x, clamped at x <= 0: points, triangles and which points are held. The triangles are nearly
    equilateral with sides of about `step`, like those of a garment, laid at `turn` degrees."""
    a = np.radians(turn)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    reach = int(2*(length+width)/step)+8
    i, j = np.meshgrid(np.arange(-reach, reach+1), np.arange(-reach, reach+1))
    q = np.stack(((i+.5*j)*step, j*step*np.sqrt(3)/2), -1).reshape(-1, 2) @ R.T
    q += np.random.default_rng(seed).normal(0, .06*step, q.shape)
    q = q[(q[:, 0] > -2.2*step) & (q[:, 0] < length+.45*step) & (q[:, 1] > -.3*step) & (q[:, 1] < width+.3*step)]
    faces = Delaunay(q).simplices
    e = q[faces]
    side = np.stack([np.linalg.norm(e[:, k]-e[:, k-1], axis=1) for k in range(3)], 1)
    u, v = e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]
    area = np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0])/2
    faces = faces[(4*np.sqrt(3)*area/(side**2).sum(1) > .4) & (side.max(1) < 1.8*step)]      # no slivers along the rim
    used, faces = np.unique(faces, return_inverse=True)
    q = q[used]
    return np.c_[q, np.ones(len(q))], faces.reshape(-1, 3), q[:, 0] <= .1*step


def sag(name, length, step, *, turn=0., width=.04, seconds=1.5, **kw):
    """How far the free end of a clamped strip hangs below the clamp, in metres."""
    p, faces, held = strip(length, width, step, turn)
    spec = fabrics.fabric(name, p, faces, fixed=held, **kw)
    c = cloth.Cloth(p, **spec, damping=8, lift=0, gust=0)
    for i in range(int(seconds*60)):
        c.step(i/60, 1/60, steps=32)
    end = p[:, 0] >= length-.4*step
    return float((1.-c.p[end, 2]).mean())


def cantilever(name, length, axis=0):
    """Small deflection of a clamped strip under its own weight: q L**4 / (8 B)."""
    f = fabrics.FABRICS[name]
    B = np.atleast_1d(f["bend"])
    return f["density"]*G*length**4/(8*B[min(axis, len(B)-1)])


@unittest.skipUnless(sys.platform == "linux", "Needs the Linux native cloth")
class Fabrics(unittest.TestCase):
    def test_mass_goes_by_area_at_any_density_of_the_mesh(self):
        for step in (.01, .004):
            p, faces, _ = strip(.1, .04, step)
            spec = fabrics.fabric("denim", p, faces)
            mass = (spec["weight"]/spec["freedom"]).sum()
            area = np.linalg.norm(np.cross(p[faces[:, 1]]-p[faces[:, 0]], p[faces[:, 2]]-p[faces[:, 0]]), axis=1).sum()/2
            self.assertAlmostEqual(mass, fabrics.FABRICS["denim"]["density"]*area, delta=mass*.001)

    def test_a_clamped_strip_hangs_as_its_measured_bending_says_in_two_densities(self):
        for name, length in (("leather", .045), ("cotton", .035)):
            want = cantilever(name, length)
            coarse, fine = (np.mean([sag(name, length, step, turn=t) for t in (0, 30)]) for step in (.01, .007))
            self.assertLess(abs(coarse/want-1), .35, (name, coarse, want))
            self.assertLess(abs(fine/want-1), .35, (name, fine, want))
            self.assertLess(abs(coarse/fine-1), .25, (name, coarse, fine))

    def test_fabrics_differ_as_measured(self):
        hang = {name: sag(name, .025, .005) for name in ("leather", "denim", "cotton", "jersey")}      # weight over stiffness, so cotton beats denim
        self.assertLess(hang["leather"], hang["denim"]*1.6)
        self.assertLess(hang["denim"], hang["cotton"])
        self.assertLess(hang["cotton"], hang["jersey"])

    def test_cotton_is_softer_across_the_weft(self):
        along, across = (np.mean([sag("cotton", .02, .004, turn=t, warp=w) for t in (0, 30, 45)]) for w in ((1, 0, 0), (0, 1, 0)))
        self.assertLess(along*1.25, across)      # triangles only partly tell the two apart: measured the stiffnesses differ 2.5 times

    def test_twice_the_same_and_without_hinges_as_before(self):
        a, b = sag("denim", .025, .005, seconds=.3), sag("denim", .025, .005, seconds=.3)
        self.assertEqual(a, b)
        p, quads = cloth.sheet(.1, .1, 11, 11)
        links, give = cloth.weave(p, quads)
        faces = cloth.triangles(quads)
        held = p[:, 2] >= -1e-9
        one = cloth.Cloth(p, links, faces=faces, give=give, freedom=(~held)*1.)
        two = cloth.Cloth(p, links, faces=faces, give=give, freedom=(~held)*1., hinges=np.zeros((0, 4), "u4"), hinge_give=0)
        for i in range(20):
            one.step(i/60, 1/60, wind=(0, 1, 1))
            two.step(i/60, 1/60, wind=(0, 1, 1))
        np.testing.assert_array_equal(one.p, two.p)


if __name__ == "__main__":
    unittest.main()
