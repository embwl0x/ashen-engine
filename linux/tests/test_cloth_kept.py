"""Search trees of cloth that stay between steps: same result, given back with their cloth, never shared by copies."""
import copy
import gc
import os
import pickle
import sys
import unittest
from pathlib import Path

import numpy as np

from studio import cloth
from studio.cloth import Cloth


def ball(rings=12, around=18, r=.12):
    """A closed body, faces turned outward."""
    th = np.linspace(0, np.pi, rings+1)[1:-1]
    ph = np.linspace(0, 2*np.pi, around, endpoint=False)
    v = [[0, 0, r]] + [[r*np.sin(t)*np.cos(p), r*np.sin(t)*np.sin(p), r*np.cos(t)] for t in th for p in ph] + [[0, 0, -r]]
    f = [[0, 1+j, 1+(j+1) % around] for j in range(around)]
    for i in range(rings-2):
        for j in range(around):
            a, b = 1+i*around+j, 1+i*around+(j+1) % around
            f += [[a, a+around, b], [b, a+around, b+around]]
    last = 1+(rings-2)*around
    f += [[len(v)-1, last+(j+1) % around, last+j] for j in range(around)]
    return np.array(v, "f4"), np.array(f, "u4")


def dressed(n=16, body=None):
    """A sheet above a ball."""
    v, f = body or ball()
    q, quads = cloth.sheet(.4, .4, n, n)
    p = np.column_stack((q[:, 0], q[:, 2]+.2, np.full(len(q), .13)+1e-3*np.sin(40*q[:, 0]))).astype("f4")
    links, give = cloth.weave(p, quads)
    return Cloth(p, links, faces=cloth.triangles(quads), give=give, weight=2e-4, apart=.003, away=.004, skin=f), v


def carried(v, t):
    """The body goes a metre and turns half round: far from where the trees were planted."""
    a = np.pi*t
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], "f4")
    return (v@turn.T+np.array([.3*t, 0, 0], "f4")).astype("f4")


def run(c, v, frames, anew=False):
    out = []
    for i in frames:
        if anew:
            c.forget()
        out.append(c.step(i/60, 1/60, skin=carried(v, i/40), steps=12).copy())
    return np.array(out)


class KeptBetweenSteps(unittest.TestCase):
    def test_same_result_as_building_anew(self):
        a, v = dressed()
        b, _ = dressed()
        np.testing.assert_array_equal(run(a, v, range(40)), run(b, v, range(40), anew=True))

    def test_copies_and_pickles_build_their_own(self):
        c, v = dressed()
        run(c, v, range(10))
        twins = copy.deepcopy(c), pickle.loads(pickle.dumps(c))
        for twin in twins:
            self.assertIsNot(twin._kept, c._kept)
            self.assertIsNone(twin._kept[0])
        want = run(c, v, range(10, 20))
        del c
        gc.collect()
        for twin in twins:
            np.testing.assert_array_equal(run(twin, v, range(10, 20)), want)

    def test_builds_anew_for_other_contents_of_the_same_size(self):
        def layers():
            v, f = ball()
            points, links, give, faces = [], [], [], []
            for height in (.13, .145):
                q, quads = cloth.sheet(.3, .3, 14, 14)
                p = np.column_stack((q[:, 0], q[:, 2]+.15, np.full(len(q), height)+1e-3*np.sin(40*q[:, 0]))).astype("f4")
                l, g = cloth.weave(p, quads)
                at = len(points)*len(p)
                points.append(p), links.append(l+at), give.append(g), faces.append(cloth.triangles(quads)+at)
            p, links, give, faces = (np.concatenate(x) for x in (points, links, give, faces))
            return Cloth(p, links, faces=faces, give=give, weight=2e-4, apart=.005, away=.004, skin=f), v

        other = {"faces": lambda c: np.ascontiguousarray(c.faces[:, [1, 2, 0]][::-1]),
                 "skin": lambda c: c.skin[np.random.default_rng(1).permutation(len(c.skin))],     # the same body, its faces in another order
                 "flat": lambda c: c.flat*np.float32(0)}          # as made, the layers now lay on each other

        def in_place(c, name, new):
            getattr(c, name)[:] = new                             # the address stays, only what is in it changes

        for name, change in other.items():
            for how, put in (("another array", setattr), ("in place", in_place)):
                with self.subTest(f"{name}, {how}"):
                    (a, v), (b, _) = layers(), layers()
                    run(a, v, range(20)), run(b, v, range(20), anew=True)
                    for c in (a, b):
                        put(c, name, change(c))
                    np.testing.assert_array_equal(run(a, v, range(20, 40)), run(b, v, range(20, 40), anew=True))

    def test_stops_keeping_when_layers_stop_being_kept_apart(self):
        c, v = dressed()
        run(c, v, range(2))
        c.apart = 0
        run(c, v, range(2, 3))
        c.apart = .003
        run(c, v, range(3, 4))
        self.assertTrue(np.isfinite(c.p).all())

    @unittest.skipUnless(sys.platform.startswith("linux"), "reads /proc/self/statm")
    def test_given_back_with_the_cloth(self):
        body = ball(60, 90)                    # trees and lists of some 10,000 triangles: about a megabyte each
        def held():
            return int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")/1e6

        def many(count):
            for _ in range(count):
                c, v = dressed(16, body)
                c.step(0, 1/60, skin=v, steps=4)
                self.assertIsNotNone(c._kept[0])
            gc.collect()

        many(10)
        before = held()
        many(150)
        self.assertLess(held()-before, 40)


if __name__ == "__main__":
    unittest.main()
