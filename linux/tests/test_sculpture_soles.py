"""The rigid soles of a sculpture that asks for them: the walk rolls on the shape of its shoes."""
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as np

# A body on two legs, in shoes made of two parts each: a flat slab under a rounder upper.
def limb(*path): return {"add": "limb", "path": [list(q) for q in path]}
def pair(*path): return {"left": limb(*path), "right": limb(*((-x, *rest) for x, *rest in path))}
DOC = {"parts": {
    "skin": {"look": "skin", "color": "#c98f72", "body": limb((0, 0, 90, 10), (0, 0, 140, 10)), **pair((9, 0, 88, 6), (9, -.5, 47, 4.5), (9, 2, 9, 3.5))},
    "slab": {"look": "leather", "color": "#222222", **pair((9, 4, 1.5, 1.5), (9, -17, 1.5, 1.5))},
    "upper": {"look": "leather", "color": "#554433", **pair((9, 2, 6, 4.5), (9, -12, 4.5, 3.2))}},
    "bones": {"body": [[0, 0, 90], [0, 0, 115], [0, 0, 140]],
              "left_leg": {"points": [[9, 0, 88, 6], [9, -.5, 47, 5], [9, 2, 9, 4], [9, -9, 3, 3], [9, -16, 2.5, 2]], "on": "body", "as": "leg"},
              "right_leg": {"points": [[-9, 0, 88, 6], [-9, -.5, 47, 5], [-9, 2, 9, 4], [-9, -9, 3, 3], [-9, -16, 2.5, 2]], "on": "body", "as": "leg"}}}
WALK = [{"move": "walk"}]


class SculptureSoles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from studio import clay
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        change = mock.patch.object(clay, "KEPT", Path(kept.name))
        change.start()
        cls.addClassCleanup(change.stop)
        from studio.sculpture import build
        cls.plain, cls.asked = build(DOC), build({**DOC, "rigid_soles": True})

    def test_only_a_sculpture_that_asks_gets_them(self):
        self.assertEqual([leg.sole for leg in self.plain.bones.mover.walkers], [None, None])
        self.assertTrue(all(leg.sole for leg in self.asked.bones.mover.walkers))

    def test_the_soles_are_read_off_the_shoes(self):
        soles = self.asked.bones.soles(self.asked.bones.mover.walkers)
        self.assertEqual(sorted(soles), ["left_leg", "right_leg"])
        for name, side in (("left_leg", 1), ("right_leg", -1)):
            p = soles[name]
            self.assertTrue((p[:, 0]*side > 0).all())
            # Down to the floor under the slab, and as far as its heel and its tip.
            self.assertAlmostEqual(float(p[:, 2].min()), 0., delta=.004)
            self.assertAlmostEqual(float(p[:, 1].max()), .065, delta=.006)
            self.assertAlmostEqual(float(p[:, 1].min()), -.185, delta=.006)

    def test_the_soles_go_where_the_bones_go(self):
        for bones in (pickle.loads(pickle.dumps(self.asked.bones)), self.asked.bones.bare(skin=False)):
            self.assertTrue(all(leg.sole for leg in bones.mover.walkers))
        for leg, other in zip(self.asked.bones.mover.walkers, pickle.loads(pickle.dumps(self.asked.bones)).mover.walkers):
            for a, b in zip(leg.sole, other.sole):
                np.testing.assert_array_equal(a, b)

    def slip(self, made):
        """How far the lowest points of a standing shoe go along the floor in a 48th of a second, and how far they are from it."""
        from studio.bones import bent
        legs, slid, low = made.bones.mover.walkers, [], []
        made.at(1, do=WALK, life=0, hangs=False)
        path = made.bones.mover.latest.path

        def shoes(t, leg):
            parts = made.at(t, do=WALK, life=0, hangs=False)[0]
            out = []
            for n in ("slab", "upper"):
                f = made.meshes[n]
                own = np.flatnonzero((f.positions[:, 0]*leg.joints[0][0] > 0) & (f.positions[:, 2] < .08))
                out.append(bent(f.positions[own], f.bind[own], parts[n].bones))
            return np.concatenate(out)

        for t in np.arange(1., 2.6, 1/12):
            for leg in legs:
                now, then = {}, {}
                path.foot(leg, t, now)
                path.foot(leg, t+1/48, then)
                (u, duty), (v, _) = now[leg.name], then[leg.name]
                if not (u < v < duty):
                    continue
                a, b = shoes(t, leg), shoes(t+1/48, leg)
                on = a[:, 2] < a[:, 2].min()+.003
                slid.append(np.linalg.norm((b-a)[on, :2], axis=1).mean())
                low.append(a[:, 2].min())
        self.assertGreater(len(slid), 10)
        return np.mean(slid), np.array(low)

    def test_a_walk_slides_less_on_them_and_stays_on_the_floor(self):
        plain, asked = self.slip(self.plain), self.slip(self.asked)
        self.assertLess(asked[0], .5*plain[0])
        self.assertGreater(asked[1].min(), -.006)
        self.assertLess(asked[1].max(), .012)

    def lowest(self, made, do, times):
        """How low the shoes reach at each of the times."""
        from studio.bones import bent
        low = []
        for t in times:
            parts = made.at(float(t), do=do, life=0, hangs=False)[0]
            shoes = [(made.meshes[n], n) for n in ("slab", "upper")]
            near = [(f, n, np.flatnonzero(f.positions[:, 2] < .08)) for f, n in shoes]
            low.append(min(bent(f.positions[own], f.bind[own], parts[n].bones)[:, 2].min() for f, n, own in near))
        return np.array(low)

    def test_a_hop_and_a_dance_go_no_deeper_on_them(self):
        times = np.arange(0., 4., 1/12)
        for move in ("hop", "salsa"):
            plain, asked = (self.lowest(made, [{"move": move}], times) for made in (self.plain, self.asked))
            self.assertTrue((asked >= np.minimum(plain, 0)-.001).all(), move)
            self.assertGreater(asked.min(), -.003, move)

    def test_the_change_is_kept_in_the_sculpture(self):
        from studio.sculpture import merge
        self.assertIs(merge(DOC, {"rigid_soles": True})[0]["rigid_soles"], True)
        self.assertIs(merge({**DOC, "rigid_soles": True}, {"rigid_soles": False})[0]["rigid_soles"], False)


if __name__ == "__main__":
    unittest.main()
