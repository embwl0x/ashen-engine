"""The elbows of a sculpture that asks for them: skin and what is worn over it bend as one arm."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.spatial import cKDTree

# Somebody with both arms held out to the sides, in a sleeve that lies on the skin of the arm.
def limb(a, b, r): return {"add": "limb", "path": [[*a, r], [*b, r]]}
DOC = {"parts": {
    "skin": {"look": "skin", "color": "#c98f72", "body": limb((0, 0, 40), (0, 0, 80), 6), "left": limb((4, 0, 74), (44, 0, 74), 3), "right": limb((-4, 0, 74), (-44, 0, 74), 3)},
    "sleeve": {"worn": "skin", "look": "cloth", "color": "#2f6d83", "left": limb((10, 0, 74), (38, 0, 74), 3.7), "right": limb((-10, 0, 74), (-38, 0, 74), 3.7)}},
    "bones": {"body": [[0, 0, 40], [0, 0, 60], [0, 0, 80]],
              "left_arm": {"points": [[6, 0, 74], [22, 0, 74], [38, 0, 74], [44, 0, 74]], "on": "body", "as": "arm"},
              "right_arm": {"points": [[-6, 0, 74], [-22, 0, 74], [-38, 0, 74], [-44, 0, 74]], "on": "body", "as": "arm"}}}
BENT = {"left_arm.1": [0, 0, -100]}


class SculptureElbows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from studio import clay
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        change = mock.patch.object(clay, "KEPT", Path(kept.name))
        change.start()
        cls.addClassCleanup(change.stop)
        from studio.sculpture import build
        cls.plain, cls.asked = build(DOC), build({**DOC, "elbows": True})

    def posed(self, made, pose):
        from ashen_core.deform import bent
        parts = made.at(0, pose=pose, life=0)[0]
        return {n: bent(parts[n]) for n in parts}, parts

    def test_only_a_sculpture_that_asks_gets_them(self):
        self.plain.at(0, pose=BENT, life=0)
        self.assertFalse(self.plain.elbows)
        self.assertFalse(getattr(self.plain.at(0, pose=BENT, life=0)[0]["skin"], "amounts", ()))
        self.asked.at(0, pose=BENT, life=0)
        self.assertEqual(set(self.asked.elbows), {"skin", "sleeve"})

    def test_a_straight_arm_stays_as_it_was(self):
        a, b = self.posed(self.plain, {})[0], self.posed(self.asked, {})[0]
        for n in a:
            np.testing.assert_allclose(a[n].positions, b[n].positions, atol=1e-6, rtol=0)

    def test_only_a_bent_elbow_moves(self):
        (a, _), (b, parts) = self.posed(self.plain, BENT), self.posed(self.asked, BENT)
        self.assertTrue(parts["skin"].amounts and parts["sleeve"].amounts)
        for n in a:
            rest = self.plain.meshes[n].positions
            elbow = np.asarray(self.asked.bones.limbs[self.asked.bones.named["left_arm"]].joints[1], float)
            far = np.linalg.norm(rest-elbow, axis=1) > .2
            np.testing.assert_allclose(a[n].positions[far], b[n].positions[far], atol=1e-6, rtol=0)
            self.assertGreater(np.abs(a[n].positions-b[n].positions).max(), .004, n)

    def test_the_sleeve_stays_over_the_skin(self):
        def through(made):
            got = self.posed(made, BENT)[0]
            skin, sleeve = got["skin"], got["sleeve"]
            elbow = np.asarray(made.bones.limbs[made.bones.named["left_arm"]].joints[1], float)
            p = skin.positions[np.linalg.norm(skin.positions-elbow, axis=1) < .06]
            i = cKDTree(sleeve.positions).query(p)[1]
            return np.percentile(((p-sleeve.positions[i])*sleeve.normals[i]).sum(1), 99.5)
        self.assertLess(through(self.asked), max(through(self.plain), 0)+.002)

    def test_cloth_that_goes_partly_with_an_arm_does_not_tear(self):
        from ashen_core.deform import bent
        from studio.elbow import worn
        self.plain.at(0, pose=BENT, life=0)        # the parts are tied to the bones when first posed
        sleeve = self.plain.meshes["sleeve"]
        p, bind = sleeve.placed(sleeve.raw), np.array(sleeve.tie(slice(None)))
        elbow = np.asarray(self.plain.bones.limbs[self.plain.bones.named["left_arm"]].joints[1], float)
        share = np.clip((p[:, 0]-elbow[0]+.07)/.05, 0, 1)        # less and less of the arm from 2 to 7 cm above the elbow
        part = (p[:, 0] > 0) & (share < 1)
        # Which place holds which bone is the machine's own matter, so every weight is scaled, whatever it is of.
        bone, weight = bind["bone"][part], bind["weight"][part]/65535.
        rows, last, most = np.arange(len(weight)), weight.argmin(1), weight.argmax(1)
        weight[rows, last] = 0                      # the body takes the place of the least weight, the rest keep their proportions
        weight *= (share[part]/weight.sum(1))[:, None]
        weight[rows, last], bone[rows, last] = 1-share[part], 0
        units = np.round(65535*weight).astype(int)
        units[rows, most] += 65535-units.sum(1)
        bind["bone"][part], bind["weight"][part] = bone, units
        _, _, elbows = worn(self.plain.bones, [(p, bind, True)])[0]
        move = np.zeros((len(p), 3))
        for first, count, much in elbows.now(self.posed_turns()):
            rows = elbows.rows[first:first+count]
            move[rows["at"]] += much*rows["p"]
        near = np.flatnonzero(p[:, 0] > 0)
        pairs = near[cKDTree(p[near]).query_pairs(.006, output_type="ndarray")]
        jump = np.linalg.norm(move[pairs[:, 0]]-move[pairs[:, 1]], axis=1)
        self.assertGreater(np.linalg.norm(move, axis=1).max(), .004)
        cut = (share[pairs].max(1) > .9) & (share[pairs].min(1) <= .9)          # where only points with most of it used to move
        # With the fade, points 6 mm apart differ by about 4 mm, a little more or less with how the mesh falls on a machine.
        # A torn sleeve, with no fade, jumps about 12 mm.
        self.assertLess(jump[cut].max(), .006)

    def posed_turns(self):
        return self.plain.bones.standing(0, (), BENT, 0, None)[0]

    def test_fewer_points_bend_the_same(self):
        from ashen_core.deform import bent

        def shift(mesh):
            moved = bent(mesh).positions
            mesh.amounts, kept = [], mesh.amounts
            plain = bent(mesh).positions
            mesh.amounts = kept
            return moved-plain

        full = self.asked.at(0, pose=BENT, life=0)[0]["skin"]
        few = full.seen(.004)
        self.assertLess(len(few.rest.positions), len(full.rest.positions))
        by_few, by_full = shift(few), shift(full)
        self.assertGreater(np.abs(by_few).max(), .004)
        at = cKDTree(full.rest.positions).query(few.rest.positions)[1]
        self.assertLess(np.percentile(np.linalg.norm(by_few-by_full[at], axis=1), 99), .003)


if __name__ == "__main__":
    unittest.main()
