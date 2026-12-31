"""A keyed pose that sends a hand through the body is told of. Nothing is said of other ways, and no pose changes."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

# Somebody small with both arms held out to the sides.
def limb(a, b, r): return {"add": "limb", "path": [[*a, r], [*b, r]]}
DOC = {"parts": {"skin": {"look": "skin", "color": "#c98f72", "body": limb((0, 0, 30), (0, 0, 74), 10), "neck": limb((0, 0, 74), (0, 0, 86), 3),
                          "head": limb((0, 0, 86), (0, 0, 92), 5), "left": limb((11, 0, 72), (45, 0, 72), 2.5), "right": limb((-11, 0, 72), (-45, 0, 72), 2.5)}},
       "bones": {"body": [[0, 0, 30], [0, 0, 52], [0, 0, 74]],
                 "left_arm": {"points": [[10, 0, 72], [26, 0, 72], [40, 0, 72], [45, 0, 72]], "on": "body", "as": "arm"},
                 "right_arm": {"points": [[-10, 0, 72], [-26, 0, 72], [-40, 0, 72], [-45, 0, 72]], "on": "body", "as": "arm"}}}


def hand(x, y, z): return {"left_arm": {"at": [x, y, z], "elbow": [1, .3, 0]}}
FRONT, BACK, BESIDE = hand(0, -14, 52), hand(0, 14, 50), hand(26, 0, 50)
def keys(*poses): return [{"at": 1.5*i, "pose": p} for i, p in enumerate(poses)]


class Thrown(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from studio import clay
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        change = mock.patch.object(clay, "KEPT", Path(kept.name))
        change.start()
        cls.addClassCleanup(change.stop)
        from studio.sculpture import build
        cls.made = build(DOC)

    def told(self, pose):
        from studio import thrown
        return thrown.jumps(self.made.bones, (), pose)

    def test_a_hand_through_the_body(self):
        for way in (keys(FRONT, BACK), keys(BACK, FRONT)):
            (arm, at), = self.told(way)
            self.assertEqual(arm, "left_arm")
            self.assertTrue(.5 < at < 1., at)

    def test_once_for_each_way(self):
        got = self.told(keys(FRONT, BACK, FRONT))
        self.assertEqual(len(got), 2)
        self.assertLess(got[0][1], 1.5)
        self.assertGreater(got[1][1], 1.5)

    def test_ways_round_the_body_and_keys_that_do_not_move(self):
        for way in (keys(FRONT, BESIDE), keys(BESIDE, BACK), keys(FRONT, BESIDE, BACK), keys(BACK, BACK), keys(FRONT), {"left_arm": [0, 0, 20]}, None):
            self.assertEqual(self.told(way), [], way)

    def fresh(self):
        """The skeleton with nothing remembered of poses."""
        bones = self.made.bones
        for name in ("_thrown", "_ways"): bones.__dict__.pop(name, None)
        return bones

    def test_it_goes_by_where_the_wrist_is_drawn(self):
        from studio import thrown
        def moved(pose, when):
            """What is said of `pose` when whatever keeps the arm out moves it 10 cm at once."""
            bones = self.fresh(); i = bones.named["left_arm"]; a, b = bones.start[i], bones.start[i+1]
            def standing(t, do=(), pose=None, life=0., heading=None):
                R, T = bones.placed(t, do, pose, life, heading)
                if t >= when: T = T.copy(); T[a:b] += [0, 0, .1]
                return R, T
            with mock.patch.object(bones, "standing", standing):
                return thrown.jumps(bones, (), pose)
        self.assertEqual(moved(keys(FRONT, BESIDE), .75), [("left_arm", .75)])
        quick = [{"at": 0, "pose": FRONT}, {"at": .125, "pose": BESIDE}]
        self.assertEqual(moved(quick, 2/24), [])          # the keys fling the hand as far themselves
        self.fresh()

    def test_no_pose_changes(self):
        from studio import thrown
        pose, times = keys(FRONT, BACK), np.arange(0, 37)/24
        bones = self.fresh(); before = [bones.standing(t, (), pose, 0.) for t in times]
        bones = self.fresh(); self.assertTrue(thrown.jumps(bones, (), pose))
        for t, (R, T) in zip(times, before):
            got = bones.standing(t, (), pose, 0.)
            np.testing.assert_array_equal(got[0], R)
            np.testing.assert_array_equal(got[1], T)

    def check(self, found):
        got = [f for f in found if f["id"] == "through"]
        self.assertEqual(len(got), 1, found)
        self.assertRegex(got[0]["what"], r"left hand jumps at 0\.\d\d s\. Its keys lead it through the body")
        self.assertIn("Add a key", got[0]["fix"])

    def test_a_python_shot_is_told(self):
        from studio.direct import Script
        from studio.notice import look
        shot = lambda pose: Script("-", check=True, text=f"""
DURATION = 1.5
def build(s, t):
    s.camera((0, -4, 1.2), (0, 0, .6), 35)
    s.sculpt({DOC!r}, pose={pose!r}, name="actor", life=0)
""".encode())
        self.check(look(shot(keys(FRONT, BACK)), 1.5, check=True)["found"])
        self.check(look(shot(keys(FRONT, BACK)), 1.5)["found"])
        self.assertNotIn("through", [f["id"] for f in look(shot(keys(FRONT, BESIDE)), 1.5, check=True).get("found", [])])

    def test_a_scene_is_told(self):
        from studio import sculpture
        from studio.notice import look
        from studio.scene import Shot
        with mock.patch.object(sculpture, "load", lambda name: self.made):
            data = lambda pose: {"version": "1", "materials": {"plain": {"color": "#888888"}}, "duration": 1.5, "camera": {"eye": [0, -4, 1.2], "target": [0, 0, .6], "fov": 35},
                                 "objects": {"actor": {"shape": "sculpture", "sculpture": "somebody", "material": "plain", "pose": pose, "life": 0}}}
            self.check(look(Shot(data(keys(FRONT, BACK))), 1.5, check=True)["found"])
            self.assertNotIn("through", [f["id"] for f in look(Shot(data(keys(FRONT, BESIDE))), 1.5, check=True).get("found", [])])


if __name__ == "__main__":
    unittest.main()
