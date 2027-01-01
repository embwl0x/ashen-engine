"""The folds an expression presses into the face of a sculpture that asks with `wrinkles`."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

# Just a face that can move, on the body every person starts from.
DOC = {"measures": {"smile": 0}, "parts": {
    "skin": {"from": "body", "look": "skin", "color": "#c98a6a"},
    "eyes": {"eye": [3.12, -7.0, 156.8], "iris": .6, "color": "#4a4026", "mirror": True},
    "brows": {"grow": "brows", "on": "skin", "color": "#35261d"},
    "mouth": {"mouth": True, "on": "skin"}},
    "shapes": {"grin": {"shift": {"left mouth corner": [.4, 0, .6], "right mouth corner": [-.4, 0, .6]}}}}


class Asked(unittest.TestCase):
    def test_a_change_takes_the_word_and_its_depth(self):
        from studio.schema import Problem
        from studio.sculpture import merge
        doc = {"parts": {"thing": {"look": "matte"}}}
        for said, kept in ((True, 1), (.5, .5), (2, 2)):
            got = merge(doc, {"wrinkles": said})[0]
            self.assertEqual(got["wrinkles"], kept)
            self.assertNotIn("wrinkles", got["parts"])
            for off in (None, False, 0):
                self.assertNotIn("wrinkles", merge(got, {"wrinkles": off})[0])
        for bad in (3, -1, "deep", [1], float("nan")):
            with self.assertRaises(Problem, msg=bad):
                merge(doc, {"wrinkles": bad})


class Face(unittest.TestCase):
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

    def parts(self, asked=1, t=0., life=0, face=None, **more):
        """The parts in a pose, of the sculpture with or without the word."""
        if asked:
            self.made.doc["wrinkles"] = asked
        else:
            self.made.doc.pop("wrinkles", None)
        self.made.last = None, None
        return self.made.at(t, face=face, life=life, **more)[0]

    def told(self, **pose):
        from ashen_core import wrinkles
        return wrinkles.told(self.parts(**pose)["skin"])

    def pieces(self, told):
        """Every piece a shader gets, as its two ends with their depths."""
        count = int(sum(told["foldSpan"][:told["foldCount"], 1]))
        return told["foldFrom"][:count], told["foldTo"][:count]

    def deepest(self, **pose):
        told = self.told(**pose)
        return 0. if told is None else float(-self.pieces(told)[0][:, 3].min())

    def test_only_a_sculpture_that_asks_has_them(self):
        from ashen_core.deform import pose_scene
        from studio.direct import Stage
        for asked in (0, 1):
            parts = self.parts(asked, face={"smile": 1})
            self.assertEqual(hasattr(parts["skin"], "wrinkled"), bool(asked))
            stage = Stage(0, 1)
            for name, mesh in parts.items():
                stage.add(mesh, name=name)
            posed = [o.mesh for o in pose_scene(stage.scene).objects]
            self.assertEqual(sum(getattr(m, "folds", None) is not None for m in posed), asked)

    def test_a_resting_face_has_none(self):
        self.assertIsNone(self.told())
        self.assertIsNone(self.told(face={"smile": 0, "brow": 0}))
        # A living face blinks by itself, breathes and moves its head, and none of that creases it.
        for t in np.arange(0, 9, .1):
            self.assertIsNone(self.told(t=float(t), life=1), t)
        self.assertIsNone(self.told(pose={"head": [15, 10, 25]}))

    def test_folds_come_and_go_with_the_expression(self):
        for face, full in (("smile", 1.), ("brow", 1.), ("brow", -1.)):
            with self.subTest(face=face, full=full):
                depth = np.array([self.deepest(face={face: full*a}) for a in np.linspace(0, 1, 41)])
                self.assertEqual(depth[0], 0)
                self.assertGreater(depth[-1], .2)                       # millimetres
                self.assertGreaterEqual(np.diff(depth).min(), -1e-4)
                self.assertLess(np.diff(depth).max(), .15*depth[-1])    # no jumps over a second at 40 frames
        self.assertLess(self.deepest(face={"smile": .3}), .25*self.deepest(face={"smile": 1}))

    def test_each_expression_has_its_own_lines(self):
        from studio import human
        eyes = (human.EYES+self.made.lift)*10                           # mm above the floor

        def where(face):
            a, b = self.pieces(self.told(face=face))
            q = np.concatenate((a, b))
            return q[np.abs(q[:, 3]) > .03]

        up, down, shut, glad = (where(f) for f in ({"brow": 1}, {"brow": -1}, {"blink": .5}, {"smile": 1}))
        self.assertGreater(up[:, 2].min(), eyes+10)                     # across the forehead
        self.assertGreater(np.ptp(up[:, 0]), 60)
        self.assertLess(np.abs(down[:, 0]).max(), 15)                   # between the brows
        self.assertGreater(down[:, 2].min(), eyes)
        self.assertLess(np.abs(shut[:, 2]-eyes).max(), 25)              # at the eyes
        self.assertGreater(np.abs(shut[:, 0]).max(), 40)
        self.assertLess(glad[:, 2].min(), eyes-50)                      # down past the mouth
        self.assertLess(glad[:, 2].max(), eyes+20)

    def test_lids_crease_only_as_far_as_a_blink_is_asked_for(self):
        # A living face blinks by itself while a scene holds `blink` at 0.
        self.assertIsNone(self.told(face={"blink": 0}, t=1., life=1))
        from ashen_core import wrinkles
        shut = np.array([0, 0, 0, .8]*2+[0.])                       # lids all but closed, by themselves
        eye = [wrinkles.strengths(shut, asked)[0, 3] for asked in (0, .01, .1, .25, 1)]
        self.assertEqual(eye[0], 0)
        self.assertLess(eye[1], .02)
        self.assertEqual(eye[-1], eye[-2])
        self.assertEqual(eye, sorted(eye))

    def test_one_brow_creases_one_side(self):
        a, _ = self.pieces(self.told(face={"brow_left": 1}))
        deep = a[a[:, 3] < -.03]
        self.assertGreater(deep[:, 0].mean(), 15)                       # her left is +x

    def test_a_shape_counts_like_a_face(self):
        self.assertIsNotNone(self.told(shapes={"grin": 1}))
        self.assertIsNone(self.told(shapes={"grin": 0}))

    def test_the_depth_is_asked_for(self):
        one, two = (self.deepest(asked=a, face={"smile": 1}) for a in (1, 2))
        self.assertAlmostEqual(two, 2*one, places=4)

    def shoot(self, parts, **options):
        from ashen_core import Renderer
        from studio.direct import Stage
        from studio import human
        z = (human.EYES-3+self.made.lift)*.01
        stage = Stage(0, 1)
        stage.camera((0, -1.3, z), (0, 0, z), 10)
        stage.light((1, -.45, .6), ambient=.25, fog=0)
        for name, mesh in parts.items():
            stage.add(mesh, name=name)
        with Renderer(320, 320, 512, 1, **options) as renderer:
            picture = renderer.render(stage.scene, stage.view).astype(int)
            return picture, [name for name in renderer.programs if "wrinkled" in name]

    def test_the_picture(self):
        for options in ({}, {"lifelike": True}):
            with self.subTest(**options):
                for face in (None, {"smile": 1}):
                    plain, programs = self.shoot(self.parts(0, face=face), **options)
                    self.assertEqual(programs, [])
                    asked, programs = self.shoot(self.parts(1, face=face), **options)
                    if face is None:
                        self.assertEqual(programs, [])                  # nothing to draw: the very same shaders
                        np.testing.assert_array_equal(asked, plain)
                    else:
                        self.assertTrue(programs)
                        changed = np.abs(asked-plain).max(2) > 4
                        self.assertGreater(changed.sum(), 100)
                        self.assertLess(changed.sum(), changed.size//5)

    def test_paths_show_them_as_the_maps_do(self):
        """Paths light the skin in a shader of their own kind. A fold turns the skin the same way for both."""
        from ashen_core.paths import availability, installed, possible
        if not (installed() and possible()):
            self.skipTest("SlangPy or the Vulkan loader is not here")
        usable, why = availability()
        if not usable:
            self.skipTest(f"Ray tracing cannot run here: {why}")
        face = {"smile": 1, "brow": 1}
        seen = []
        for options in (dict(lifelike=True, subframes=4), dict(lifelike=True, subframes=4, paths=64)):
            plain, asked = (self.shoot(self.parts(a, face=face), **options) for a in (0, 1))
            self.assertEqual(plain[1], [])
            self.assertEqual(any(name.endswith(" paths") for name in asked[1]), bool(options.get("paths")))
            seen.append((asked[0]-plain[0]).mean(2))
        maps, paths = seen
        folds = np.abs(maps) > 8
        self.assertGreater(folds.sum(), 100)
        self.assertGreater((np.abs(paths[folds]) > 4).mean(), .5)
        self.assertGreater(np.corrcoef(maps[folds], paths[folds])[0, 1], .7)
        self.assertGreater(np.abs(paths[folds]).mean()/np.abs(maps[folds]).mean(), .5)

    def test_light_under_the_skin_does_not_smear_them(self):
        """ASHEN_SKIN_LIGHT spreads the light that entered the skin. A fold is a few pixels wide, so its own light and
        shade has to stay in place, as deep and as grey as without."""
        face = {"smile": 1, "brow": 1}
        seen = []
        for setting in ("0", "1"):
            with mock.patch.dict(os.environ, {"ASHEN_SKIN_LIGHT": setting}):
                plain, asked = (self.shoot(self.parts(a, face=face), lifelike=True, lighting="reflections")[0]
                                for a in (0, 1))
            seen.append(asked-plain)
        without, spread = seen
        folds = np.abs(without).max(2) > 8
        self.assertGreater(folds.sum(), 100)
        kept = np.abs(spread[folds]).mean(0)/np.abs(without[folds]).mean(0)
        self.assertGreater(kept.min(), .85)
        self.assertLess(np.ptp(kept), .15)                               # no colour of its own along a fold

    def test_two_faces_keep_their_own(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        from studio import human
        z = (human.EYES-3+self.made.lift)*.01

        def both(asked, *faces):
            stage = Stage(0, 1)
            stage.camera((0, -1.3, z), (0, 0, z), 22)
            stage.light((1, -.45, .6), ambient=.25, fog=0)
            for x, face in zip((-.12, .12), faces):
                for name, mesh in self.parts(asked, face=face).items():
                    stage.add(mesh, name=f"{name} {x}", pos=(x, 0, 0), shadow=False)
            with Renderer(320, 320, 512, 1) as renderer:
                return renderer.render(stage.scene, stage.view).astype(int)

        def changed(*faces):
            return np.abs(both(1, *faces)-both(0, *faces)).max(2) > 4

        one = changed({"smile": 1}, None)
        self.assertGreater(one[:, :160].sum(), 30)
        self.assertEqual(one[:, 160:].sum(), 0)
        two = changed({"smile": 1}, {"brow": 1})
        np.testing.assert_array_equal(two[:, :160], one[:, :160])
        self.assertGreater(two[:160, 160:].sum(), 30)                   # the other one's forehead

    def test_no_point_or_colour_changes(self):
        from ashen_core.deform import bent
        plain, asked = (self.parts(a, face={"smile": 1, "brow": 1})["skin"] for a in (0, 1))
        a, b = bent(plain), bent(asked)
        for name in ("positions", "normals", "surface", "corners"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


if __name__ == "__main__":
    unittest.main()
