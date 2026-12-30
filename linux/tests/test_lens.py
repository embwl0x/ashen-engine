"""The points of an open lens: the usual spiral, the even pattern a shot can ask for, and both renderers taking them
from one place."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from studio.pupil import lens_points, pupil

ROOT = Path(__file__).resolve().parents[2]


def uneven(points, way):     # how far the shadow of the points on a line is from that of a whole disk
    shadow = np.sort(points @ way)
    share = .5 + (shadow*np.sqrt(1-shadow*shadow) + np.arcsin(shadow))/np.pi
    return max((np.arange(1, len(shadow)+1)/len(shadow) - share).max(), (share - np.arange(len(shadow))/len(shadow)).max())


def mac_core():
    """The Mac renderer's Python, under a name of its own. It loads its Metal library only when a renderer is made."""
    if "mac_core" not in sys.modules:
        folder = ROOT/"mac"/"ashen_core"
        spec = importlib.util.spec_from_file_location("mac_core", folder/"__init__.py", submodule_search_locations=[str(folder)])
        sys.modules["mac_core"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules["mac_core"]


class Points(unittest.TestCase):
    def test_the_usual_points_are_the_same_to_the_bit(self):
        for count in (1, 2, 3, 8, 9, 48, 128):
            for i in range(count):
                radius = .0005*6.5*np.sqrt((i//2+.5)/((count+1)//2))
                angle = (i//2)*2.3999632297+(i % 2)*np.pi
                np.testing.assert_array_equal(pupil(i, count, 6.5), radius*np.array([np.cos(angle), np.sin(angle)]))

    def test_even_points_leave_no_gaps_and_no_lean(self):
        for count in (1, 2, 3, 8, 9, 48, 128):
            points = lens_points(count)
            half = count // 2
            self.assertEqual(points.shape, (count, 2))
            self.assertLessEqual(float(np.hypot(*points.T).max()), 1)
            np.testing.assert_array_equal(points[0:2*half:2], -points[1:2*half:2])   # no lean in any part of a shutter
            if count % 2:
                np.testing.assert_array_equal(points[-1], (0, 0))
            for i in range(count):
                np.testing.assert_array_equal(pupil(i, count, 40, True), .02*points[i])
        usual = np.array([pupil(i, 48, 2000) for i in range(48)])                    # a lens one metre in radius
        for way in ((1, 0), (0, 1)):
            self.assertLess(uneven(lens_points(48), np.array(way)), .6*uneven(usual, np.array(way)))


class Asked(unittest.TestCase):
    def test_a_shot_asks_in_json_or_in_python(self):
        from studio.direct import Stage
        from studio.schema import Problem, moving
        from studio.scene import Shot

        data = json.loads((ROOT/"examples"/"start.json").read_text())
        self.assertFalse(getattr(Shot(data).frame(0)[0], "lens_even", False))
        data["camera"]["lens_even"] = True
        self.assertTrue(Shot(data).frame(0)[0].lens_even)
        data["camera"]["lens_even"] = "yes"
        with self.assertRaises(Problem):
            Shot(data)
        self.assertNotIn("lens_even", moving()["camera"])                           # a switch, not something a track moves

        s = Stage(0, 1)
        s.camera((0, -4, 1), (0, 0, 1), 40)
        self.assertFalse(getattr(s.scene, "lens_even", False))
        s.camera((0, -4, 1), (0, 0, 1), 40, lens_even=True)
        s.camera((0, -4, 1), (0, 0, 1), 40)                                         # the shot moves its camera on
        self.assertTrue(s.scene.lens_even)
        s.camera((0, -4, 1), (0, 0, 1), 40, lens_even=False)
        self.assertFalse(s.scene.lens_even)
        with self.assertRaises(ValueError):
            s.camera((0, -4, 1), lens_even="yes")


class Stop(Exception):
    pass


class BothRenderers(unittest.TestCase):
    def test_the_mac_renderer_asks_for_the_same_points(self):
        core = mac_core()
        module = sys.modules["mac_core.renderer"]
        scene, camera = core.Scene(), core.Camera((0, -4, 1), (0, 0, 1), 40)
        scene.aperture_mm = 40
        renderer = SimpleNamespace(width=64, height=64, _subframes=8, _offsets=np.zeros((8, 2)), _internal=np.array((64, 64)), _auto_aperture=False,
                                   _aperture=None, _focus=None, _ring={}, _device={})
        renderer._opening = lambda scene: module.Renderer._opening(renderer, scene)
        for even in (False, True, False):
            scene.lens_even = even
            for scattered in (None, 6):                              # a sweep visits the lens in an order of its own
                with patch.object(module, "pupil", side_effect=Stop) as asked, self.assertRaises(Stop):
                    module.Renderer._sample(renderer, scene, camera, True, 3, 0, None, lens=scattered, shown=None)
                asked.assert_called_once_with(3 if scattered is None else scattered, 8, 40, even)
                self.assertEqual(renderer._device.get("lens_even", False), even)

    def test_the_linux_renderer_asks_and_keeps_the_picture_in_place(self):
        """A white bar in focus or far out of it, at rest or crossing while the shutter is open: with scene.lens_even
        it stays where the usual lens has it, as wide and as bright, and without the flag nothing changes."""
        from ashen_core import Renderer
        from ashen_core import renderer as module
        from studio.direct import Stage

        def stage(x, focus, even):
            s = Stage(0, 1)
            s.camera((0, -4, 1), (0, 0, 1), 40, focus=focus, lens_even=even)
            s.light(power=2)
            s.add("box", "#ffffff", (x, 0, 1), (.08, .05, 3))
            s.add("box", "#101010", (0, 2, 1), (20, .1, 20))
            return s

        def draw(focus, even, moving, bar=True):
            with Renderer(192, 108, 256, 1, subframes=16, aperture=120, bloom=0) as r:
                poses = [(s.scene, s.view) for s in (stage((.4*(i+.5)/16-.2 if moving else 0) if bar else 50, focus, even) for i in range(16))]
                with patch.object(module, "pupil", wraps=pupil) as asked:
                    picture = r.expose(poses, 0).astype(float)[..., :3]
                self.assertEqual([call.args for call in asked.call_args_list], [(i, 16, 120, bool(even)) for i in range(16)])
                self.assertEqual(r.device.get("lens_even", False), bool(even))
                return picture

        def shape(picture, wall):     # the light the bar adds to the wall: how much, where and how wide
            row = np.clip((((picture[40:70]/255)**2.2) - ((wall[40:70]/255)**2.2)).mean((0, 2)), 0, None)
            x = np.arange(len(row))
            at = (x*row).sum()/row.sum()
            return row.sum(), at, np.sqrt(((x-at)**2*row).sum()/row.sum())

        for focus in (4.0, 1.5):
            for moving in (False, True):
                with self.subTest(focus=focus, moving=moving):
                    usual, even = draw(focus, None, moving), draw(focus, True, moving)
                    np.testing.assert_array_equal(draw(focus, False, moving), usual)
                    np.testing.assert_array_equal(draw(focus, True, moving), even)
                    (light, at, wide), (light2, at2, wide2) = (shape(usual, draw(focus, None, moving, bar=False)),
                                                               shape(even, draw(focus, True, moving, bar=False)))
                    self.assertGreater(light, .5)
                    self.assertLess(abs(at2-at), .5)
                    self.assertLess(abs(wide2-wide), .08*wide + .3)
                    self.assertLess(abs(light2-light), .08*light)
        self.assertGreater(np.abs(draw(1.5, True, False) - draw(1.5, None, False)).max(), 2)


if __name__ == "__main__":
    unittest.main()
