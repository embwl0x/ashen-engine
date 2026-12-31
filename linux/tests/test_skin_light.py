"""ASHEN_SKIN_LIGHT: light that enters the skin leaves it beside the place, and the place keeps its own colour."""
import contextlib
import io
import os
import unittest
from unittest import mock

import numpy as np

from test_lifelike import patch


def asking(value):
    return mock.patch.dict(os.environ, {"ASHEN_SKIN_LIGHT": str(value)})


def strip(x0, x1, lean=0., n=81, color=None, alive=9, finish=(0, 0, -9), z=0., half=.04):
    """A flat piece that looks up, lit as if it leant `lean` degrees from the sun over it."""
    x, y = np.meshgrid(np.linspace(x0, x1, n), np.linspace(-half, half, n), indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel(), np.full(n * n, z)))
    k = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()[:, None]
    normal = (np.sin(np.radians(lean)), 0, np.cos(np.radians(lean)))
    mesh = patch(alive, points, k + [0, n, 1, 1, n, n + 1], np.tile(np.float32(normal), (n * n, 1)), finish=finish)
    if color is not None:
        mesh.surface = np.array(mesh.surface)
        mesh.surface[:, :3] = color(points)
    return mesh


def shoot(parts, value, distance=.3, size=320, lighting="reflections"):
    from ashen_core import Renderer
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -.0002, distance), (0, 0, 0), 10)
    stage.light((0, 0, 1), power=1.2, color=(1, 1, 1), ambient=0., fog=0, horizon=[0, 0, 0], zenith=[0, 0, 0])
    for name, mesh in parts.items():
        stage.add(mesh, name=name)
    with asking(value), Renderer(size, size, 1024, 1, lighting=lighting, lifelike=True) as renderer:
        return renderer.render(stage.scene, stage.view).astype(float)


def step(dark_is="one piece"):
    """Skin lit full on the left and at a slant on the right, meeting along a sharp line."""
    if dark_is == "one piece":
        left, right = strip(-.04, 0.), strip(0., .04, 60.)
        points = np.vstack((left.positions, right.positions))
        both = patch(9, points, np.concatenate((left.corners, right.corners + len(left.positions))),
                     np.vstack((left.normals, right.normals)))
        return {"skin": both}
    return {"one": strip(-.04, 0.), "other": strip(0., .04, 60.)}


def spread(value, distance=.3, size=320, dark_is="one piece"):
    """How wide the edge of that step is in each colour, in millimetres on the sheet. The colour of the skin is
    divided out, with a picture of the same skin lit evenly."""
    edge = shoot(step(dark_is), value, distance, size)
    even = shoot({"skin": strip(-.04, .04, n=161)}, value, distance, size)
    rows = slice(size // 4, 3 * size // 4)
    share = (edge[rows] ** 2.2).mean(0) / np.maximum((even[rows] ** 2.2).mean(0), 1.)    # off the sheet both are black
    tall = 2 * distance * np.tan(np.radians(5))                  # metres seen from top to bottom
    out = []
    for c in range(3):
        row = share[size // 10: -size // 10, c]
        high, low = row[:size // 20].mean(), row[-size // 20:].mean()
        at = (row - low) / (high - low)
        out.append(float(((at > .1) & (at < .9)).sum()) * tall / size * 1000)
    return out


def beside(beyond, value=1):
    """Light of slanted skin half a millimetre beyond the line, when what lies more than a millimetre beyond it
    is the same skin or somebody else's. Nothing else differs, and without the setting nor does the picture."""
    def sewn(*pieces):
        start = np.cumsum([0] + [len(p.positions) for p in pieces])
        return patch(9, np.vstack([p.positions for p in pieces]),
                     np.concatenate([p.corners + at for p, at in zip(pieces, start)]),
                     np.vstack([p.normals for p in pieces]))
    lit, near, far = strip(-.04, 0.), strip(0., .001, 60.), strip(.001, .04, 60.)
    parts = {"skin": sewn(lit, near, far)} if beyond == "the same skin" else {"skin": sewn(lit, near), "other": far}
    return shoot(parts, value)[80:240, 161:164].mean((0, 1))


class Asked(unittest.TestCase):
    def test_a_place_at_an_edge_is_not_handed_the_light_of_what_is_missing(self):
        # As in the corner of an eye. What is not found beside it must count as the place itself, not leave all
        # the weight to the lit skin that is found.
        same = beside("the same skin")
        self.assertGreater(same[0] - beside("the same skin", 0)[0], 5.)          # light does arrive from beside
        np.testing.assert_allclose(beside("somebody else"), same, atol=1.)

    def test_the_edge_of_light_spreads_red_the_furthest(self):
        sharp = spread(0)
        self.assertLess(max(sharp), .5)
        red, green, blue = spread(1)
        self.assertGreater(red, 2.)
        self.assertGreater(red, 1.5 * green)
        self.assertGreater(green, 1.2 * blue)

    def test_it_is_as_wide_in_millimetres_from_any_distance_and_at_any_size(self):
        usual = spread(1)[0]
        self.assertAlmostEqual(spread(1, distance=.5)[0] / usual, 1., delta=.2)
        self.assertAlmostEqual(spread(1, size=200)[0] / usual, 1., delta=.2)

    def test_the_number_scales_the_distances(self):
        self.assertAlmostEqual(spread(2)[0] / spread(1)[0], 2., delta=.4)

    def test_light_stays_with_one_person(self):
        self.assertLess(max(spread(1, dark_is="somebody else")), .5)

    def test_freckles_stay_sharp(self):
        def dots(points):
            dark = (np.floor(points[:, 0] / .002) + np.floor(points[:, 1] / .002)) % 2 == 0
            return np.where(dark[:, None], (.2, .1, .08), (.6, .35, .25))
        skin = {"skin": strip(-.02, .02, n=161, color=dots)}
        off, on = shoot(skin, 0, .2), shoot(skin, 1, .2)
        middle = slice(100, 220)
        contrast = lambda picture: picture[middle, middle, 0].std() / picture[middle, middle, 0].mean()
        self.assertGreater(contrast(off), .1)
        self.assertGreater(contrast(on), .9 * contrast(off))     # blurred, squares of 2 mm would all but vanish

    def test_what_is_not_skin_stays_as_it_was(self):
        cloth = {"cloth": strip(-.02, .02, alive=12, finish=(0, 0, -12))}
        np.testing.assert_array_equal(shoot(cloth, 1), shoot(cloth, 0))

    def test_without_the_screen_passes_it_says_so_and_draws_as_before(self):
        from studio import lifelooks
        said = io.StringIO()
        with contextlib.redirect_stderr(said), mock.patch.object(lifelooks, "told", set()):
            off, on = (shoot(step(), value, lighting="raster") for value in (0, 1))
        np.testing.assert_array_equal(on, off)
        self.assertEqual(said.getvalue().count("ASHEN_SKIN_LIGHT"), 1)


if __name__ == "__main__":
    unittest.main()
