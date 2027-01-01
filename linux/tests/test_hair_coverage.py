"""ASHEN_HAIR_COVERAGE: strands thinner than a dot share each sample with the dots round them. Off unless asked."""
import contextlib
import io
import os
import unittest
from unittest import mock

import numpy as np

from test_lifelike import Pictures, lock, sheet


def asking(value):
    return mock.patch.dict(os.environ, {"ASHEN_HAIR_COVERAGE": str(value)})


def strands(code=-11):
    mesh = lock(count=160, low=.002, high=.008, wide=.00009)
    mesh.surface[:, 5] = code
    return mesh


def grain(picture):
    """How much neighbouring dots differ."""
    return sum(np.mean(np.diff(picture, axis=axis) ** 2) for axis in (0, 1))


HOW = dict(sun=(.12, -.3, 1.), ambient=.08, power=.9, lighting="gi")


class Coverage(Pictures):
    def looked(self, parts, value, lifelike=True, **how):
        with asking(value):
            return self.shoot(parts, lifelike=lifelike, **{**HOW, **how})

    def test_loose_strands_come_out_with_less_grain_and_the_same_light(self):
        parts = {"hair": strands()}
        usual, shared = (self.looked(parts, value) for value in (0, 1))
        self.assertLess(grain(shared), .85 * grain(usual))
        self.assertLess(abs(shared.mean() - usual.mean()), 1.)
        np.testing.assert_array_equal(shared[:20], usual[:20])           # far from any strand nothing changes

    def test_skin_brows_and_lashes_stay_to_the_last_bit(self):
        for parts in ({"skin": sheet(0.)}, {"brows": strands(-11.4)}):
            with self.subTest(parts=list(parts)):
                np.testing.assert_array_equal(self.looked(parts, 1), self.looked(parts, 0))

    def test_pictures_without_screen_lighting_or_lifelike_stay_to_the_last_bit(self):
        parts = {"hair": strands()}
        for lifelike, how in ((True, dict(lighting="raster")), (True, dict(subframes=1)), (False, {})):
            with self.subTest(lifelike=lifelike, **how), contextlib.redirect_stderr(io.StringIO()):
                np.testing.assert_array_equal(self.looked(parts, 1, lifelike, **how), self.looked(parts, 0, lifelike, **how))

    def test_a_film_and_a_receipt_know_of_it(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        from studio.lifelooks import looks
        with asking(.65):
            self.assertEqual(looks().get("ASHEN_HAIR_COVERAGE"), .65)
        for parts, told in (({"hair": strands()}, {"ASHEN_HAIR_COVERAGE": .65}), ({"skin": sheet(0.)}, None)):
            stage = Stage(0, 1)
            stage.camera((0, -.01, .8), (0, 0, 0), 10)
            stage.light((.3, .2, 1), power=2., color=(1, 1, 1), ambient=.5, fog=0)
            for name, mesh in parts.items():
                stage.add(mesh, name=name)
            with asking(.65), Renderer(64, 64, 256, 1, subframes=4, lifelike=True, lighting="gi") as renderer:
                renderer.render(stage.scene, stage.view)
                self.assertEqual(renderer.device.get("looks"), told)


for name in [name for name in vars(Pictures) if name.startswith("test_")]:
    setattr(Coverage, name, None)
del Pictures


if __name__ == "__main__":
    unittest.main()
