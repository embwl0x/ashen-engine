"""The walls of a town up close: their recipe, and the snow on them."""
import unittest

import numpy as np


def drawn(weather, *names):
    """What the surface pass of one look at a town left in each of `names`."""
    from studio.direct import Script
    from studio.quality import resolve
    from studio.render import Drawing
    shot = Script("-", text=f"""
DURATION = 1
def build(s, t):
    {weather}
    s.city(size=76, seed=8, people=0, traffic=0)
    s.camera((14, -26, 7), (0, 0, 3), 50)
""".encode())
    plan, settings = resolve(dict(quality="high", subframes=1), "render", "full", 640, 360, 24, 24)
    with Drawing(shot, plan, settings, (640, 360), "full") as drawing:
        list(drawing.pictures([.5]))
        return [np.frombuffer(getattr(drawing.renderer, name).read(), "<f2").reshape(360, 640, 4) for name in names]


class Walls(unittest.TestCase):
    def test_every_point_of_a_wall_has_a_normal(self):
        # The number comes in between the corners of a face a hair below itself. Cut off, it was the recipe before, which
        # may be none of the shot, and the wall had no slope there.
        names = "normals", "direct"
        for name, values in zip(names, drawn("s.light((1, -.4, .7), 2.5, ambient=.4)", *names)):
            self.assertEqual(int((~np.isfinite(values)).any(2).sum()), 0, name)

    def test_snow_lies_on_the_grain_and_is_not_multiplied_by_it(self):
        # The grain is a share of the paint's own color. On white it made a surface ten times as bright as any can be.
        values, = drawn("s.world(time=13, snow=.9, temperature=-6)", "material")
        self.assertLess(float(np.nanmax(values[..., :3])), 1.1)


if __name__ == "__main__":
    unittest.main()
