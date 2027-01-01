"""A painted wall of a town looks its recipe up by a whole number."""
import unittest

import numpy as np


class Walls(unittest.TestCase):
    def test_every_point_of_a_wall_has_a_normal(self):
        # The number comes in between the corners of a face a hair below itself. Cut off, it was the recipe before, which
        # may be none of the shot, and the wall had no slope there.
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        shot = Script("-", text=b"""
DURATION = 1
def build(s, t):
    s.light((1, -.4, .7), 2.5, ambient=.4)
    s.city(size=76, seed=8, people=0, traffic=0)
    s.camera((14, -26, 7), (0, 0, 3), 50)
""")
        plan, settings = resolve(dict(quality="high", subframes=1), "render", "full", 640, 360, 24, 24)
        with Drawing(shot, plan, settings, (640, 360), "full") as drawing:
            list(drawing.pictures([.5]))
            for name in ("normals", "direct"):
                values = np.frombuffer(getattr(drawing.renderer, name).read(), "<f2").reshape(360, 640, 4)
                self.assertEqual(int((~np.isfinite(values)).any(2).sum()), 0, name)


if __name__ == "__main__":
    unittest.main()
