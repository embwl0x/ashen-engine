"""Cloth falls the same way, bit for bit, on one core and on several."""
from contextlib import nullcontext
import sys
import unittest
from unittest import mock

import numpy as np


def sheet(side=48):
    """A sheet held by its upper edge, a hand's width from hanging straight, with nothing to touch but itself."""
    from studio.cast.drape import fall
    pitch = .01
    y, x = np.mgrid[:side, :side]*pitch
    panel = (np.stack((x, .2*y, 1.5-y), 2).astype("f4"), np.full((side, side-1), pitch, "f4"),
             np.full((side-1, side), pitch, "f4"), np.zeros((side, side, 2), "f4"))
    n = side*side
    home = np.zeros((2, n, 4), "f4")
    home[:, :, :3] = panel[0].reshape(-1, 3)
    home[:, :side, 3] = 1
    skin = np.zeros((2, 1, 2, 4), "f4"), np.full((1, 8), -1, "i4"), np.full((2, n), -1, "i4")
    film, _ = fall([panel], [], home, {}, skin, 1, [(0, 1, .2, 2, 0)], np.zeros((2, 3)), np.zeros((2, 2)), np.zeros(2), 0)
    return film


@unittest.skipUnless(sys.platform == "linux", "on a Mac the chip does it")
class Falling(unittest.TestCase):
    def test_the_same_on_one_core_and_on_several(self):
        films = []
        for more in (0, 3):
            with mock.patch("studio.threads.held", lambda most: nullcontext(more)):
                films.append(sheet())
        self.assertTrue((films[0][1] != films[0][0]).any())
        self.assertEqual(films[0].tobytes(), films[1].tobytes())


if __name__ == "__main__":
    unittest.main()
