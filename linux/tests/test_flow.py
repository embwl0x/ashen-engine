"""Where everything in one picture went in another, on Linux: the optical flow that Vision gives on a Mac.

Written 2026-12-29 by qxp1X, unofficial Linux work.
"""
import ctypes as ct
import sys
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def grain(n, seed=1, widths=(2, 6, 20)):
    """Spots of several sizes, which look like nothing else in the picture."""
    rng = np.random.default_rng(seed)
    spots = [gaussian_filter(rng.normal(size=(n, n)), s*n/480) for s in widths]
    return np.clip(.5+.13*sum(q/q.std() for q in spots), 0, 1)


def drawing(n, seed=2):
    """Patches of one colour with dark lines round them."""
    q = gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), n/40)
    q = np.digitize(q, np.quantile(q, [.2, .4, .6, .8]))
    lines = np.hypot(*np.gradient(gaussian_filter(q.astype(float), n/480)))
    return np.clip(np.array([.3, .8, .5, .9, .65])[q]-1.2*lines, 0, 1)


def figure(n):
    """An upright oval, the way a figure stands in an empty picture."""
    y, x = np.mgrid[:n, :n]/n
    return ((x-.5)/.16)**2+((y-.5)/.42)**2 < 1


def path(n, across=0., down=0., turn=0., size=1., bend=0.):
    """Where every dot goes, across and down, in shares of the side: a turn in degrees, a size and a gentle bend about the middle, then a shift."""
    y, x = np.mgrid[:n, :n].astype(float); c = n/2; t = np.radians(turn); X, Y = (x-c)*size, (y-c)*size
    return np.stack((c+np.cos(t)*X-np.sin(t)*Y+across*n+bend*n*np.sin(3*np.pi*y/n+.6)-x,
                     c+np.sin(t)*X+np.cos(t)*Y+down*n+bend*n*np.cos(2.4*np.pi*x/n+1.9)-y), 2)


def before(after, way):
    """The picture in which every dot still has `way` to go until it is where `after` shows it."""
    y, x = np.mgrid[:len(after), :after.shape[1]].astype(float)
    return map_coordinates(after, [y+way[..., 1], x+way[..., 0]], order=3, mode="nearest").clip(0, 1)


def seen(way, mask=None):
    """The dots whose goal lies in the picture, and on the figure if there is one."""
    n = len(way); y, x = np.mgrid[:n, :n].astype(float); X, Y = x+way[..., 0], y+way[..., 1]
    inside = (X > 0) & (Y > 0) & (X < n-1) & (Y < n-1)
    return inside if mask is None else inside & (map_coordinates(mask.astype(float), [Y, X], order=1) > .99)


rgb = lambda a: np.repeat(a[..., None], 3, 2)
off = lambda found, way, where: np.hypot(*(found-way)[where].T)


@unittest.skipUnless(sys.platform == "linux", "a Mac takes the optical flow from Vision")
class Flow(unittest.TestCase):
    def test_a_shift_is_found_with_its_direction_and_order(self):
        from studio.around import flown
        n = 240; picture = grain(n)
        for across, down in ((.05, 0), (0, .05), (-.06, .02), (.03, -.06)):
            with self.subTest(across=across, down=down):
                way = path(n, across, down); found = flown(rgb(before(picture, way)), rgb(picture))
                self.assertEqual(found.shape, (n, n, 2))
                np.testing.assert_allclose(np.median(found, (0, 1)), [across*n, down*n], atol=.1)
                self.assertLess(np.median(off(found, way, seen(way))), .2)

    def test_whole_dots_moved_by_hand(self):
        """No interpolation in between: a spot at column 60 of the first picture is at column 67 of the second, and 4 rows higher."""
        from studio.around import flown
        big = grain(200); a, b = big[20:180, 20:180], big[24:184, 13:173]
        self.assertEqual(a[80, 60], b[76, 67])
        np.testing.assert_allclose(flown(rgb(a), rgb(b))[80, 60], [7, -4], atol=.15)

    def test_a_picture_wider_than_high(self):
        from studio.around import flown
        big = grain(260); a, b = big[20:120, 20:240], big[17:117, 14:234]
        np.testing.assert_allclose(np.median(flown(rgb(a), rgb(b)), (0, 1)), [6, 3], atol=.1)

    def test_a_turn_a_size_and_a_bend_together(self):
        from studio.around import flown
        n = 480
        for name, picture in (("grain", grain(n)), ("drawing", drawing(n))):
            for move in (dict(across=.048, down=-.036, turn=6, size=1.05, bend=.012), dict(across=-.048, down=.036, turn=-9, size=.94, bend=.012)):
                with self.subTest(picture=name, **move):
                    way = path(n, **move); wrong = off(flown(rgb(before(picture, way)), rgb(picture)), way, seen(way))
                    self.assertLess(np.median(wrong), .5)
                    self.assertLess(np.percentile(wrong, 90), 2)

    def test_a_figure_on_nothing(self):
        from studio.around import pulled
        n = 480; mask = figure(n); picture = drawing(n)*gaussian_filter(mask.astype(float), .7)
        way = path(n, .048, -.036, 6, 1.05, .012); on = seen(way, mask)
        found, sure = pulled(rgb(before(picture, way)), rgb(picture)); wrong = off(found, way, on)
        self.assertLess(np.median(wrong), .5)
        self.assertGreater(sure[on].mean(), .85)
        self.assertLess(((wrong > .006*n) & (sure[on] > .5)).mean(), .03, "wrong and yet sure")
        self.assertLess(np.abs(found).max(), .2*n, "the empty part runs wild")

    def test_what_has_no_drawing_stays_calm(self):
        from studio.around import flown
        n = 200
        for a, b in ((0, 0), (.5, .5), (0, 1), (.4, .6)):
            with self.subTest(first=a, second=b): self.assertFalse(flown(np.full((n, n, 3), a), np.full((n, n, 3), b)).any())
        rng = np.random.default_rng(5); found = flown(np.zeros((n, n, 3)), rgb(rng.random((n, n))))
        self.assertTrue(np.isfinite(found).all())
        # A drawing in the middle of nothing: round it the field goes along with it and has no jumps.
        mask = figure(n); picture = np.where(mask, grain(n), .5); way = path(n, .04, .02)
        found = flown(rgb(before(picture, way)), rgb(picture)); empty = gaussian_filter(before(mask.astype(float), way), 3) < .01
        self.assertGreater(empty.mean(), .3)
        self.assertLess(np.abs(found[empty]).max(), 3*.04*n)
        steps = np.abs(np.diff(found, axis=1)).max(2)[empty[:, 1:] & empty[:, :-1]]
        self.assertLess(steps.max(), 1)

    def test_what_is_hidden_is_not_sure(self):
        """A disc moves one way in front of a ground that moves the other. The ground it comes to hide is nowhere in the second picture."""
        from studio.around import pulled
        n = 320; k = 10; ground, disc = grain(n+2*k), drawing(n, 5); y, x = np.mgrid[:n, :n]; on = lambda q: np.hypot(q-n/2, y-n/2) < n/6
        a = np.where(on(x), disc, ground[:n, k:n+k]); b = np.where(on(x-k), np.roll(disc, k, 1), ground[:n, 2*k:n+2*k])
        hidden = ~on(x) & on(x-2*k); way = np.stack((np.where(on(x), k, -k), 0*x), 2); found, sure = pulled(rgb(a), rgb(b)); plain = ~hidden & (x > 2*k)
        self.assertLess(np.median(off(found, way, plain)), .3)
        self.assertGreater(sure[plain].mean(), .9)
        self.assertLess(sure[hidden].mean(), .2)

    def test_pictures_that_have_nothing_in_common_are_not_sure(self):
        from studio.around import pulled
        n = 320; mask = figure(n); a, b = grain(n), drawing(n)
        for name, q in (("whole", np.ones_like(mask)), ("figure", mask)):
            with self.subTest(name):
                self.assertLess(pulled(rgb(a*q), rgb(b*q))[1][mask].mean(), .2)
                self.assertGreater(pulled(rgb(a*q), rgb(a*q))[1][mask].mean(), .99)

    def test_any_number_of_threads_gives_the_same(self):
        from studio.place import _linux_library, native
        native(); lib = ct.CDLL(str(_linux_library()))                   # the same library, without the core that lends it threads
        h, w = 230, 310; rng = np.random.default_rng(3)
        a, b = (np.ascontiguousarray(np.uint8(255*np.dstack((gaussian_filter(rng.random((h, w, 3)), (1, 1, 0)), np.ones((h, w)))))) for _ in range(2)); b[:, 5:200] = a[:, :195]
        def once(more):
            out = np.full((h, w, 2), np.nan, "f4"); lib.ashen_crew(more)
            try: self.assertEqual(lib.ashen_picture_moved(*[q.ctypes.data_as(ct.c_void_p) for q in (a, b)], w, h, out.ctypes.data_as(ct.c_void_p)), 1)
            finally: lib.ashen_crew(-more)
            return out.tobytes()
        alone = once(0)
        for more in (1, 3, 7): self.assertEqual(once(more), alone, f"{more} more threads changed the field")

    def test_nonsense_is_refused_and_small_pictures_are_not(self):
        from studio.place import native
        lib = native(); at = lambda q: q.ctypes.data_as(ct.c_void_p); a = np.zeros((4, 4, 4), "u1"); out = np.full((4, 4, 2), 7, "f4")
        for w, h in ((0, 4), (4, 0), (-4, 4), (4, -4)): self.assertEqual(lib.ashen_picture_moved(at(a), at(a), w, h, at(out)), 0)
        self.assertEqual(lib.ashen_picture_moved(None, at(a), 4, 4, at(out)), 0); self.assertEqual(lib.ashen_picture_moved(at(a), None, 4, 4, at(out)), 0)
        self.assertTrue((out == 7).all(), "refused, and yet something was written")
        rng = np.random.default_rng(4)
        for h, w in ((1, 1), (1, 9), (9, 1), (2, 2), (4, 3), (17, 33), (16, 90)):
            with self.subTest(high=h, wide=w):
                a, b = (rng.integers(0, 256, (h, w, 4), "u1") for _ in range(2)); out = np.full((h, w, 2), np.nan, "f4")
                self.assertEqual(lib.ashen_picture_moved(at(a), at(b), w, h, at(out)), 1); self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
