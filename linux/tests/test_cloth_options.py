"""Options for cloth: soft holds, shared contacts, sleep."""
import copy
import unittest

import numpy as np

from studio import cloth
from studio.cloth import Cloth


def box(half=(.12, .12, .03)):
    x, y, z = half
    v = np.array([[i*x, j*y, k*z] for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)], "f4")
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return v, f


def sheets(n=20, size=.3, z=(.05, .065)):
    """Two flat sheets, one over the other, as one piece of cloth."""
    points, links, give, faces = [], [], [], []
    for height in z:
        q, quads = cloth.sheet(size, size, n, n)
        q = q[:, [0, 2, 1]]
        q[:, 1] += size/2
        q[:, 2] = height+1e-3*np.sin(40*q[:, 0])
        at = len(points)*n*n
        l, g = cloth.weave(q, quads)
        points.append(q), links.append(l+at), give.append(g), faces.append(cloth.triangles(quads)+at)
    return np.concatenate(points), np.concatenate(links), np.concatenate(give), np.concatenate(faces)


def fall(steps=40, **options):
    """Two sheets falling on a box that rocks beneath them."""
    p, links, give, faces = sheets()
    v, f = box()
    c = Cloth(p, links, faces=faces, give=give, weight=2e-4, apart=.004, away=.004, skin=f, **options)
    out = []
    for i in range(steps):
        a = .15*np.sin(i/9)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], "f4")
        out.append(c.step(i/60, 1/60, skin=v@turn.T, wind=(1, 0, 0), steps=16).copy())
    return c, np.array(out)


class SharedContacts(unittest.TestCase):
    def test_blocks_keep_layers_apart_and_repeat(self):
        c, one = fall(80, blocks=4)
        _, two = fall(80, blocks=4)
        np.testing.assert_array_equal(one, two)
        self.assertEqual(c.left, 0)
        low, high = one[-1][:400], one[-1][400:]
        middle = lambda s: s[(np.abs(s[:, 0]) < .08) & (np.abs(s[:, 1]) < .08), 2]
        self.assertGreater(np.median(middle(high)), np.median(middle(low))+.002)

    def test_blocks_stay_close_to_one_after_another(self):
        _, serial = fall(30)
        _, blocks = fall(30, blocks=4)
        self.assertLess(np.median(np.linalg.norm(serial[-1]-blocks[-1], axis=1)), .004)


class SoftHold(unittest.TestCase):
    def test_sags_like_a_spring_and_free_falls(self):
        c = Cloth([[0, 0, 1], [1, 0, 1]], [], hold=[1000, 0], damping=2)
        for i in range(240):
            c.step(i/60, 1/60)
        self.assertAlmostEqual(float(1-c.p[0, 2]), 9.81/1000, delta=.001)
        self.assertLess(float(c.p[1, 2]), -5)

    def test_follows_its_pin_without_swinging(self):
        c = Cloth([[0, 0, 0]], [], hold=3000, damping=0)
        c.step(0, 1/60)
        far = []
        for i in range(1, 90):
            to = .1*(1-np.cos(np.pi*min(i/30, 1)))/2
            far.append(float(c.step(i/60, 1/60, pins=[[to, 0, 0]])[0, 0]))
        self.assertAlmostEqual(far[-1], .1, delta=.002)
        self.assertLess(max(far), .105)


class Sleep(unittest.TestCase):
    def test_sleeping_stays_beside_where_it_would_have_been(self):
        p, quads = cloth.sheet(.4, .4, 16, 16)
        links, give = cloth.weave(p, quads)
        held = p[:, 2] > -1e-6
        two = [Cloth(p, links, faces=cloth.triangles(quads), give=give, freedom=(~held).astype(float), damping=6) for _ in range(2)]
        slept = 0
        for i in range(480):
            pins = two[0].p.copy()
            pins[held] = p[held]
            pins[held, 1] += .05*(1-np.cos(np.pi*min(max(i/60-3, 0)/.5, 1)))/2      # the held edge goes 5 cm forward at 3 s
            two[0].step(i/60, 1/60, pins=pins)
            two[1].step(i/60, 1/60, pins=pins, sleep=.002)
            slept += two[1].steps == 0
            self.assertLess(float(np.linalg.norm(two[0].p-two[1].p, axis=1).max()), .002, f"frame {i}")
        self.assertGreater(slept, 60)

    def test_wakes_when_anything_it_takes_changes(self):
        p, links, give, faces = sheets(12, z=(.05,))
        v, f = box()
        made = Cloth(p, links, faces=faces, give=give, freedom=(p[:, 1] > 1e-6).astype(float), damping=6,
                     apart=.004, away=.004, skin=f, hinges=[[0, 13, 12, 1]], hinge_give=10)
        for i in range(600):
            made.step(i/60, 1/60, skin=v, sleep=.002)
        self.assertEqual(made.steps, 0)

        def put(name, value):
            return lambda c: setattr(c, name, value(c))

        def within(name, at, value):
            return lambda c: getattr(c, name).__setitem__(at, value(c))

        changes = {"let go": within("freedom", ..., lambda c: 1), "links": within("links", 0, lambda c: c.links[1]),
                   "rest": within("rest", ..., lambda c: c.rest*1.1), "give": within("give", ..., lambda c: c.give+1e-4),
                   "faces": within("faces", 0, lambda c: c.faces[1]), "flat": within("flat", ..., lambda c: c.flat*.5),
                   "skin": put("skin", lambda c: c.skin[::-1].copy()), "hinges": put("hinges", lambda c: c.hinges[:, [1, 0, 2, 3]].copy()),
                   "angle": within("angle", ..., lambda c: .1), "bend": put("bend", lambda c: c.bend*2),
                   "hold": put("hold", lambda c: np.full(len(c.p), 100, "f4")), "moved": within("p", 0, lambda c: c.p[0]+.01),
                   "kicked": within("v", 0, lambda c: 1.),
                   **{name: put(name, lambda c, name=name: getattr(c, name)*1.5+.01)
                      for name in ("weight", "lift", "damping", "grip", "gust", "apart", "away", "slide", "rub")},
                   "floor": put("floor", lambda c: .04), "blocks": put("blocks", lambda c: 4)}
        still = copy.deepcopy(made)
        still.step(10, 1/60, skin=v, sleep=.002)
        self.assertEqual(still.steps, 0)
        for name, change in changes.items():
            with self.subTest(name):
                c = copy.deepcopy(made)
                change(c)
                c.step(10, 1/60, skin=v, sleep=.002)
                self.assertEqual(c.steps, 24)

    def test_slow_motion_is_not_frozen(self):
        p, quads = cloth.sheet(.4, .4, 16, 16)
        links, give = cloth.weave(p, quads)
        held = p[:, 2] > -1e-6
        two = [Cloth(p, links, faces=cloth.triangles(quads), give=give, freedom=(~held).astype(float), damping=6) for _ in range(2)]
        for i in range(1080):
            pins = p.astype("f4")
            pins[held, 1] += .0005*max(i/60-6, 0)                                    # after 6 s the held edge creeps at .5 mm/s
            two[0].step(i/60, 1/60, pins=pins)
            two[1].step(i/60, 1/60, pins=pins, sleep=.002)
            if i == 359:
                self.assertEqual(two[1].steps, 0)
                was = [c.p[-16:, 1].copy() for c in two]
        gone = [float((c.p[-16:, 1]-before).mean()) for c, before in zip(two, was)]
        self.assertGreater(gone[0], .004)
        self.assertAlmostEqual(gone[1], gone[0], delta=.0005)

    def test_the_number_of_strips_can_change(self):
        (c, _), (d, _) = fall(20, blocks=4), fall(20, blocks=4)
        v, _ = box()
        for blocks in (0, 2, 4):
            c.blocks = d.blocks = blocks
            for i in range(10):
                d.forget()
                np.testing.assert_array_equal(c.step(1+i/60, 1/60, skin=v, steps=16), d.step(1+i/60, 1/60, skin=v, steps=16))

    def test_sleeps_at_rest_and_wakes(self):
        p, links, give, faces = sheets(12, z=(.05,))
        c = Cloth(p, links, faces=faces, give=give, freedom=(p[:, 1] > 1e-6).astype(float), damping=6)
        for i in range(600):
            c.step(i/60, 1/60, sleep=.002)
        self.assertEqual(c.steps, 0)
        was = c.p.copy()
        c.step(10, 1/60, sleep=.002)
        np.testing.assert_array_equal(c.p, was)
        c.step(10+1/60, 1/60, pins=c.pins+[0, 0, .02], sleep=.002)
        self.assertEqual(c.steps, 24)
        self.assertGreater(float(np.abs(c.p-was).max()), .015)


if __name__ == "__main__":
    unittest.main()
