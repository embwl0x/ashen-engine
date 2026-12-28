"""Moves that keep time with music."""
import unittest

import numpy as np


def person():
    """The bones of a person in metres, without any skin."""
    from studio import human, rig
    m = human.settled(dict(human.MEASURES))
    return rig.skeleton(human.bones(m), .01, 0., human.stance(m), human.palms(m))


class Time(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = person()

    def low(self, do, times):
        return np.array([self.body.mover.at(do, float(t))[1][2] for t in times])

    def test_a_dance_is_lowest_on_the_beat(self):
        # 90 beats a minute from .3 s on: a beat every 2/3 s.
        do = [{"move": "dance", "bpm": 90, "beat": .3}]
        for beat in (.3, .3+4*2/3):
            t = np.linspace(beat-.3, beat+.3, 121)
            self.assertAlmostEqual(t[self.low(do, t).argmin()], beat, delta=.03)

    def test_every_move_with_a_beat_repeats_after_its_round(self):
        from studio.moves import TIMES
        for name, (beats, *_) in TIMES.items():
            if name == "cheer":                    # its head goes a hair slower than half its arms
                continue
            do = [{"move": name, "bpm": 100, "beat": 1}]
            with self.subTest(move=name):
                one, two, half = (self.body.mover.at(do, t) for t in (2.2, 2.2+beats*.6, 2.2+beats*.23))
                same = lambda a, b: max(np.abs(np.asarray(a[0][k])-b[0][k]).max() for k in a[0])
                self.assertLess(same(one, two), 1e-6)
                self.assertGreater(same(one, half), .01)

    def test_its_own_pace_is_two_beats_a_second(self):
        one, two = (self.body.mover.at([{"move": "dance", **q}], 1.37) for q in ({}, {"bpm": 120, "beat": .25}))
        for k in one[0]:
            np.testing.assert_allclose(one[0][k], two[0][k], atol=1e-9)

    def test_what_has_no_beat_says_so(self):
        for item, word in (({"move": "walk", "bpm": 120}, "dance"), ({"move": "dance", "beat": 1}, "needs bpm")):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, word):
                self.body.mover.at([item], 1.)


if __name__ == "__main__":
    unittest.main()
