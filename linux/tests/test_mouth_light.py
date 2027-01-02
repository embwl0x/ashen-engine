"""Light inside a mouth follows the posed lips, without changing a sculpture or brightening a shaded one."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from test_wrinkles import DOC
from studio.bones import bent
from studio.sculpt import Figure
from studio.sculpture import build, pictured
from studio.shared import put
from studio.faces import Mouth

SUN = (-.35, -1., .35)


def unit(v):
    return np.asarray(v, float)/np.linalg.norm(v)


def high(degrees):
    """A sun in front of the face, that high over the horizon."""
    a = np.radians(degrees)
    return (-.34*np.cos(a), -.94*np.cos(a), np.sin(a))


def staged(posed, direction):
    """A scene with these parts under a sun from that way, and which of its objects is the mouth."""
    from studio.direct import Stage
    stage = Stage(0., 1.)
    stage.light(direction, power=2.2, ambient=.35, fog=0.)
    for name, mesh in posed.items():
        stage.add(mesh, name=name)
    return stage.scene, next(i for i, item in enumerate(stage.scene.objects)
                             if len(getattr(getattr(item.mesh, 'rest', None), 'raw', ())) == 9052)


def told(mesh):
    """The direct share of every point of a mouth that was told its light, and the sunlight inside it on average."""
    code = -4.-mesh.rest.surface[:, 3].astype(float)
    steps = np.floor((code+.25)/2)
    code -= 2*steps
    return (code-(code > .99))/.8, steps/255


class MouthLight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build(DOC)
        cls.posed = cls.model.at(0., face={'smile': 1., 'mouth': [.30, 0., 1., 0.]}, life=0.)[0]
        mouth = cls.posed['mouth']
        cls.points = bent(mouth.rest.positions, mouth.bind, mouth.bones)
        cls.centre = cls.points[-2:].mean(0)
        from ashen_core.renderer import _lips
        cls.lips = _lips(*staged(cls.posed, SUN))    # the edges of the lips, as the skin holds them in this pose
        cls.mouth = cls.render(cls, ''), cls.render(cls, '1')

    def render(self, setting, board=None, lamp=False, lighting='gi', **light):
        """The mouth seen from the front. `board` is the direction of a wall and how far from the mouth it stands."""
        from studio.direct import Stage
        from ashen_core import Renderer
        stage = Stage(0., 1.)
        stage.camera(tuple(self.centre+[0., -.3, 0.]), tuple(self.centre), 14.)
        stage.light(**{'direction': SUN, 'power': 2.2, 'ambient': .35, 'fog': 0., **light})
        if lamp:
            stage.lamp(tuple(self.centre+.5*unit((-.2, -1., .5))), '#fff0dd', power=.6, radius=.02)
        for name, mesh in self.posed.items():
            stage.add(mesh, name=name)
        if board:
            toward, far = unit(board[0]), board[1]
            across = unit(np.cross(toward, (0, 0, 1)))
            up = np.cross(toward, across)
            points = np.array([self.centre+far*toward+.5*far*(i*across+j*up)
                               for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 'f4')
            surface = np.tile(np.array([.05, .05, .05, .8, 0, 0], 'f4'), (4, 1))
            stage.add(Figure(points, np.tile(-toward.astype('f4'), (4, 1)), surface,
                             np.array([0, 1, 2, 0, 2, 3], 'u4')), name='board')
        with patch.dict(os.environ, {'ASHEN_MOUTH_LIGHT': setting}):
            with Renderer(192, 192, 512, 1, lifelike=True, lighting=lighting) as renderer:
                return renderer.render(stage.scene, stage.view)[..., :3].astype(int)

    def both(self, **scene):
        """The pixels of the mouth without and with the setting."""
        off, on = self.render('', **scene), self.render('1', **scene)
        changed = (np.abs(self.mouth[0]-self.mouth[1]) > 3).any(2)       # where the setting shows at all
        return off[changed].astype(float), on[changed].astype(float)

    def front_share(self, jaw, degrees):
        """How much of a sun ahead of the face gets onto the two upper middle teeth, all round them."""
        from ashen_core.renderer import _mouth_lighting
        posed = self.model.at(0., face={'mouth': [jaw, 0., 1., 0.]}, life=0.)[0]
        scene, i = staged(posed, high(degrees))
        direct = Mouth.light_access(bent(posed['mouth'].rest.positions, posed['mouth'].bind, posed['mouth'].bones))[0]
        got = told(_mouth_lighting(scene).objects[i].mesh)[0]
        front = slice(76*25, 85*25)
        return got[front].sum()/direct[front].sum()

    def test_an_open_jaw_keeps_a_sun_ahead_on_the_front_teeth(self):
        jaws = (.3, .4, .5, .6, .7, .8, .9, 1.)
        shares = np.array([[self.front_share(jaw, degrees) for jaw in jaws] for degrees in (0, 10, 20, 30)])
        self.assertGreater(shares.min(), .4)                    # the part under the lip, at every opening
        self.assertLess(np.abs(np.diff(shares)).max(), .12)     # and no fall or jump on the way there

    def test_a_mouth_with_no_lips_around_it_is_lit_as_without_the_setting(self):
        from ashen_core.renderer import _mouth_lighting
        scene, i = staged({'mouth': self.posed['mouth']}, SUN)
        self.assertIs(_mouth_lighting(scene).objects[i], scene.objects[i])

    def test_guides_and_rows(self):
        for teeth in (0, 1):
            mouth = Mouth({'mouth': [0., 0., 0.], 'teeth': teeth}, {})
            inside, labels = mouth.inside()
            self.assertEqual(len(inside), 4)
            points = inside[0].copy()*.01
            points[-1] = points[-2]
            direct, tooth = Mouth.light_access(points)
            self.assertFalse(direct.any())
            points[-1, 2] -= .012
            direct, tooth = Mouth.light_access(points)
            self.assertTrue(np.all((direct >= 0) & (direct <= 1)))
            self.assertGreater(direct[:100].mean(), .01)
            self.assertEqual(len(np.unique(tooth[tooth >= 0])), 22 if teeth else 0)
            self.assertTrue(np.all(tooth[-1002:] == -1))

    def test_off_and_what_is_saved_stay(self):
        source = self.posed['mouth'].rest.surface
        original = source.tobytes()
        with tempfile.TemporaryDirectory() as folder:
            def save(name):
                path = Path(folder)/name
                put(path, json.dumps(pictured(self.model.doc, lambda q: q), indent=1))
                return path.read_bytes()
            before = save('before.json')
            with patch.object(Mouth, 'light_access', wraps=Mouth.light_access) as measure:
                off = self.render('')
                np.testing.assert_array_equal(off, self.render('0'))
                measure.assert_not_called()
                on = self.render('1')
                self.assertTrue(measure.called)
            self.assertEqual(before, save('after.json'))
        self.assertEqual(original, self.posed['mouth'].rest.surface.tobytes())
        self.assertGreater(np.count_nonzero(np.abs(off-on) > 3), 10)
        np.testing.assert_array_equal(off, self.render(''))

    def test_a_shaded_mouth_stays_dark(self):
        off, on = self.both(board=(SUN, .9))         # between the sun and the head, behind the camera
        self.assertLess(on.mean(), 1.15*off.mean())

    def test_a_shaded_area_light_leaves_the_mouth_dark(self):
        # The sun of the shadow maps is clear, the area light that shines stands to the side behind a wall.
        side = (-1., -.45, .4)
        area = tuple(self.centre+.6*unit(side))
        off, on = self.both(board=(side, .3), direction=(.4, -.6, .7), area_position=area, area_radius=.05)
        self.assertLess(on.mean(), 1.1*off.mean())

    def test_a_high_sun_does_not_reach_past_the_lips(self):
        from ashen_core.renderer import _over_lips
        points = self.points.astype(float)
        shares = {}
        for degrees in (10, 45, 60, 75):
            shares[degrees] = _over_lips(points, np.tile(high(degrees), (len(points), 1)), self.lips)
        front = slice(76*25, 85*25)                     # the two upper middle teeth
        self.assertGreater(shares[10][front].mean(), .5)            # what is not behind the upper lip is lit
        self.assertTrue(.1 < shares[45][front].mean() < .7)      # the lower part of the teeth only
        self.assertLess(shares[60][front].mean(), .25)
        self.assertLess(shares[75][front].mean(), .05)
        # Measured from the head, not from the world: nodding and tilting it takes the light along.
        for axis, angle in ((0, .6), (0, -.6), (1, .5)):
            i, j = [k for k in range(3) if k != axis]
            turn = np.eye(3)
            turn[i, i] = turn[j, j] = np.cos(angle)
            turn[i, j], turn[j, i] = -np.sin(angle), np.sin(angle)
            turned = _over_lips(points @ turn.T, np.tile(turn @ high(45), (len(points), 1)), self.lips @ turn.T)
            np.testing.assert_allclose(turned, shares[45], atol=.01)
        off, on = self.both(direction=high(75))
        self.assertLess(on.mean(), 1.15*off.mean())

    def test_a_sun_from_behind_does_not_reach_in_through_the_cheek(self):
        from ashen_core.renderer import _over_lips
        points = self.points.astype(float)

        def share(round_, degrees=20):
            a, e = np.radians(round_), np.radians(degrees)
            toward = (np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e))
            return _over_lips(points, np.tile(toward, (len(points), 1)), self.lips)

        teeth, side = slice(0, 8050), points[:8050, 0]-points[-2, 0]
        for turn in (1, -1):
            for round_ in (110, 120, 135, 150, 180):
                for degrees in (-30, 0, 20, 45):
                    self.assertLess(share(turn*round_, degrees)[teeth].max(), .05)
            # An area light back there neither: every point has its own way to it.
            a = np.radians(turn*120)
            lamp = points[-2:].mean(0)+.6*np.array([.94*np.sin(a), -.94*np.cos(a), .34])
            self.assertLess(_over_lips(points, lamp-points, self.lips)[teeth].max(), .05)
            # A sun well to the side, but still in front, keeps lighting the middle teeth.
            self.assertGreater(share(turn*60, 10)[teeth][np.abs(side) < .004].mean(), .3)
        for round_ in (120, 135, -120, -135):
            a = np.radians(round_)
            off, on = self.both(direction=(.94*np.sin(a), -.94*np.cos(a), .34))
            self.assertLess(on.mean(), 1.15*off.mean())

    def test_sun_that_gets_in_comes_back_into_the_shadow_under_the_lip(self):
        from ashen_core.renderer import _mouth_lighting
        # Talking, with the sun 40 degrees up: the upper lip keeps it off nearly all of the upper front teeth.
        self.posed = self.model.at(0., face={'mouth': [.38, .15, .6, .2]}, life=0.)[0]
        mouth = self.posed['mouth']
        self.centre = bent(mouth.rest.positions, mouth.bind, mouth.bones)[-2:].mean(0)
        behind = (0., 1., 1.)
        front, back = self.render('1', direction=high(40)), self.render('1', direction=behind)
        changed = (np.abs(self.render('')-self.render('1')) > 3).any(2)
        teeth = changed & (back.sum(2) > 60) & (back[..., 2] > .7*back[..., 0])   # pale under the sky, not lip or gum
        self.assertGreater(teeth.sum(), 200)
        self.assertGreater(np.percentile((front-back)[teeth].mean(1), 10), 8)     # no tooth there is left without it
        for direction, gets in ((high(30), True), (behind, False)):
            scene, i = staged(self.posed, direction)
            inside = told(_mouth_lighting(scene).objects[i].mesh)[1]
            self.assertEqual(len(np.unique(inside)), 1)                           # one number for the whole mouth
            self.assertEqual(inside[0] > 0, gets)

    def test_nothing_glows_at_night(self):
        off, on = self.both(direction=None, power=None, ambient=None, time=23.5)
        red = (on-off)[:, 0]-(on-off)[:, 2]          # gums and tongue must not light up on their own
        self.assertLessEqual(np.percentile(red, 99), 2)
        self.assertLessEqual(np.percentile(on-off, 99), 6)

    def test_lamps_light_a_mouth_as_before(self):
        only = dict(lamp=True, power=0., ambient=0.)
        off = self.render('', lighting='raster', **only)
        self.assertGreater(off.max(), 60)
        np.testing.assert_array_equal(off, self.render('1', lighting='raster', **only))
        # With bounced light too; the bounce itself goes by how much of the sky the mouth sees.
        self.assertLessEqual(np.abs(self.render('', **only)-self.render('1', **only)).max(), 3)

    def test_openness_is_counted_once(self):
        from ashen_core import openness
        self.render('1')
        with patch.object(openness, 'openness', wraps=openness.openness) as count:
            self.render('1')
        count.assert_not_called()


if __name__ == '__main__':
    unittest.main()
