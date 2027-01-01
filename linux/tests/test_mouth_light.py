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


class MouthLight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build(DOC)
        cls.posed = cls.model.at(0., face={'smile': 1., 'mouth': [.30, 0., 1., 0.]}, life=0.)[0]
        mouth = cls.posed['mouth']
        cls.centre = bent(mouth.rest.positions, mouth.bind, mouth.bones)[-2:].mean(0)

    def render(self, setting, board=False):
        from studio.direct import Stage
        from ashen_core import Renderer
        stage = Stage(0., 1.)
        stage.camera(tuple(self.centre+[0., -.3, 0.]), tuple(self.centre), 14.)
        stage.light(SUN, power=2.2, ambient=.35, fog=0.)
        for name, mesh in self.posed.items():
            stage.add(mesh, name=name)
        if board:       # between the sun and the head, behind the camera
            toward = np.array(SUN)/np.linalg.norm(SUN)
            across = np.cross(toward, (0, 0, 1))
            across /= np.linalg.norm(across)
            up = np.cross(toward, across)
            points = np.array([self.centre+.9*toward+.45*(i*across+j*up)
                               for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 'f4')
            surface = np.tile(np.array([.05, .05, .05, .8, 0, 0], 'f4'), (4, 1))
            stage.add(Figure(points, np.tile(-toward.astype('f4'), (4, 1)), surface,
                             np.array([0, 1, 2, 0, 2, 3], 'u4')), name='board')
        with patch.dict(os.environ, {'ASHEN_MOUTH_LIGHT': setting}):
            with Renderer(192, 192, 512, 1, lifelike=True, lighting='gi') as renderer:
                return renderer.render(stage.scene, stage.view)[..., :3].astype(int)

    def test_guides_and_rows(self):
        for teeth in (0, 1):
            mouth = Mouth({'mouth': [0., 0., 0.], 'teeth': teeth}, {})
            inside, labels = mouth.inside()
            self.assertEqual(len(inside), 4)
            points = inside[0].copy()*.01
            points[-1] = points[-2]
            direct, diffuse, tooth = Mouth.light_access(points)
            self.assertFalse(direct.any() or diffuse.any())
            points[-1, 2] -= .012
            direct, diffuse, tooth = Mouth.light_access(points)
            self.assertTrue(np.all((direct >= 0) & (direct <= 1)))
            self.assertGreater(diffuse[:100].mean(), .01)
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
        off, on = self.render('', True), self.render('1', True)
        changed = (np.abs(off-on) > 3).any(2)
        if changed.any():
            self.assertLess(on[changed].mean(), 1.1*off[changed].mean())

    def test_openness_is_counted_once(self):
        from ashen_core import openness
        self.render('1')
        with patch.object(openness, 'openness', wraps=openness.openness) as count:
            self.render('1')
        count.assert_not_called()


if __name__ == '__main__':
    unittest.main()
