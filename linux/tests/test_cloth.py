"""Exercise the shared native solver through Studio's Linux entry point."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from studio import cloth


class LinuxCloth(unittest.TestCase):
    def test_compiler_only_needed_on_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = cloth.LIBRARY.parents[1]
            (root / "linux").symlink_to(source / "linux")
            (root / "mac").symlink_to(source / "mac")
            with mock.patch.object(cloth, "LIBRARY", root / ".build/ashen.dylib"):
                with mock.patch("shutil.which", return_value=None):
                    with self.assertRaisesRegex(RuntimeError, "C[+][+]17"):
                        cloth._linux_library()
                library = cloth._linux_library()
                self.assertTrue(library.is_file())
                with mock.patch("shutil.which", return_value=None):
                    self.assertEqual(cloth._linux_library(), library)

    def test_pins_wind_and_fabric(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        points, quads = cloth.sheet(1, 1, 7, 7)
        links, give = cloth.weave(points, quads)
        free = np.ones(len(points))
        free[:7] = 0
        fabric = cloth.Fabric(quads, len(points), rounds=1)
        panel = cloth.Cloth(points, links, faces=cloth.triangles(quads), freedom=free,
                            give=give, gust=0, weight=.005)
        pins = points + [.1, 0, 0]
        for i in range(24):
            pose = panel.step(i/60, 1/60, wind=(0, 4, 0), pins=pins)
        np.testing.assert_allclose(pose[:7], pins[:7], atol=1e-6)
        self.assertGreater(pose[-7:, 1].mean(), .1)
        lengths = np.linalg.norm(pose[links[:, 0]]-pose[links[:, 1]], axis=1)
        self.assertLess(np.max(abs(lengths - panel.rest)), .01)

        stage = Stage(0, 1)
        stage.camera((0,-2,-.5), (0,0,-.5), 45)
        stage.light((0,-1,1), ambient=.5, fog=0)
        stage.add(fabric.mesh(pose, (.9,.02,.01)))
        with Renderer(128, 96, 128, 1) as renderer:
            rgb = renderer.render(stage.scene, stage.view).astype(int)
        self.assertGreater(np.count_nonzero(rgb[:, :, 0] - rgb[:, :, 1] > 50), 300)

    def test_capsule_and_floor(self):
        strand = cloth.Cloth([[.1,0,0], [2,0,.01]], [[0,1]], give=1, floor=0)
        pose = strand.step(0, .1, bodies=[[0,0,-1,.5, 0,0,1,.5]])
        self.assertAlmostEqual(pose[0, 0], .5, places=4)
        self.assertEqual(pose[1, 2], 0)
