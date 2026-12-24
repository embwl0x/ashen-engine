"""Swarm packing shared by Linux OpenGL and Warp."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class SwarmPacking(unittest.TestCase):
    def test_indexed_copies_across_batches(self):
        from studio import flatten
        from studio.swarm import Swarm, turns
        points = np.array([[0,0,0], [1,0,0], [1,0,1], [0,0,1]], "f4")
        order = np.array([0,1,2,0,2,3])
        mesh = SimpleNamespace(positions=points, normals=np.ones_like(points), corners=order,
                               surface=np.arange(24, dtype="f4").reshape(4, 6))
        places = np.arange(15).reshape(5, 3)
        spin = turns([0,1,0], np.arange(5)*.2)
        crowd = Swarm(mesh, places, spin, scale=[1,2,3], emission=np.arange(5))
        scene = SimpleNamespace(objects=[crowd])
        for optics in (False, True):
            expected, shadow = flatten.flatten(scene, local=True, optics=optics)
            np.testing.assert_array_equal(shadow, expected[:, :3])
            self.assertTrue(shadow.flags.c_contiguous)
            for size in (3, 13):
                # One mesh larger than the batch, then two copies and a tail.
                with self.subTest(optics=optics, size=size), patch.object(flatten, "BATCH", size):
                    rows, casters = flatten.flatten(scene, local=True, optics=optics)
                    np.testing.assert_array_equal(rows, expected)
                    np.testing.assert_array_equal(casters, shadow)
                    for copy in rows.reshape(5, 6, -1):
                        np.testing.assert_array_equal(copy[:, -3:], points[order])
                        np.testing.assert_array_equal(copy[:, 6:12], mesh.surface[order])

    def test_shadow_selection_and_empty_swarms(self):
        from studio.flatten import flatten
        from studio.swarm import Swarm
        mesh = SimpleNamespace(positions=np.eye(3), normals=np.eye(3))
        empty = Swarm(mesh, [])
        visible = Swarm(mesh, [[1,2,3], [4,5,6]])
        skipped = Swarm(mesh, [[7,8,9]], shadow=False)
        for parts in ([empty], [skipped], [empty, skipped]):
            self.assertIsNone(flatten(SimpleNamespace(objects=parts))[1])
        scene = SimpleNamespace(objects=[skipped, empty, visible, skipped])
        rows, casters = flatten(scene)
        np.testing.assert_array_equal(casters, rows[3:9, :3])
        self.assertIsNone(flatten(scene, shadows=False)[1])
