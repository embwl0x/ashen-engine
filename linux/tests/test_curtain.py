"""The curtain that carries loose hair, on the processor."""
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


def figure_hair(curtained=True, under=None):
    """A few hairs of eight points round a head, and a curtain that swings them, over `under` if it gives a map of a body."""
    from studio import curtain, hair
    rng = np.random.default_rng(3)
    n, each = 40, 8
    at = np.linspace(0, 2*np.pi, n, endpoint=False)
    roots = np.c_[.09*np.sin(at), .09*np.cos(at), np.full(n, 1.62)]
    p = np.array([r+(0, 0, -.04*k) for r in roots for k in range(each)], "f4")
    ways = rng.normal(size=(len(p), 3)); ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    surface = np.zeros((len(p), 4), "f4"); surface[:, 3] = np.tile(np.linspace(0, 1, each), n)
    hairs = SimpleNamespace(positions=p, surface=surface, corners=np.arange(len(p), dtype="u4"), alive=0, each=each,
                            normals=ways.astype("f4"), out=ways[:, ::-1].astype("f4").copy(), box=np.array([p.min(0), p.max(0)], "f4"))
    cells = rng.normal(0, .02, (2*curtain.WAYS*curtain.DOWN, 12)).astype("f4")
    rows = np.zeros((-(-len(cells)//5)+1, curtain.WIDTH, 4), "f4")
    rows[1:, :15].reshape(-1, 12)[:len(cells)] = cells
    rows[0, 0] = 0, 0, 1.63, 12
    rows[0, 1, 1:3] = curtain.WAYS, curtain.DOWN
    pose = np.zeros((6, 4), "f4")
    pose[:3, :3] = .05*rng.normal(size=(3, 3))
    pose[3, 3] = hair.EAR
    pose[4, 3] = each
    return hair.Worn(hairs, pose, under, rows if curtained else None)


class Curtain(unittest.TestCase):
    def test_what_it_does_to_a_point_is_worked_out_once_for_a_pose(self):
        from studio import curtain, hair
        worn = figure_hair()
        with mock.patch.object(hair, "gripped", wraps=curtain.gripped) as once:
            got = worn.positions, worn.normals, worn.out
        self.assertEqual(once.call_count, 1)
        h, rows = worn.hair_rest, worn.flow
        own, much = hair.lock(h.positions, h.each), hair.free(h.surface[:, 3])
        swung = curtain.moved(rows, h.positions, own, much, (h.positions+(h.positions @ worn.pose[:3, :3].T)*worn.weight).astype("f4"))
        np.testing.assert_array_equal(got[0], swung)
        for turned, way in ((got[1], h.normals), (got[2], h.out)):
            d = way+(way @ worn.pose[:3, :3].T)*worn.weight
            d = curtain.moved(rows, h.positions, own, much, h.positions, d)[1]
            np.testing.assert_allclose(turned, d/np.linalg.norm(d, axis=1, keepdims=True), atol=1e-6)

    def test_hair_rises_on_a_body_the_same_in_blocks_of_any_size(self):
        from studio import hair
        cells = np.random.default_rng(4).normal(0, 9, 2*2*64*64)
        body = np.concatenate(([-30, -30, 1, 0, 64, 64, 0, 0], cells)).astype("f4")
        for curtained in (False, True):
            got = []
            for many in (1 << 30, 7):
                with mock.patch.object(hair, "MANY", many):
                    worn = figure_hair(curtained, lambda: body)
                    got.append((worn.positions, worn.normals))
            self.assertTrue((got[0][0] != figure_hair(curtained).positions).any())
            for whole, parts in zip(*got):
                np.testing.assert_array_equal(whole, parts)


if __name__ == "__main__":
    unittest.main()
