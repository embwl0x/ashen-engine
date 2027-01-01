"""No support from the far leg on the inner thigh, with a shared fork."""
import hashlib
import unittest
from unittest import mock
import numpy as np
from studio.sculpture import build,held,keep,merge
from studio.bones import Binding
from studio.schema import Problem
from ashen_core.deform import bent
from test_wrinkles import DOC


def weights(m):
    return m.bonded(m.key, m.bones.start[-1])


def shared_by_both(doc):
    """The weights as they come with nothing kept from the far leg, never read from or left in what is kept."""
    with mock.patch.object(Binding, "separate", lambda self, p, w: w), mock.patch("studio.sculpture.keep"), \
            mock.patch("studio.sculpture.fetch", side_effect=OSError):
        m = build(doc)
        return m, weights(m)


def leak(m, b):
    """How much of the far leg holds the inner side of each thigh."""
    s = m.bones
    l,r = (s.named[k+"_leg"] for k in ("left","right"))
    p = m.meshes["skin"].positions
    below = s.limbs[l].joints[0][2]-p[:,2]
    band = (abs(p[:,0])<.040)&(below>.15)&(below<.255)
    far = np.where(p[band,0]>0,s.start[r],s.start[l])
    return ((b["bone"][band]==far[:,None])*b["weight"][band]).sum(1), below


class Thighs(unittest.TestCase):
    def test_inner_thigh(self):
        m, before = shared_by_both(DOC)
        shared, below = leak(m, before["skin"])
        self.assertGreater(shared.max(), .05*65535)
        after = weights(build(DOC))
        self.assertFalse(leak(m, after["skin"])[0].any())
        np.testing.assert_array_equal(before["skin"][below<.05], after["skin"][below<.05])

    def test_weights_kept_from_before_are_made_again(self):
        """A cache written when both legs held the inner thigh lies under the old name: it must not be read."""
        _, before = shared_by_both(DOC)
        m = build(DOC)
        old = held(hashlib.sha1((m.key+"bones").encode()).hexdigest()[:20])
        keep(old, before)
        self.assertFalse(leak(m, weights(m)["skin"])[0].any())

    def test_no_setting(self):
        """There is nothing to set: a file that still names it builds as any other, and `set` refuses it."""
        for value in (False, True):
            np.testing.assert_array_equal(weights(build({**DOC, "separate_thighs":value}))["skin"], weights(build(DOC))["skin"])
        with self.assertRaises(Problem):
            merge(DOC, {"separate_thighs":True})

    def test_skirt(self):
        """One piece of cloth over both legs is not cut in two down the middle."""
        skirt = {"look":"cloth", "color":"#803040", "worn":["skin"], "gap":.4,
                 "bell":{"add":"limb", "path":[[0,.3,100,12],[0,.3,85,13],[0,.3,66,11]]}}
        doc = {**DOC, "parts":{**DOC["parts"], "skirt":skirt}}
        def stretch(m):
            m.at(0., life=0.)
            part = m.meshes["skirt"]
            p = part.positions
            tri = part.corners.reshape(-1,3)
            e = tri[:,[0,1,1,2,2,0]].reshape(-1,2)
            rest = np.linalg.norm(p[e[:,0]]-p[e[:,1]], axis=1)
            turn = m.bones.turned(0.,(),None,0.,None)[0]["right_leg"]
            c,s_ = np.cos(np.pi/4), np.sin(np.pi/4)
            side = np.array([[c,0,s_],[0,1,0],[-s_,0,c]])
            q = bent(m.at(0., pose={"right_leg":(turn.T @ side).tolist()}, life=0.)[0]["skirt"]).positions
            now = np.linalg.norm(q[e[:,0]]-q[e[:,1]], axis=1)
            return np.percentile(now[rest>5e-4]/rest[rest>5e-4], 99.9)
        with mock.patch.object(Binding, "separate", lambda self, p, w: w), mock.patch("studio.sculpture.keep"), \
                mock.patch("studio.sculpture.fetch", side_effect=OSError):
            before = stretch(build(doc))
        self.assertLess(stretch(build(doc)), 1.2*before)

    def test_taper(self):
        s = build(DOC).bones
        l,r = (s.named[k+"_leg"] for k in ("left","right"))
        a,b = (s.limbs[i].joints[0] for i in [l,r])
        p = (a+b)/2 + [[0,0,-.2],[.02,0,-.2],[-.02,0,-.2],[.02,0,-.08]]
        w = np.zeros((len(p),s.start[-1]),"f4")
        w[:,[s.start[l],s.start[r]]] = .45
        w[:,0] = .10
        binding = Binding.__new__(Binding)
        binding.s = s
        got = binding.separate(p,w)
        np.testing.assert_array_equal(w[0],got[0])
        np.testing.assert_array_equal(w[:,0],got[:,0])
        np.testing.assert_allclose(w.sum(1),got.sum(1),atol=1.e-6)
        self.assertEqual(got[1,s.start[r]],0)
        self.assertEqual(got[2,s.start[l]],0)
        self.assertTrue(0 < got[3,s.start[r]] < .45)


if __name__ == "__main__":
    unittest.main()
