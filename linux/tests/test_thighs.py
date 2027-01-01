"""No support from the far leg on the inner thigh, with a shared fork."""
import unittest
import numpy as np
from studio.sculpture import build,merge
from studio.bones import Binding
from ashen_core.deform import bent
from test_wrinkles import DOC


class Thighs(unittest.TestCase):
    def test_inner_thigh(self):
        def sample(flag):
            doc = DOC if flag is None else merge(DOC, {"separate_thighs":flag})[0]
            m = build(doc)
            s = m.bones
            l,r = (s.named[k+"_leg"] for k in ("left","right"))
            hip = s.limbs[l].joints[0]
            p = m.meshes["skin"].positions
            b = m.bonded(m.key, s.start[-1])["skin"]
            below = hip[2]-p[:,2]
            band = (abs(p[:,0])<.040)&(below>.15)&(below<.255)
            far = np.where(p[band,0]>0,s.start[r],s.start[l])
            wrong = ((b["bone"][band]==far[:,None])*b["weight"][band]).sum(1)
            return b,wrong,b[below<.05]
        before,leak,upper = sample(None)
        self.assertGreater(leak.max(), .05*65535)
        after,leak2,upper2 = sample(True)
        self.assertFalse(leak2.any())
        np.testing.assert_array_equal(upper,upper2)
        np.testing.assert_array_equal(before,sample(False)[0])

    def test_skirt(self):
        """One piece of cloth over both legs is not cut in two down the middle."""
        skirt = {"look":"cloth", "color":"#803040", "worn":["skin"], "gap":.4,
                 "bell":{"add":"limb", "path":[[0,.3,100,12],[0,.3,85,13],[0,.3,66,11]]}}
        doc = {**DOC, "parts":{**DOC["parts"], "skirt":skirt}}
        def stretch(flag):
            m = build(merge(doc, {"separate_thighs":flag})[0])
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
        self.assertLess(stretch(True), 1.2*stretch(False))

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
