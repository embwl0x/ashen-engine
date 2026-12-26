"""Keep the combing field and hands. PYTHONPATH=mac .venv-metal/bin/python -m studio.cast.make"""
from pathlib import Path
import numpy as np

from .. import clay, human, sculpture
from ..sculpt import pigment
from . import cluster


def skin(age):
    m = human.settled(dict(age=age))
    return sculpture.clay({"skin":{"from":"body","look":"skin","color":sculpture.TONE}},m)


if __name__=="__main__":
    c = skin(0)
    p,n,s,t = c.raw("skin",finest=.09)
    t = t.reshape(-1,3)
    own,t = np.unique(t[(p[t,2]>123).all(1)].ravel(),return_inverse=True)
    p,n,s = p[own],n[own],s[own]
    cell = np.where((p[:,1]<-5)&(p[:,2]>145)&(p[:,2]<161),.39,.39*2.4)
    own,N,T = cluster(p,n,t,cell[:,None])
    data = dict(v1=np.column_stack((p[own],N)).astype("f4"),t1=T.astype("u2"))
    grid = np.mgrid[-15:15:.5,-16:16:.5,120:174:.5]
    data["field"] = np.clip(c.distance("skin",grid.reshape(3,-1).T,4)*30,-127,127).astype("i1").reshape(grid.shape[1:])
    np.savez_compressed(Path(__file__).with_name("skin.npz"),**data)

    base = "#c88969"
    hand = dict(look="skin",color=base,strokes=human.hand(human.settled({})))
    p,n,s,t = clay.Clay({"hand":hand}).raw("hand",finest=.145)
    data = {}
    for j,dot in enumerate((.28,.92,2.55,5.7)):
        own,N,T = cluster(p,n,t,dot*1.45)
        data[f"v{j}"] = np.column_stack((p[own],N,s[own,:3]/pigment(base),s[own,5])).astype("f4")
        data[f"t{j}"] = T.astype("u2")
    np.savez_compressed(Path(__file__).with_name("hand.npz"),**data)
