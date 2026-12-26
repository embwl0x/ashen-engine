"""Cut the sculptor's heads and hand once for all costumes. PYTHONPATH=mac .venv-metal/bin/python -m studio.cast.make"""
from pathlib import Path
import numpy as np

from .. import clay, human
from ..sculpt import pigment
from . import cluster


def carve(name,strokes):
    base = "#c88969"
    p,n,s,t = clay.Clay({name:dict(look="skin",color=base,strokes=strokes)}).raw(name,finest=.145)
    data = {}
    for j,dot in enumerate((.28,.92,2.55,5.7)):
        cell = dot*np.where((p[:,1]<-5)&(p[:,2]<3),.84,1.95)[:,None] if name!="hand" else dot*1.45
        own,N,T = cluster(p,n,t,cell)
        data[f"v{j}"] = np.column_stack((p[own],N,s[own,:3]/pigment(base),s[own,5])).astype("f4")
        data[f"t{j}"] = T.astype("u2")
    np.savez_compressed(Path(__file__).with_name(name+".npz"),**data)


if __name__=="__main__":
    for i in range(4): carve(f"face{i}",human.head(human.settled(dict(male=i%2,age=i//2))))
    carve("hand",human.hand(human.settled({})))
