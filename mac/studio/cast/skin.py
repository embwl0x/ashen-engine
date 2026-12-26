"""Comb once, then carry the strands on the head bone."""
from functools import cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree

from .. import clay, human, sculpture, face as features
from ..sculpt import Figure, norm, indices
from ..head import kit, fit_roots


@cache
def kept(key):
    p,_,t,_ = kit()
    p,t = p[:11248],t[:22288]
    return dict(v1=np.column_stack((p,clay.normals(p,t))),t1=t)[key]


class Comb:
    def __init__(self,v):
        self.v,self.tree = v,cKDTree(v[:,:3])

    def distance(self,part,p,reach):
        d,i = self.tree.query(p)
        return np.where(d>reach, d, ((p-self.v[i,:3])*self.v[i,3:]).sum(1))


def grown(**opts):
    # A haircut survives a new costume, move or dye. Keep both sides of each ribbon.
    source = Path(__file__)
    key = json.dumps([sculpture.CODE,source.stat().st_mtime_ns,(source.parents[1]/"head.py").stat().st_mtime_ns,opts],sort_keys=True)
    folder = clay.held(hashlib.sha1(key.encode()).hexdigest()[:20])
    try: return tuple(clay.read(folder/f"{k}.npy") for k in "pns")
    except (OSError,ValueError,EOFError):
        v = kept("v1")
        f = human.hair(Comb(v),(v[:,:3],v[:,3:6],None,kept("t1")),np.full(3,.3),**opts)
        clay.keep(folder,dict(p=f.positions,n=f.normals,s=f.surface))
        return f.positions,f.normals,f.surface


def comb(w,m,j,add):
    hair = w["hair"]
    trim = min([q["trim"] for q in w["wear"] if "trim" in q]+[20])
    length = hair.get("length",8)
    if not trim or not (length or hair.get("bun") or hair.get("locks")): return
    if not hair.get("density",1): return
    if hair.get("braid") or trim<20: length = min(length,8)
    curl = max(0,hair["curl"])
    if j==3 or j==2 and not any(hair.get(k) for k in ("ponytail","bun","locks")):
        # Once a lock is less than a pixel wide, draw its fall from the same hairline.
        a = np.linspace(-np.pi,np.pi,49 if j==2 else 11)
        u = np.linspace(0,1,12 if j==2 else 5)[:,None]
        bottom = np.interp(abs(np.degrees(a)),human.LINE[:,0],human.LINE[:,1])
        bottom += human.retreat(np.column_stack((7*np.sin(a),-9*np.cos(a),bottom)),hair.get("hairline",0),hair["recession"])
        bottom -= max(0,length-10)*human.smooth_(.74,1.84,abs(a))*(.87+.12*np.cos(9*a))
        # Keep separate tips and a lighter ridge down the length of each lock.
        tips = np.random.default_rng(w["seed"]).uniform(-1,1,len(a))
        tips[-1] = tips[0]
        bottom += (.28+.034*length)*tips
        z = (1-u)*bottom+u*(12+curl)
        r = np.sqrt(np.maximum(.0001,1-(np.maximum(z-3,0)/(9.1+curl))**2))
        r *= 1+.043*np.sin(8*a+.23*z)*(1-u)-.18*np.clip(-z/13,0,1)
        p = np.stack((r*(7.7+curl)*np.sin(a),.7-r*(10+curl)*np.cos(a),np.minimum(z,trim)+human.EYES),2)
        q = features.skull(p.reshape(-1,3),m)
        ink = np.stack((np.full_like(z,-4),1+.15*tips*(1-u),np.zeros_like(z)),2)
        return add(q,indices(*p.shape[:2]),ink.reshape(-1,3),2,-3,n=norm((q-[0,1,159])*[1,.75,.56]))
    j = min(j,1)
    opts = {k:hair[k] for k in ("volume","sweep","ponytail","bun","loose","locks","streaks","hairline","recession") if k in hair}
    opts.update(length=length,part=hair.get("part",-1.9),wave=hair.get("wave",curl*1.38),pitch=14/(1+3*curl**3))
    count,step = ((5200,2),(555,4))[j]
    p,n,s = grown(count=count,guides=(270,86)[j],seed=w["seed"],**opts)
    rings = np.unique(np.r_[np.arange(0,26,step),25])
    take = np.arange(len(p)).reshape(-1,26,2)[:,rings].ravel()
    p,n,s = p[take],n[take],s[take]
    p = fit_roots(p*100,m,len(rings))*.01
    # Draw the ends back towards the nape. Neighbouring strands bend in the same lock.
    x,y,z = p.T
    fall = np.clip((1.57-z)/.125,0,1)
    if not any(k in opts for k in ("bun","ponytail","locks")):
        a = np.arctan2(x,y)
        x *= 1-fall*(.31+.085*np.sin(14*a+28*z))
        y -= fall*np.maximum(0,y-.096)*.55
        z += fall*.016*np.sin(13*a)
        x += fall*.006*np.sin(21*a+z*39)
        y += fall*.007*np.cos(19*a+z*35)
    if trim<20:
        p[:,:2] *= 1-.24*np.clip((z-1.56)/.05,0,1)[:,None]
        z[:] = np.minimum(z,(human.EYES+trim)*.01)
    if hair.get("shaved"): p[:,2] += np.maximum(0,1.54-p[:,2])*hair["shaved"]
    # Preserve coverage as adjacent strands become one broad ribbon.
    wider = (.95,2.86)[j]*hair.get("thickness",1)*hair.get("density",1)
    side = norm(np.cross(n,np.where(abs(n[:,2:])<.95,[0,0,1],[0,1,0])))
    p += side*s[:,4:5]*(wider-1)
    s[:,4] *= wider
    s[:,3] *= np.clip((1.55-z)/.17,0,1)
    grey = np.random.default_rng(w["seed"]).random(len(take)//(2*len(rings)))<hair["grey"]
    strands = np.where(grey.repeat(len(rings)*2)[:,None],[.32,.31,.29],hair["ink"])
    # A ribbon covers a bundle. Mix silver through it before the bundle becomes a pixel.
    s[:,:3] *= (.32*strands+.68*np.array(hair["tone"]))/.3
    s[:,5] = -11.45
    t = indices(len(rings),2,strips=len(p)//(len(rings)*2)).astype("u4")
    for q in (p,n,s,t): q.flags.writeable = False
    f = Figure(p,n,s,t)
    f.wind = w.get("wind",[0,0])
    return f
