"""The sculptor's body at rest. Comb once, then carry the strands on the head bone."""
from functools import cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.ndimage import map_coordinates

from .. import clay, human, sculpture
from ..sculpt import Figure, pigment, norm, indices


@cache
def kept(key):
    with np.load(Path(__file__).with_suffix(".npz")) as f: return f[key]


class Comb:
    def distance(self,part,p,reach):
        return map_coordinates(kept("field"),((p-[-15,-16,120])*2).T,order=1,cval=127,output="f4")/30


def grown(**opts):
    # A haircut survives a new costume, move or dye. Keep both sides of each ribbon.
    source = Path(__file__)
    key = json.dumps([sculpture.CODE,source.stat().st_mtime_ns,source.with_suffix(".npz").stat().st_mtime_ns,opts],sort_keys=True)
    folder = clay.held(hashlib.sha1(key.encode()).hexdigest()[:20])
    try: return tuple(clay.read(folder/f"{k}.npy") for k in "pns")
    except (OSError,ValueError,EOFError):
        v = kept("v1")
        f = human.hair(Comb(),(v[:,:3],v[:,3:6],None,kept("t1")),np.full(3,.3),**opts)
        clay.keep(folder,dict(p=f.positions,n=f.normals,s=f.surface))
        return f.positions,f.normals,f.surface


def comb(w,j,add):
    hair = w["hair"]
    trim = min([q["trim"] for q in w["wear"] if "trim" in q]+[20])
    length = hair.get("length",8)
    if not trim or not (length or hair.get("bun") or hair.get("locks")): return
    opts = {k:hair[k] for k in ("volume","sweep","ponytail","bun","loose","locks","streaks") if k in hair}
    opts.update(length=length,part=hair.get("part",-1.9),wave=hair.get("wave",hair.get("curl",.3)*1.8))
    if hair.get("braid"): opts.update(length=8)
    count,step = ((3800,2),(910,4),(210,6),(210,6))[j]
    p,n,s = grown(count=count,seed=w["seed"],**opts)
    if j==3:
        # Far away only the envelope of the same comb is visible.
        from . import locks, cluster
        path = p[::2]*100
        path[:,2] = np.minimum(human.EYES+trim,path[:,2])
        if w["age"]<17: path += (path-[0,0,148])*(.36*min(1,(17-w["age"])/14))
        a,b,_,t = locks(path,scale=max(2,np.ptp(path,axis=0).max()/50))
        if len(t):
            own,N,T = cluster(a,b,t,3.3)
            if len(T): return add(a[own],T,"hair",2,-3,n=N)
    rings = np.unique(np.r_[np.arange(0,26,step),25])
    take = np.arange(len(p)).reshape(-1,26,2)[:,rings].ravel()
    p,n,s = p[take],n[take],s[take]
    p[:,2] = np.minimum(p[:,2],(human.EYES+trim)*.01)
    if hair.get("shaved"): p[:,2] += np.maximum(0,1.54-p[:,2])*hair["shaved"]
    # Preserve coverage as adjacent strands become one broad ribbon.
    wider = (1.38,4.4,16,28)[j]
    side = norm(np.cross(n,np.where(abs(n[:,2:])<.95,[0,0,1],[0,1,0])))
    p += side*s[:,4:5]*(wider-1)
    s[:,4] *= wider
    # Wind lifts the loose ends, leaving roots and the part alone.
    wind = np.asarray(w.get("wind",[0,0]))
    p[:,:2] += .026*wind*np.clip((1.54-p[:,2:])/ .18,0,1)**2
    if w["age"]<17: p += (p-[0,0,1.48])*(.36*min(1,(17-w["age"])/14))
    s[:,1] = s[:,0]/.3
    s[:,0] = -4
    t = indices(len(rings),2,strips=len(p)//(len(rings)*2)).astype("u4")
    for q in (p,n,s,t): q.flags.writeable = False
    return Figure(p,n,s,t)


def face(w,m,j,add):
    skin,hair = w["skin"],w["hair"]
    v,t = kept(f"v{j}"),kept(f"t{j}")
    child,old = np.clip([(17-w["age"])/14,m["age"]],0,1)
    male = m["male"]
    depth,width,slant,bridge,tilt,brow,skew,smile = np.random.default_rng(w["seed"]).uniform(-1,1,8)
    shift = None
    if w.get("shift"):
        doc = dict(parts={"skin":{"from":"body"}},shift=w["shift"])
        shift = sculpture.sent(doc,{"skin":(kept("v0")[:,:3],)},m,None)

    def shape(p):
        x,y,h = p.T
        z = h-human.EYES
        a = abs(x)
        front = np.clip((-y-2)/4,0,1)
        def near(at,up,r,s): return np.exp(-((a-at)/r)**2-((z-up)/s)**2)*front
        eye = near(3.1,0,2.2,1.25)
        ear = np.clip((a-5.8)/1.2,0,1)*np.exp(-((z+1)/4)**2)
        nose = near(0,-3,2.2,1.65)
        mouth = near(0,-6.55,3.3,1.36)
        cheek = near(4,-3.5,2.45,2.8)
        jaw = np.exp(-((z+7.8)/3.3)**2)*np.clip((3-y)/4,0,1)
        neck = np.clip((-z-11)/5,0,1)
        shoulder = np.clip((-z-15)/5,0,1)
        q = p.copy()
        q[:,0] += x*((m["jaw"]-1)*.85*jaw+.8*(m["cheeks"]-1)*cheek+(m["nose"]-1)*nose+.18*width*mouth)
        q[:,0] += np.tanh(1.4*x)*(.24*tilt*eye+.41*m["full"]*cheek+.33*male*jaw)+.085*skew*nose
        q[:,0] += x*(neck*(.23*male+.34*(m["build"]-1))*(1-shoulder)+shoulder*(m["shoulders"]-1))
        q[:,1] += .47*bridge*nose-.32*male*(nose+near(3,1.9,2.6,.9))-.48*m["full"]*cheek
        q[:,1] -= .42*depth*jaw+.68*(m["lips"]-1)*mouth
        q[:,2] += (.16*slant*(a-3.1)-z*(.16*old+.075*tilt))*eye+(.26*brow-.34*male-.18*old)*near(3,2,2.6,.78)
        q[:,2] += (skin.get("ears",0)+.15*old*(z+1))*ear-.34*old*nose
        q[:,2] += ((z+6.55)*(m["lips"]-1)+a*(.22*m["smile"]+.09*smile)+x*.032*skew+.26*width)*mouth
        q[:,2] += np.minimum(z+2,0)*(.072*depth-.17*child+.052*male)*jaw
        q[:,0] += x*(.076*depth+.045*male)*np.exp(-((z+3.5)/6.5)**2)
        q[:,1] += .34*slant*near(0,0,1.3,2.6)
        q[:,2] -= (.15*male+.34*old)*near(3,-1.15,2,.7)
        q[:,2] -= .57*old*cheek+.31*old*mouth
        return shift(q).astype("f4") if shift else q

    p = shape(v[:,:3]+v[:,3:6]*(old*v[:,10:11]))
    # Keep what a neckline can reveal. Below its edge the body is inside the cloth.
    x,y,z = p.T
    drop = max((q.get("neck",2) for q in w["wear"] if q.get("top",140)>=135 and "length" in q),default=2)
    throat = np.clip(1-abs(x)/8,0,1)
    radius = np.hypot(x,y-1.6)
    draw = np.minimum(1,(4.32+.53*male+.22*np.maximum(0,143-z))/np.maximum(radius,.01))
    draw += (1-draw)*np.clip((z-144)/2,0,1)
    p[:,0] *= draw
    p[:,1] = 1.6+(y-1.6)*draw
    use = z>138-drop*np.where(y<0,throat,0)
    t = t.reshape(-1,3)
    keep,t = np.unique(t[use[t].any(1)].ravel(),return_inverse=True)
    p,v = p[keep],v[keep]
    n = norm(clay.normals(p,t.reshape(-1,3))+.55*v[:,3:6])
    rgb = pigment(skin["color"])*v[:,6:9]
    if hair.get("length",8): rgb = human.scalp(np.column_stack((rgb,rgb)),p,[.024,.017,.014],strength=.94)[:,:3]
    if j>=2:
        x,y,z = p.T
        socket = np.exp(-((abs(x)-3.1)/1.65)**4-((z-human.EYES)/.94)**2)
        brow = np.exp(-((abs(x)-3.15)/2)**4-((z-human.EYES-1.6)/.55)**2)
        rgb *= (1-(.77*socket+.56*brow)*(y<-5))[:,None]
        if hair.get("beard"): rgb = human.stubbled(np.column_stack((rgb,rgb)),p,[.025,.016,.01],strength=.85)[:,:3]
    for mark in skin.get("paint",[]):
        d = np.linalg.norm((p-[0,0,human.EYES]-mark["at"])/mark["size"],axis=1)
        rgb += (pigment(mark["color"])-rgb)*np.clip((1-d)*6,0,1)[:,None]
    neck = (False,[136,147,151],[1,2,2])
    add(p,t,rgb,neck,v[:,9],n=n)
    if j<2:
        for sign in (-1,1):
            at = np.array([3.12*sign,-7,human.EYES])
            a,b,c,d = sculpture.eyeball(shape(at[None])[0],iris=w.get("face",{}).get("iris",.64),
                color=pigment(w.get("face",{}).get("eyes","#50331e")),gaze=(-sign*1.1,-2),steps=(32,14)[j])
            add(a,d,c[:,:3],2,-10,c[:,3:5],b)
        for name in ("lashes","brows"):
            a = kept(name)
            wide = 1+.48*male if name=="brows" else 1-.28*male
            if j:
                rings = 10 if name=="lashes" else 9
                a = a.reshape(-1,rings,2,12)[::4,::2].reshape(-1,12)
                corners = indices(5,2,strips=len(a)//10)
            else: corners = kept(name+"T")
            add(shape(a[:,:3]),corners,a[:,6:9]*[.04,.021,.015],2,-11.4,a[:,9:11]*[1,wide*(1+2*j)],a[:,3:6])
        if length:=hair.get("beard"):
            f = human.beard(None,(p,n,None,t),[.036,.023,.019],length=length,count=2600)
            add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5]*[1,3],f.normals)
