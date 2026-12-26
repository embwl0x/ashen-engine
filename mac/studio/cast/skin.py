"""The sculptor's body at rest. Comb once, then carry the strands on the head bone."""
from functools import cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.ndimage import map_coordinates

from .. import clay, human, sculpture, face as features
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
        a = np.linspace(-np.pi,np.pi,41 if j==2 else 9)
        u = np.linspace(0,1,9 if j==2 else 5)[:,None]
        bottom = np.interp(abs(np.degrees(a)),human.LINE[:,0],human.LINE[:,1])
        bottom += human.retreat(np.column_stack((7*np.sin(a),-9*np.cos(a),bottom)),hair.get("hairline",0),hair["recession"])
        bottom -= max(0,length-10)*human.smooth_(.74,1.84,abs(a))*(.87+.12*np.cos(9*a))
        # Keep separate tips and a lighter ridge down the length of each lock.
        tips = np.random.default_rng(w["seed"]).uniform(-1,1,len(a))
        tips[-1] = tips[0]
        bottom += (.48+.045*length)*tips
        z = (1-u)*bottom+u*(12+curl)
        r = np.sqrt(np.maximum(.0001,1-(np.maximum(z-3,0)/(9.1+curl))**2))
        r *= 1+.043*np.sin(8*a+.23*z)*(1-u)-.18*np.clip(-z/13,0,1)
        p = np.stack((r*(7.7+curl)*np.sin(a),.7-r*(10+curl)*np.cos(a),np.minimum(z,trim)+human.EYES),2)
        q = features.skull(p.reshape(-1,3),m)
        ink = (1+.28*tips*(1-u))[:,:,None]*hair["tone"]
        return add(q,indices(*p.shape[:2]),ink.reshape(-1,3),2,-3,n=norm((q-[0,1,159])*[1,.75,.56]))
    j = min(j,1)
    opts = {k:hair[k] for k in ("volume","sweep","ponytail","bun","loose","locks","streaks","hairline","recession") if k in hair}
    opts.update(length=length,part=hair.get("part",-1.9),wave=hair.get("wave",curl*1.38),pitch=14/(1+3*curl**3))
    count,step = ((5200,2),(555,4))[j]
    p,n,s = grown(count=count,guides=(270,86)[j],seed=w["seed"],**opts)
    rings = np.unique(np.r_[np.arange(0,26,step),25])
    take = np.arange(len(p)).reshape(-1,26,2)[:,rings].ravel()
    p,n,s = p[take],n[take],s[take]
    p = features.skull(p*100,m)*.01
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
    if w["age"]<17: p += (p-[0,0,1.48])*(.36*min(1,(17-w["age"])/14))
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


def face(w,m,j,add):
    skin,hair = w["skin"],w["hair"]
    v,t = kept(f"v{j}"),kept(f"t{j}")
    old,male = m["age"],m["male"]
    shape = lambda p: features.head(p,m)
    if w.get("shift"):
        doc = dict(parts={"skin":{"from":"body"}},shift=w["shift"])
        shift = sculpture.sent(doc,{"skin":(kept("v0")[:,:3],)},m,None)
        shape = lambda p: shift(features.head(p,m)).astype("f4")
    p = shape(v[:,:3]+v[:,3:6]*(old*v[:,10:11]))
    p[:,0] *= 1+np.clip((150-v[:,2])/5,0,1)*(.16*male+.29*(m["build"]-1))
    # Keep what a neckline can reveal. Below its edge the body is inside the cloth.
    x,y,z = p.T
    drop = max((q.get("neck",2) for q in w["wear"] if q.get("top",140)>=135 and "length" in q),default=2)
    throat = np.clip(1-abs(x)/8,0,1)
    radius = np.hypot(x,y-1.6)
    draw = np.minimum(1,(4.32+.53*male+.22*np.maximum(0,143-z))/np.maximum(radius,.01))
    draw += (1-draw)*human.smooth_(143.5,147.2,v[:,2]-.62*np.minimum(0,y+3))
    p[:,0] *= draw
    p[:,1] = 1.6+(y-1.6)*draw
    use = z>138-drop*np.where(y<0,throat,0)
    t = t.reshape(-1,3)
    keep,t = np.unique(t[use[t].any(1)].ravel(),return_inverse=True)
    p,v = p[keep],v[keep]
    n = norm(clay.normals(p,t.reshape(-1,3))+.55*v[:,3:6])
    rgb = pigment(skin["color"])*v[:,6:9]
    home = v[:,:3]-[0,0,human.EYES]
    x,y,z = home.T
    if hair.get("length",8):
        edge = human.above_line(home)-human.retreat(home,hair.get("hairline",0),hair["recession"])
        shade = human.smooth_(0,1.4,edge)*min(.97,hair.get("density",1))*(z>-7)
        rgb += (hair["tone"]-rgb)*shade[:,None]
    if beard:=max(hair["stubble"],.8 if hair.get("beard") else 0):
        color = pigment(hair["beardColor"]) if "beardColor" in hair else np.array(hair["tone"])*(.57 if hair.get("beard") else .09)
        rgb += (np.minimum(color,rgb)-rgb)*(.62*beard*human.shaved(home))[:,None]
    if j<2:
        a = abs(x)
        lines = np.exp(-((a-2.6+.49*(z+5))/.22)**2-((z+5.3)/1.7)**2)
        lines += np.exp(-((z+1.42-.19*(a-3)**2)/.19)**2-((a-3)/1.6)**4)
        lines += np.exp(-((z+14+.11*x*x)/2.1)**2)*np.cos(5*z+.22*x*x)**8
        rgb *= (1-.34*old*lines*(y<-2))[:,None]
        if spots:=skin.get("spots",old*.44): rgb *= 1-spots*human.smooth_(.76,.96,human.grain(home/.27,w["seed"]))[:,None]
        if scar:=skin.get("scar"):
            d = ((x-scar[0]+.28*(z-scar[1]))/.13)**2+((z-scar[1])/max(.01,scar[2]))**2
            rgb += np.exp(-d)[:,None]*[.17,.061,.055]*(y<-4)[:,None]
        if ink:=skin.get("makeup"): rgb[v[:,9]<-9.15] = pigment(ink)
    if j>=2:
        x,y,z = p.T
        socket = np.exp(-((abs(x)-3.1)/1.65)**4-((z-human.EYES)/.94)**2)
        brow = np.exp(-((abs(x)-3.15)/2)**4-((z-human.EYES-1.6)/.55)**2)
        rgb *= (1-(.77*socket+.56*brow)*(y<-5))[:,None]
    for mark in skin.get("paint",[]):
        d = np.linalg.norm((p-[0,0,human.EYES]-mark["at"])/mark["size"],axis=1)
        rgb += (pigment(mark["color"])-rgb)*np.clip((1-d)*6,0,1)[:,None]
    neck = (False,[136,147,151],[1,2,2])
    add(p,t,rgb,neck,v[:,9],n=n)
    if j<2:
        reading = any(q.get("reading") for q in w["wear"])
        for sign in (-1,1):
            at = np.array([3.12*sign,-7,human.EYES])
            a,b,c,d = sculpture.eyeball(at,iris=m.get("iris",.65),
                color=pigment(m["eyes"]),gaze=(-sign*5,-13) if reading else (-sign*1.1,-2),steps=(32,14)[j])
            # Lids change their opening, the cornea stays round and tangent to them.
            pole = at+[0,-1.32,0]
            add(a+shape(pole[None])[0]-pole,d,c[:,:3],2,-10.2,c[:,3:5],b)
        for name in ("lashes","brows"):
            a = kept(name)
            wide = m["brow"] if name=="brows" else 1-.28*male
            if j:
                rings = 10 if name=="lashes" else 9
                a = a.reshape(-1,rings,2,12)[::4,::2].reshape(-1,12)
                corners = indices(5,2,strips=len(a)//10)
            else: corners = kept(name+"T")
            at = a[:,:3].copy()
            if name=="brows":
                at[:,2] += np.interp(abs(at[:,0]),[1.4,3.8,5.4],[.47,-.12,.2])+.23*(wide-1)*(at[:,2]-human.EYES-1.65)
            add(shape(at),corners,a[:,6:9]*np.minimum([.070,.046,.036],hair["tone"]),2,-11.4,a[:,9:11]*[1,wide*(1+2*j)],a[:,3:6])
        if length:=hair.get("beard") or (.065 if hair["stubble"]>.25 and j==0 else 0):
            f = human.beard(None,(p,n,None,t),color,length=length,count=int((2400,360)[j]*beard),seed=w["seed"])
            add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5]*[1,3 if length>.2 else 1.1],f.normals)
