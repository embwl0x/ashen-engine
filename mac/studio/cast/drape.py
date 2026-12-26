"""Lay out flat gores, stitch their common edges and keep the motion of each cut."""
import ctypes as ct
from functools import cache
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np

from ..sculpt import norm
from .cut import cloth

HERE = Path(__file__).parent
BUILD = HERE.parents[2]/".build"
SOURCE = (HERE/"fall.h").read_bytes()
KEY = sha256(SOURCE+(HERE/"fall.cpp").read_bytes()).hexdigest()[:16]


@cache
def native():
    lib = BUILD/f"fall-{KEY}.so"
    if not lib.exists():
        BUILD.mkdir(exist_ok=True)
        metal = ["-x","objective-c++","-fobjc-arc","-framework","Metal","-framework","Foundation"] if sys.platform=="darwin" else []
        with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
            target = Path(tmp)/lib.name
            subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC",*metal,HERE/"fall.cpp","-o",target],check=True)
            target.replace(lib)
    lib = ct.CDLL(str(lib))
    lib.finish_fit.restype = ct.c_float
    return lib


def seams(pattern,closed,start,mat):
    """Two neighbours along each thread, diagonals for shear, second neighbours for bending."""
    h,w = pattern.shape[:2]
    y,x = np.indices((h,w))
    strength = .19-.1*mat.get("stretch",.08)
    bend = .012+.045*mat.get("stiff",.35)+.012*mat.get("lining",0)
    links = []
    for dy,dx,k in ((1,0,strength),(0,1,strength),(1,1,.077),(1,-1,.077),(2,0,bend),(0,2,bend)):
        j,i = y+dy,x+dx
        take = (j<h)&(closed|((i>=0)&(i<w)))
        a,b = (y*w+x)[take],(j*w+i%w)[take]
        d = pattern[j[take],i[take]%w]-pattern[take]
        # A dart changes the width from row to row, not the length of the outermost thread.
        if pattern.shape[2]==2: d[:,0] = dx*(pattern[y[take],-1,0]+pattern[j[take],-1,0])/(2*(w-1))
        length = np.linalg.norm(d,axis=1)
        links.append(np.column_stack((a,b+start,length,np.full(len(a),k))))
        links.append(np.column_stack((b,a+start,length,np.full(len(a),k))))
    # A thread cannot stretch farther than its full length from the pin.
    if "anchor" in mat:
        row = mat["anchor"]
        take = y!=row
        a = (y*w+x)[take]
        length = np.abs(pattern[:,:,1]-pattern[row,:,1])[take]*1.06
        links.append(np.column_stack((a,start+row*w+a%w,length,np.full(len(a),-.8))))
    links = np.vstack(links)
    return links[links[:,0].argsort()]


def solve(parts,seconds,wind,repeat=True,floor=0):
    frames = len(parts[0][0])
    dt = seconds/(frames if repeat else frames-1)
    air = np.zeros((frames,4),"f4")
    air[:,:2] = np.asarray(wind)*1.75
    air[:,2:] = -9.81,dt
    if not repeat:
        t = np.arange(frames)*dt
        air[:,:2] *= (1+.23*np.sin(t*7))[:,None]
        air[:,2] += np.linalg.norm(wind)*(.62*np.sin(9*t)+.26*np.sin(15*t))
    sizes,cut,links,fit,bodies = [],[],[],[],[]
    n = bones = edges = 0
    for p,pattern,closed,pin,mat,over in parts:
        if closed: p,pattern,pin = p[:,:,:-1],pattern[:,:-1],pin[:,:-1]
        link = seams(pattern,closed,n,mat)
        fit.append(p.reshape(frames,-1,3))
        end = n+fit[-1].shape[1]
        offsets = np.searchsorted(link[:,0],np.arange(end-n+1))+edges
        gap = .007+.01*mat.get("thickness",.2)+.003*mat.get("lining",0)
        if mat.get("outside"): gap = -gap
        cut.append(np.column_stack((pin.ravel(),offsets[:-1],offsets[1:],np.full(end-n,gap))))
        links.append(np.column_stack((link[:,1:],np.zeros(len(link)))))
        bodies.append(over)
        sizes.append([n,end,bones,bones+over.shape[1]])
        n,bones,edges = end,bones+over.shape[1],edges+len(link)
    target = np.zeros((frames,n,4),"f4")
    target[:,:,:3] = np.concatenate(fit,1)
    params = [[n,frames,max(1,int(np.ceil(dt*80))),repeat],[floor,0,bones,0],*sizes]
    film = np.empty_like(target)
    data = [np.ascontiguousarray(q,"f4") for q in (np.empty((3,n,4),"f4"),np.vstack(cut),np.vstack(links),
                                                   np.concatenate(bodies,1),target,film,params,air)]
    if max(q.nbytes for q in data)>=2**31 or edges>=2**24:
        raise ValueError("Cloth buffer too large. Use a shorter shot or a wider space between stitches")
    gpu = native().drape(SOURCE,len(parts),(ct.c_void_p*8)(*(q.ctypes.data for q in data)),(ct.c_int*8)(*(q.nbytes for q in data)))
    if os.getenv("ASHEN_FIT"): print("Metal" if gpu else "CPU",len(parts),"pieces",n,"points",file=sys.stderr)
    for (p,_,closed,*_), (a,b,_,_) in zip(parts,sizes):
        q = film[:,a:b,:3].reshape(frames,p.shape[1],-1,3)
        yield np.concatenate((q,q[:,:,:1]),2) if closed else q


def normals(q,closed):
    d = np.gradient(q,axis=2)
    if closed: d[:,:,0] = d[:,:,-1] = q[:,:,1]-q[:,:,-2]
    return norm(np.cross(d,np.gradient(q,axis=1)))


def dress(p,n,v,panels,bones,period,wind,repeat):
    # Cache only the moving cloth. Half precision offsets retain fine folds far from the origin.
    take = np.concatenate([np.arange(a,b) for a,_,_,_,_,_,b in panels])
    before = p[:,take]
    key = sha256(KEY.encode()+Path(__file__).read_bytes())
    key.update(repr((period,wind,repeat)).encode())
    for a,end,q,zone,pin,closed,b in panels:
        key.update(str((a,end,cloth(q),zone,closed,b)).encode())
        key.update(pin.tobytes())
    for data in (v[take,:3],before,*bones.values()): key.update(data.tobytes())
    file = BUILD/("cut-"+key.hexdigest()[:24]+".npy")
    if repeat and file.exists():
        d,m = np.load(file,mmap_mode="r")
        p[:,take],n[:,take] = before+d,m
        if os.getenv("ASHEN_FIT"): print("Kept",file.name,file=sys.stderr)
        return
    fit_clothes(p,n,v,panels,bones,period,wind,repeat)
    if repeat:
        packed = np.array([p[:,take]-before,n[:,take]],"f2")
        with tempfile.NamedTemporaryFile(dir=BUILD,delete=False) as new: np.save(new,packed)
        os.replace(new.name,file)
        p[:,take],n[:,take] = before+packed[0],packed[1]


def fit_clothes(p,n,v,panels,bones,period,wind,repeat):
    if not panels: return
    pieces,previous = [],{}
    covered = min((v[a:b,2].min() for a,b,_,zone,*_ in panels if zone=="body"),default=1.4)
    for start,end,q,zone,pin,closed,over in panels:
        mat = cloth(q)
        shape = (len(p),*pin.shape,3)
        fit = p[:,start:end].reshape(shape)
        rest = v[start:end,:3].reshape(shape[1:])
        # Cut the width from the fitting, but leave slack lengthwise for the elbow and boot.
        width = np.linalg.norm(np.diff(rest,axis=1),axis=2).sum(1)
        length = np.linalg.norm(np.diff(rest,axis=0),axis=2).mean(1)
        flat = np.stack(np.broadcast_arrays(width[:,None]*np.linspace(0,1,len(rest[0])),np.r_[0,length.cumsum()][:,None]),2)
        if zone=="hair" or zone.startswith("braid"): flat = rest
        if "span" in q: mat["anchor"] = 0
        if zone=="body" and rest[0,0,2]<.88: mat["anchor"] = np.argmin(abs(rest[:,0,2]-.96))
        body = bones.get(zone,np.empty((len(p),0,4)))
        if zone=="body" and rest[0,0,2]<.88 and body.size:
            # Start on the outside even if a stride already crosses the flat hem at frame zero.
            # Slide over each leg along the outward direction of the fitting.
            fit = fit.copy()
            normal = norm(fit-fit.mean(2,keepdims=True))
            normal[...,2] = 0
            for a,b in zip(body[:,::2].transpose(1,0,2),body[:,1::2].transpose(1,0,2)):
                h = (b-a)[:,None,None]
                d = fit-a[:,None,None,:3]
                u = np.clip(d[...,2]/np.minimum(-.01,h[...,2]),0,1)
                d -= h[...,:3]*u[...,None]
                r = a[:,3,None,None]+u*h[...,3]+.016
                along = (d*normal).sum(3)
                reach = np.sqrt(np.maximum(0,r*r-(d*d).sum(3)+along**2))
                fit += normal*(np.maximum(0,reach-along)*np.clip(reach/.044,0,1))[...,None]
        if zone!="hair": mat["outside"] = True
        pieces.append((fit,flat,closed,pin,mat,body))
    for panel,part,points in zip(panels,pieces,solve(pieces,period,wind,repeat)):
        start,end,q,zone,pin,closed,over = panel
        fit,_,_,_,mat,body = part
        if zone.endswith("leg") and covered<.95:
            rest = v[start:end,:3].reshape(fit.shape[1:])
            # Where the trousers run under another layer, constrain them to its lining.
            near = np.inf
            shift = 0
            for d,axis in clearance(points,body):
                shift = np.where((d<near)[...,None],axis*np.maximum(0,d-.011)[...,None],shift)
                near = np.minimum(d,near)
            points -= shift*np.clip((rest[:,:,2:3]-covered+.055)/.055,0,1)
        if zone in previous:
            from scipy.spatial import cKDTree
            a,b = previous[zone]
            d,i = cKDTree(v[a:b,:3]).query(v[start:end,:3])
            inside = p[:,a+i]
            outward = n[:,a+i]
            delta = points.reshape(len(p),-1,3)-inside
            gap = .003+.01*mat.get("thickness",.24)
            lift = np.maximum(0,gap-(delta*outward).sum(2))*(d<.06)
            points += (outward*lift[:,:,None]).reshape(points.shape)
        if body.size: points = finish(points,body,zone,repeat,closed)
        previous[zone] = start,end
        if over>end:
            from scipy.spatial import cKDTree
            own = cKDTree(v[start:end,:3]).query(v[end:over,:3])[1]
            p[:,end:over] += (points.reshape(len(p),-1,3)-p[:,start:end])[:,own]
        p[:,start:end] = points.reshape(len(p),-1,3)
        n[:,start:end] = normals(points,closed).reshape(len(p),-1,3)


def finish(points,body,zone,repeat,closed):
    points = np.ascontiguousarray(points,"f4")
    body = np.ascontiguousarray(body,"f4")
    depth = native().finish_fit(ct.c_void_p(points.ctypes.data),*points.shape[:3],
                                ct.c_void_p(body.ctypes.data),body.shape[1],int(repeat),int(closed))
    if closed: points[:,:,-1] = points[:,:,0]
    if os.getenv("ASHEN_FIT"): print(zone,"worst against capsules",round(depth*1000,3),"mm",file=sys.stderr)
    return points


def clearance(points,body):
    for a,b in zip(body[:,::2].transpose(1,0,2),body[:,1::2].transpose(1,0,2)):
        h = (b-a)[:,None,None]
        d = points-a[:,None,None,:3]
        u = np.clip((d*h[...,:3]).sum(3)/np.maximum(1.e-9,(h[...,:3]**2).sum(3)),0,1)
        axis = d-u[...,None]*h[...,:3]
        r = np.maximum(1.e-9,np.linalg.norm(axis,axis=3))
        yield r-a[:,3,None,None]-u*h[...,3],axis/r[...,None]


def mantle(q):
    """A flared back cut in cm, gathered at the top."""
    from ..sculpt import xyz
    x = np.linspace(-1,1,25)[None,:]
    u = np.linspace(0,1,37)[:,None]
    width = q.get("span",42)+2*q.get("flare",19)*u
    y = q.get("length",98)*u
    r = q.get("folds",1)*np.cos(x*15+u*1.7)*(1+u)
    return xyz(x*width*.5,.48*y+r,-.88*y+u*x*x*4),xyz((x+1)*width*.5,y,0)[:,:,:2]


def worn(made,wear,do,pose,life,duration,wind,t):
    from ..cloth import Fabric, sheet, between
    from ..schema import validate, GARMENT, Problem
    from .people import row, PATTERN
    validate(wear,GARMENT,"wear")
    q = row(wear,PATTERN)
    if "span" not in q: raise Problem("wear","Give the panel a span in cm or try cape")
    key = repr((q,do,pose,life,duration,wind))
    if getattr(made,"dressed",None)!=key:
        bones = made.bones
        p,flat = mantle(q)
        h,w = p.shape[:2]
        n = max(1,int(np.ceil(duration*30)))
        pins = np.full((h,w),.001)
        pins[0] = 1
        body = np.empty((n+1,0,4))
        if bones:
            name = q.get("on",bones.mover.trunk)
            if name not in bones.named: raise Problem("wear.on","Attach the panel to "+", ".join(bones.named))
            i = bones.named[name]
            limb = bones.limbs[i]
            at = bones.start[i]+max(0,len(limb.joints)-2)
            along = limb.joints[-1]-limb.joints[0]
            flat_back = abs(along[1])>abs(along[2])
            home = limb.joints[-1]+np.array([0,not flat_back,flat_back])*limb.radii[-1]
            if flat_back:
                from ..sculpt import rotate
                p = p@rotate(59).T
            pose = pose or made.doc.get("pose",{})
            turns = [bones.standing(s,do,pose,made.living if life is None else life) for s in np.linspace(0,duration,n+1)]
            R,T = map(np.array,zip(*turns))
            ends = []
            for i,l in enumerate(bones.limbs):
                if l.kind in ("finger","lid","eye"): continue
                for j in range(len(l.joints)-1):
                    k = bones.start[i]+j
                    for a in (j,j+1):
                        ends.append(np.column_stack((R[:,k]@l.joints[a]+T[:,k],np.full(n+1,l.radii[a]*l.flat))))
            if ends: body = np.stack(ends,1)
            R,T = R[:,at],T[:,at]
        else:
            R,T = np.tile(np.eye(3),(n+1,1,1)),np.zeros((n+1,3))
            home = [0,0,made.height]
        fit = ((p+np.asarray(q.get("offset",0)))*.01+home)@R[:,None].transpose(0,1,3,2)+T[:,None,None]
        mat = dict(cloth(q),anchor=0)
        points = next(solve([(fit,flat*.01,False,pins,mat,body)],duration,wind,False,-1.e8))
        # The sheet cuts its quads on the opposite diagonal to the tailor.
        if body.size: points = finish(points[:,:,::-1],body,"back",False,False)[:,:,::-1]
        made.panels = np.pad(points.reshape(n+1,-1,3),((1,1),(0,0),(0,0)),mode="edge")
        made.fabric = Fabric(sheet(1,1,w,h)[1],h*w,rounds=1,thickness=mat.get("thickness",.28)*.01)
        made.dressed = key
    at = np.clip(t/duration,0,1)*(len(made.panels)-3)
    return made.fabric.mesh(between(made.panels,1+at),q.get("color","#8e242b"))
