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


def seams(pattern,closed,mat):
    """Two neighbours along each thread, diagonals for shear, second neighbours for bending."""
    h,w = pattern.shape[:2]
    y,x = np.indices((h,w))
    strength = .18-.12*mat.get("stretch",.08)
    bend = .003+.032*mat.get("stiff",.35)**2+.008*mat.get("lining",0)
    links = []
    for dy,dx,k in ((1,0,strength),(0,1,strength),(1,1,.077),(1,-1,.077),(2,0,.037),(0,2,.037)):
        j,i = y+dy,x+dx
        take = (j<h)&(closed|((i>=0)&(i<w)))
        a,b = (y*w+x)[take],(j*w+i%w)[take]
        d = pattern[j[take],i[take]%w]-pattern[take]
        if pattern.shape[2]==2 and not mat.get("bias"):
            # The tailored pieces meet along darts. Measure along the grain on either side.
            d[:,1] = pattern[j[take],x[take],1]-pattern[take][:,1]
            d[:,0] = dx*(pattern[y[take],-1,0]+pattern[j[take],-1,0])/(2*(w-1))
        # Opposite pulls straighten a bent thread. Leave its free end alone.
        length = np.linalg.norm(d,axis=1)
        for l,r in ((a,b),(b,a)):
            inside = (l//w>0)&(l//w<h-1) if dy else closed|((l%w>0)&(l%w<w-1))
            straight = bend*inside*(abs(dx)+dy==1)
            links.append(np.column_stack((l,r,length,np.full(len(l),k),straight)))
    # A thread cannot stretch farther than its full length from the pin.
    if "anchor" in mat:
        row = mat["anchor"]
        take = y!=row
        a = (y*w+x)[take]
        length = np.abs(pattern[:,:,1]-pattern[row,:,1])[take]*1.06
        links.append(np.column_stack((a,row*w+a%w,length,np.full(len(a),-.8),np.zeros(len(a)))))
    links = np.vstack(links)
    return links[links[:,0].argsort()]


def solve(p,pattern,closed,pin,mat,body,seconds,wind,repeat=True,floor=0):
    frames = len(p)
    dt = seconds/(frames if repeat else frames-1)
    if repeat: dt = min(dt,.105)
    air = np.zeros((frames,4),"f4")
    air[:,:2] = np.asarray(wind)*1.75
    air[:,2:] = -9.81,dt
    if not repeat:
        t = np.arange(frames)*dt
        air[:,:2] *= (1+.23*np.sin(t*7))[:,None]
        air[:,2] += np.linalg.norm(wind)*(.62*np.sin(9*t)+.26*np.sin(15*t))
    if closed: p,pattern,pin = p[:,:,:-1],pattern[:,:-1],pin[:,:-1]
    n = pin.size
    if frames*n*32>=2**31 or n*13>=2**24 or body.nbytes>=2**31:
        raise ValueError("Cloth buffer too large. Shorten the shot or split the panel at a seam")
    links = seams(pattern,closed,mat)
    offsets = np.searchsorted(links[:,0],np.arange(n+1))
    gap = .002+.01*mat.get("thickness",.2)+.003*mat.get("lining",0)
    cut = np.column_stack((pin.ravel(),offsets[:-1],offsets[1:],np.full(n,-gap if mat.get("outside") else gap)))
    target = np.zeros((2*frames,n,4),"f4")
    target[:frames,:,:3] = p.reshape(frames,n,3)
    if "plane" in mat:
        plane = mat["plane"]
        target[frames:] = (plane[:,:,:-1] if closed else plane).reshape(frames,n,4)
    air[:,:2] /= mat.get("weight",1)
    params = [[n,frames,max(1,int(np.ceil(dt*80))),repeat],[floor,0,body.shape[1],0],[0,n,0,body.shape[1]]]
    film = np.empty_like(target[:frames])
    data = [np.ascontiguousarray(q,"f4") for q in (np.empty((3,n,4),"f4"),cut,links[:,1:],body,target,film,params,air)]
    gpu = native().drape(SOURCE,1,(ct.c_void_p*8)(*(q.ctypes.data for q in data)),(ct.c_int*8)(*(q.nbytes for q in data)))
    if os.getenv("ASHEN_FIT"): print("Metal" if gpu else "CPU",n,"points",file=sys.stderr)
    q = film[:,:,:3].reshape(p.shape)
    return np.concatenate((q,q[:,:,:1]),2) if closed else q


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
        key.update(str((a,end,cloth(q),zone,closed,b,q.get("press"))).encode())
        key.update(pin.tobytes())
        if "panels" in q: key.update(n[:,a:end].tobytes())
        for k in ("_flat","_space"):
            if k in q: key.update(q[k].tobytes())
        for stitch in q.get("_stitch",[]):
            for data in stitch: key.update(data.tobytes())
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
    from scipy.spatial import cKDTree
    previous = {}
    for start,end,q,zone,pin,closed,over in sorted(panels,key=lambda part:not part[3].endswith("leg")):
        mat = cloth(q)
        shape = (len(p),*pin.shape,3)
        fit = p[:,start:end].reshape(shape)
        rest = v[start:end,:3].reshape(shape[1:])
        flat = q.get("_flat",rest)
        for edge,src,weights in q.get("_stitch",[]):
            fit.reshape(len(p),-1,3)[:,edge] = (p[:,src]*weights[None,:,:,None]).sum(2)
            pin.ravel()[edge] = 1
        if "_space" in q:
            axis = normals(fit,closed)
            mat["plane"] = np.concatenate((axis,((axis*fit).sum(3)-q["_space"])[...,None]),3)
        if "panels" in q:
            mat.update(bias=True,anchor=0)
            # A free panel can wrap all the way round. Keep it on its side of the body.
            axis = norm(n[:,start:end].reshape(shape))
            mat["plane"] = np.concatenate((axis,((axis*fit).sum(3)-.009)[...,None]),3)
        if "span" in q: mat["anchor"] = 0
        if zone.endswith(("arm","leg")): mat["anchor"] = len(pin)-1
        body = bones.get(zone,np.empty((len(p),0,4)))
        if zone=="body" and "panels" not in q and rest[0,0,2]<.88:
            mat["anchor"] = np.argmin(abs(rest[:,0,2]-.96))
            # Start on the outside even if a stride already crosses the flat hem at frame zero.
            # Slide over each leg along the outward direction of the fitting.
            fit = fit.copy()
            normal = norm(fit-fit.mean(2,keepdims=True))
            normal[...,2] = 0
            for a,b in zip(body[:,::2].transpose(1,0,2),body[:,1::2].transpose(1,0,2)):
                h = (b-a)[:,None,None]
                d = fit-a[:,None,None,:3]
                u = np.clip((d*h[...,:3]).sum(3)/np.maximum(1.e-9,(h[...,:3]**2).sum(3)),0,1)
                d -= h[...,:3]*u[...,None]
                r = a[:,3,None,None]+u*h[...,3]+.016
                along = (d*normal).sum(3)
                reach = np.sqrt(np.maximum(0,r*r-(d*d).sum(3)+along**2))
                fit += normal*(np.maximum(0,reach-along)*np.clip(reach/.044,0,1))[...,None]
        mat["outside"] = True
        if zone.endswith("leg"):
            waist = start+np.flatnonzero(rest[:,:,2]>.76)
            if len(waist): previous.setdefault("body",[]).append((id(q),waist))
        if layers:=[ids for owner,ids in previous.get(zone,[]) if owner!=id(q.get("panels",q))]:
            ids = np.concatenate(layers)
            tree = cKDTree(v[ids,:3])
            d,i = tree.query(v[start:end,:3])
            inside,axis = p[:,ids[i]],n[:,ids[i]]
            if "panels" in q:
                if press:=q.get("press"):
                    # The strap bears on the outermost cloth beneath its footprint.
                    contact = cKDTree(rest.reshape(-1,3)).query(v[ids,:3])[0]
                    p[:,ids] -= n[:,ids]*(.01*press*np.maximum(0,1-contact/.055))[:,None]
                    inside = p[:,ids[i]]
                    # Lay the band tangent to the sewn surface and move it with that surface.
                    axis = n[:,ids[i]]
                    delta = fit.reshape(len(p),-1,3)-inside
                    fit = (inside+delta-axis*((delta*axis).sum(2,keepdims=True)-.013)).reshape(shape)
                    pin = np.maximum(pin,.46)
                else:
                    # A nearby valley in the shirt does not clear the crest beside it.
                    axis = norm(n[:,start:end])
                    for k in ids[tree.query(v[start:end,:3],k=6)[1]].T:
                        inside += axis*np.maximum(0,((p[:,k]-inside)*axis).sum(2,keepdims=True))
            elif zone=="body":
                axis = normals(fit,closed).reshape(len(p),-1,3)
            gap = .008+.01*mat.get("thickness",.24)
            plane = np.concatenate((axis,((inside*axis).sum(2)+gap)[...,None]),2).reshape((*shape[:-1],4))
            mat["plane"] = np.where((d<.052).reshape(*pin.shape,1),plane,mat.get("plane",0))
        points = solve(fit,flat,closed,pin,mat,body,period,wind,repeat)
        if body.size: points = finish(points,body,zone,repeat,closed)
        previous.setdefault(zone,[]).append((id(q.get("panels",q)),np.arange(start,end)))
        for edge,src,weights in q.get("_stitch",[]):
            points.reshape(len(p),-1,3)[:,edge] = fit.reshape(len(p),-1,3)[:,edge]
        if over>end:
            d,i = cKDTree(v[start:end,:3]).query(v[end:over,:3],k=4)
            weights = 1/(d*d+1.e-8)
            weights /= weights.sum(1,keepdims=True)
            delta = points.reshape(len(p),-1,3)-p[:,start:end]
            p[:,end:over] += (delta[:,i]*weights[None,:,:,None]).sum(2)
        p[:,start:end] = points.reshape(len(p),-1,3)
        # Preserve the short changes of slope where the cloth buckled between stitches.
        normal = normals(points,closed)
        if "panels" in q and (normal*n[:,start:end].reshape(shape)).sum()<0: normal *= -1
        if len(pin[0])>16:
            blur = (np.roll(normal,1,1)+np.roll(normal,-1,1))*.5
            normal[:,1:-1] = norm(1.55*normal[:,1:-1]-.55*blur[:,1:-1])
        n[:,start:end] = normal.reshape(len(p),-1,3)


def finish(points,body,zone,repeat,closed):
    points = np.ascontiguousarray(points,"f4")
    body = np.ascontiguousarray(body,"f4")
    depth = native().finish_fit(ct.c_void_p(points.ctypes.data),*points.shape[:3],
                                ct.c_void_p(body.ctypes.data),body.shape[1],int(repeat),int(closed))
    if closed: points[:,:,-1] = points[:,:,0]
    if os.getenv("ASHEN_FIT"): print(zone,"worst against capsules",round(depth*1000,3),"mm",file=sys.stderr)
    return points


def mantle(q):
    """A flared back cut in cm, gathered at the top."""
    from ..sculpt import xyz
    x = np.linspace(-1,1,25)[None,:]
    u = np.linspace(0,1,37)[:,None]
    width = q.get("span",42)+2*q.get("flare",19)*u
    y = q.get("length",98)*u
    return xyz(x*width*.5,.32*y,-.94*y),xyz((x+1)*width*.5*(1+.09*q.get("folds",1)),y,0)[:,:,:2]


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
        points = solve(fit,flat*.01,False,pins,mat,body,duration,wind,False,-1.e8)
        # The sheet cuts its quads on the opposite diagonal to the tailor.
        if body.size: points = finish(points[:,:,::-1],body,"back",False,False)[:,:,::-1]
        made.panels = np.pad(points.reshape(n+1,-1,3),((1,1),(0,0),(0,0)),mode="edge")
        made.fabric = Fabric(sheet(1,1,w,h)[1],h*w,rounds=1,thickness=mat.get("thickness",.28)*.01)
        made.dressed = key
    at = np.clip(t/duration,0,1)*(len(made.panels)-3)
    return made.fabric.mesh(between(made.panels,1+at),q.get("color","#8e242b"))
