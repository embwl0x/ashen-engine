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
from scipy.ndimage import gaussian_filter, zoom

from ..sculpt import norm
from ..shared import whole, trim
from .cut import cloth

HERE = Path(__file__).parent
BUILD = HERE.parents[2]/".build"
SOURCE = (HERE/"fall.h").read_bytes()
KEY = sha256(SOURCE+(HERE/"fall.cpp").read_bytes()).hexdigest()[:16]
CUT = sha256(Path(__file__).read_bytes()+KEY.encode()).digest()


@cache
def kept():
    # Trim once on opening the wardrobe, not after every cut in a street.
    import shutil
    path = BUILD/"folds"
    path.mkdir(parents=True,exist_ok=True)
    trim(path,shutil.disk_usage(path).free//8)
    return path


@cache
def native():
    lib = BUILD/f"fall-{sys.platform}-{KEY}.so"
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


def solve(p,flat,pin,mat,plane,wind,repeat,closed=False,floor=0):
    """Relax the long waves before adding the threads that can carry short ones."""
    f,h,w = p.shape[:3]
    if f*h*w*16>=2**31 or h*w*48>=2**31:
        raise ValueError("Cloth exceeds a 2 GB buffer. Shorten the shot or split the panel at a seam")
    weight,stretch = mat.get("weight",1),mat.get("stretch",.08)
    force = np.r_[np.asarray(wind)*1.65/weight,-9.81]
    offset = 0
    for stride,passes in ((4,96),(2,54),(1,32)):
        y,x = [np.rint(np.linspace(0,k-1,max(4,round((k-1)/stride)+1))).astype(int) for k in (h,w)]
        a,b = len(y),len(x)
        home = p[:,y[:,None],x]
        if stride<4:
            offset = gaussian_filter(zoom(offset,(1,a/offset.shape[1],b/offset.shape[2],1),order=1),(0,.72,.72,0))
        pins = pin[y[:,None],x]
        fit = np.empty((f,a,b,4),"f4")
        fit[...,:3],fit[...,3] = home+offset*(1-pins[...,None]),pins
        # Measure between neighbouring threads on the table. Keep warp length
        # independent of the width of a tapered piece.
        pattern = flat[y[:,None],x]
        l = np.empty((a,b,8),"f4")
        for i,(dy,dx) in enumerate(((0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1))):
            if i<4: l[...,i] = abs(np.roll(pattern[...,abs(dy)],-dy-dx,axis=abs(dx))-pattern[...,abs(dy)])
            else:
                u,v = l[...,int(dx>0)],l[...,2+int(dy>0)]
                l[...,i] = .5*np.hypot(u+np.roll(u,-dy,0),v+np.roll(v,-dx,1))
            if closed:
                if dx<0: l[:,0,i] = l[:,-1,i]
                if dx>0: l[:,-1,i] = l[:,0,i]
        bend = (.005+.065*mat.get("stiff",.35)**2)/stride
        load = [[b,a,closed,.8 if stride==4 else .43],[*(force*stride**2*2.8e-7),floor],
                [.24-.11*stretch,.056,bend,mat.get("friction",.48)],[passes,0,0,0]]
        film = np.empty_like(fit)
        data = [np.ascontiguousarray(q,"f4") for q in (np.empty((3,a,b,4),"f4"),l,fit,plane[:,y[:,None],x],load,film)]
        gpu = native().drape(SOURCE if sys.platform=="darwin" else None,1+int(repeat and f>1),
                    (ct.c_void_p*6)(*(q.ctypes.data for q in data)),(ct.c_int*6)(*(q.nbytes for q in data)))
        offset = film[...,:3]-home
    if os.getenv("ASHEN_FIT"): print("Metal" if gpu else "CPU",h*w,"points",file=sys.stderr)
    return film[...,:3]


def dress(p,n,v,panels,bones=None,period=1,wind=(0,0),repeat=True):
    from scipy.spatial import cKDTree
    previous = []
    for start,end,q,pin,closed,over in sorted(panels,key=lambda part:part[2]["_layer"]):
        mat = cloth(q)
        shape = (len(p),*pin.shape,3)
        rest = v[start:end,:3]
        skin = p[:,start:end]
        fit = rest.reshape(shape[1:])+gaussian_filter((skin-rest).reshape(shape),(0,2.5,2,0),mode=("nearest","nearest","wrap" if closed else "nearest","nearest"))
        for edge,src,weights in q["_stitch"]:
            fit.reshape(skin.shape)[:,edge] = (p[:,src]*weights[None,:,:,None]).sum(2)
            pin.ravel()[edge] = 1
        if closed: fit[:,:,0] = fit[:,:,-1] = .5*(fit[:,:,0]+fit[:,:,-1])
        plane = np.zeros((*skin.shape[:2],4),"f4")
        gap = .003+.01*mat.get("thickness",.14)+.003*mat.get("lining",0)
        if bones:
            # Restrict correspondence to the skin the pattern wraps. The arm
            # beside the chest is often closer than the ribs underneath it.
            near = -1-v[start:end,9].astype(int)
            for i,f in enumerate(bones):
                at = fit[i].reshape(-1,3)
                j = near if near.min()>=0 else f.tree.query(at)[1]
                normal = f.normals[j]
                space = ((at-f.points[j])*normal).sum(1)
                plane[i,:,:3] = normal
                plane[i,:,3] = (at*normal).sum(1)+gap-np.maximum(-.008,space)
                plane[i,(normal*n[i,start:end]).sum(1)<.1] = 0
        if layers:=[ids for layer,ids in previous if layer<q["_layer"]]:
            ids = np.concatenate(layers)
            d,i = cKDTree(v[ids,:3]).query(rest)
            if press:=q.get("press"):
                contact = cKDTree(rest).query(v[ids,:3])[0]
                p[:,ids] -= n[:,ids]*(.01*press*np.maximum(0,1-contact/.055))[:,None]
            use = d<.079
            normal = norm(n[:,start:end][:,use])
            plane[:,use,:3] = normal
            at = fit.reshape(skin.shape)[:,use]
            lift = ((p[:,ids[i[use]]]-at)*normal).sum(2)
            plane[:,use,3] = (at*normal).sum(2)+np.minimum(.04,lift)+gap+.002
        if closed:
            contact = plane.reshape(*shape[:-1],4)
            contact[:,:,0] = contact[:,:,-1] = .5*(contact[:,:,0]+contact[:,:,-1])
        previous.append((q["_layer"],np.arange(start,end)))
        key = sha256(CUT+repr((mat,list(wind),repeat,closed,shape)).encode())
        for data in (fit,plane,pin,q["_flat"]): key.update(np.ascontiguousarray(data))
        path = kept()/(key.hexdigest()[:24]+".npy")
        try: points = np.load(path,mmap_mode="r")
        except (OSError,ValueError,EOFError):
            points = solve(fit,q["_flat"],pin,mat,plane.reshape(*shape[:-1],4),wind,repeat,closed)
            if bones:
                with whole(path) as tmp: np.save(tmp,points)
        skin[:] = points.reshape(skin.shape)
        if over>end:
            d,i = cKDTree(rest).query(v[end:over,:3],k=4)
            weights = 1/(d*d+1.e-8)
            weights /= weights.sum(1,keepdims=True)
            p[:,end:over] = v[end:over,:3]+((skin-rest)[:,i]*weights[None,:,:,None]).sum(2)
        d = np.gradient(points,axis=2)
        if closed: d[:,:,0] = d[:,:,-1] = points[:,:,1]-points[:,:,-2]
        normal = norm(np.cross(d,np.gradient(points,axis=1))).reshape(skin.shape)
        n[:,start:end] = normal if (normal*n[:,start:end]).sum()>0 else -normal


def finish(points,body):
    points = np.ascontiguousarray(points,"f4")
    body = np.ascontiguousarray(body,"f4")
    depth = native().finish_fit(ct.c_void_p(points.ctypes.data),*points.shape[:3],
                                ct.c_void_p(body.ctypes.data),body.shape[1],0,0)
    if os.getenv("ASHEN_FIT"): print("back worst against capsules",round(depth*1000,3),"mm",file=sys.stderr)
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
        mat = cloth(q)
        points = solve(fit,flat*.01,pins,mat,np.zeros((*fit.shape[:-1],4)),wind,False,floor=-1.e8)
        # The sheet cuts its quads on the opposite diagonal to the tailor.
        if body.size: points = finish(points[:,:,::-1],body)[:,:,::-1]
        made.panels = np.pad(points.reshape(n+1,-1,3),((1,1),(0,0),(0,0)),mode="edge")
        made.fabric = Fabric(sheet(1,1,w,h)[1],h*w,rounds=1,thickness=mat.get("thickness",.28)*.01)
        made.dressed = key
    at = np.clip(t/duration,0,1)*(len(made.panels)-3)
    return made.fabric.mesh(between(made.panels,1+at),q.get("color","#8e242b"))
