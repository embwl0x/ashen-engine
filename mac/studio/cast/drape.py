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
from scipy.ndimage import gaussian_filter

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
    strength = .22-.12*mat.get("stretch",.08)
    bend = .004+.034*mat.get("stiff",.35)**2+.006*mat.get("weight",1)
    links = []
    for dy,dx,k in ((1,0,strength),(0,1,strength),(1,1,.065),(1,-1,.065),(2,0,.032),(0,2,.032)):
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


def buckle(p,q,mat,pin,axis,wind):
    # Compare the posed threads with the flat cut. Shortened warp rises across the
    # grain, spare width hangs along it. A sinusoid takes up pi² (height / pitch)².
    a = q["_angle"]
    x,y = q["_flat"].transpose(2,0,1)
    stiff,weight = mat.get("stiff",.35),mat.get("weight",1)
    pitch = .046+.063*stiff+.056*mat.get("thickness",.14)/weight**.25
    give = (1-mat.get("stretch",.08)*.78)*(1-stiff**4)*q.get("folds",1)
    step = np.gradient(y,axis=0)
    length = np.linalg.norm(np.gradient(p,axis=1),axis=3)
    across = np.linalg.norm(np.gradient(p,axis=2),axis=3)
    slack = 1-length/np.maximum(.0001,step)
    width = 1-across.mean(2,keepdims=True)/np.maximum(.0001,np.gradient(x,axis=1))
    down = np.linspace(1,0,len(y))[:,None]
    def strain(u):
        return np.sqrt(np.clip(gaussian_filter(u,(0,1,1),mode="nearest"),0,.33)*max(0,give))
    # Follow the bias from the supports. Keep phase in the cloth as it moves.
    v = y.mean(1)[:,None]*(2*np.pi/pitch)
    wave = v+3.4*np.sin(2*a+.18*v)+1.9*np.cos(3*a-.12*v)+.73*np.sin(a*5+.32*v)
    pleats = q.get("pleats",max(3,round(x[:,-1].mean()/(1.26*pitch))))
    across = pleats*a+.9*np.sin(3*a+.09*v)
    free = min(1,q.get("flare",0)/10)*down**2
    h = pitch/np.pi*(strain(slack)*(1-free*.89)*(.73*np.sin(wave)+.33*np.sin(1.6*v+4*np.cos(a+.24*v)))+
                     strain(width)*(.43+2.5*free)*np.cos(across))
    h *= (1-pin*(1-.86*free))*(.85+.33*np.cos(a*3+.21*v))
    if q.get("_cuff"):
        # Tension on the outside of the bend takes thread up from the wrist.
        pull = np.maximum(0,length-step).sum(1).mean(1)
        p += norm(np.gradient(p,axis=1))*(np.minimum(.025,pull)[:,None,None]*down**3)[...,None]
    # The moving air pulls most on the free edge.
    p[...,:2] += (down**4*(.003+.002*q.get("flare",0)))[...,None]*np.tanh(np.asarray(wind)/weight)
    return p+axis*h[...,None]


def dress(p,n,v,panels,bones=None,period=1,wind=(0,0),repeat=True):
    from scipy.spatial import cKDTree
    previous = []
    for start,end,q,pin,closed,over in sorted(panels,key=lambda part:part[2]["_layer"]):
        mat = cloth(q)
        shape = (len(p),*pin.shape,3)
        rest = v[start:end,:3]
        skin = p[:,start:end]
        fit = rest.reshape(shape[1:])+gaussian_filter((skin-rest).reshape(shape),(0,1.3,1.3,0),mode="nearest")
        axis = norm(n[:,start:end]).reshape(shape)
        if q.get("_cuff"): fit = gaussian_filter(fit,(0,.67,.46,0),mode="nearest")
        if "_skirt" in q:
            # A skirt bridges the legs. Let the leading thigh carry the front
            # while the back hangs from the seat instead of wrapping underneath.
            below = q["_skirt"][None,:,None,None]
            sway = fit-rest.reshape(shape[1:])
            broad = gaussian_filter(sway,(0,1,shape[2]*.11,0),mode=("nearest","nearest","wrap","nearest"))
            fit += below*(broad-sway)*.76
        for edge,src,weights in q["_stitch"]:
            fit.reshape(len(p),-1,3)[:,edge] = (p[:,src]*weights[None,:,:,None]).sum(2)
            pin.ravel()[edge] = 1
        if "_angle" in q:
            points = buckle(fit,q,mat,pin,axis,wind)
        elif bones:
            mat.update(bias=True,anchor=0)
            gap = .003+.01*mat.get("thickness",.22)
            space = np.array([f.distance(x) for f,x in zip(bones,fit.reshape(len(p),-1,3))]).reshape(shape[:-1])
            mat["plane"] = np.concatenate((axis,((axis*fit).sum(3)-np.clip(space-gap,-.008,.08))[...,None]),3)
            points = solve(fit,q["_flat"],closed,pin,mat,np.empty((len(p),0,4)),period,wind,repeat)
        else: points = fit
        if closed: points[:,:,0] = points[:,:,-1] = .5*(points[:,:,0]+points[:,:,-1])
        out = points.reshape(skin.shape)
        if layers:=[ids for layer,ids in previous if layer<q["_layer"]]:
            ids = np.concatenate(layers)
            d,i = cKDTree(v[ids,:3]).query(rest,k=6)
            if press:=q.get("press"):
                contact = cKDTree(rest).query(v[ids,:3])[0]
                p[:,ids] -= n[:,ids]*(.01*press*np.maximum(0,1-contact/.055))[:,None]
            direction = axis.reshape(skin.shape)
            gap = .01+.01*mat.get("thickness",.14)+.003*mat.get("lining",0)
            lift = ((p[:,ids[i]]-out[:,:,None])*direction[:,:,None]).sum(3).max(2)+gap
            out += direction*(np.clip(lift,0,.07)*np.clip((.115-d[:,0])/.04,0,1))[...,None]
        previous.append((q["_layer"],np.arange(start,end)))
        for edge,src,weights in q["_stitch"]: out[:,edge] = (p[:,src]*weights[None,:,:,None]).sum(2)
        if over>end:
            d,i = cKDTree(rest).query(v[end:over,:3],k=4)
            weights = 1/(d*d+1.e-8)
            weights /= weights.sum(1,keepdims=True)
            p[:,end:over] = v[end:over,:3]+((out-rest)[:,i]*weights[None,:,:,None]).sum(2)
        skin[:] = out
        normal = normals(points,closed)
        if (normal*axis).sum()<0: normal *= -1
        n[:,start:end] = norm(normal+.48*(normal-gaussian_filter(normal,(0,1,1,0)))+.19*axis).reshape(skin.shape)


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
