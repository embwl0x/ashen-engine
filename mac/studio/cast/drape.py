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
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .. import clay
from ..sculpt import norm
from .cut import cloth, LEFT, RIGHT, DOWN, UP

HERE = Path(__file__).parent
BUILD = HERE.parents[2]/".build"
SOURCE = (HERE/"fall.h").read_bytes()
KEY = sha256(SOURCE+(HERE/"fall.cpp").read_bytes()).hexdigest()[:16]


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
    return lib


RATE = 4800                                  # steps in a second of cloth


def settle(panels,seams,home,mat,skin,times,wind,repeat,lead=0,floor=0,rest=.4):
    """Let a garment fall on a moving body. panels are grids of points at the first key with the lengths of their threads
    along the rows and between them. seams join two lines of points, each with the side it is open to. home holds the
    places of all points at every key and how firmly they are held there. skin is points and normals at every key, and
    the neighbours of each."""
    points,normals,ring,near = skin
    starts = np.r_[0,np.cumsum([p.shape[0]*p.shape[1] for p,*_ in panels])]
    n,keys = starts[-1],len(home)-lead
    beside = np.full((n,4),-1)
    threads = [[] for _ in range(8)]
    spare = 1/RATE**2
    weight = .16*mat.get("weight",1)
    pitch = []
    for start,(p,weft,warp) in zip(starts,panels):
        h,w = p.shape[:2]
        at = start+np.arange(h*w).reshape(h,w)
        beside[at[:,1:],LEFT],beside[at[:,:-1],RIGHT] = at[:,:-1],at[:,1:]
        beside[at[1:],DOWN],beside[at[:-1],UP] = at[:-1],at[1:]
        pitch += [weft.ravel(),warp.ravel()]
        slant = np.hypot((weft[1:]+weft[:-1])*.5,(warp[:,1:]+warp[:,:-1])*.5)
        soft = 18*(1-.6*mat.get("stretch",.08))*spare/(18*spare+weight*np.median(weft)*np.median(warp))
        for k in (0,1):
            for kind,a,b,l,hold in ((0,at[:,k:-1:2],at[:,k+1::2],weft[:,k::2],1),(2,at[k:-1:2],at[k+1::2],warp[k::2],1),
                                    (4,at[k:-1:2,:-1],at[k+1::2,1:],slant[k::2],soft),(6,at[k:-1:2,1:],at[k+1::2,:-1],slant[k::2],soft)):
                threads[kind+k].append(np.stack((a,b,l,np.full(l.shape,hold)),-1).reshape(-1,4))
    onward = np.tile(np.arange(4),(n,1))
    group = csr_matrix((n,n))
    for a,da,b,db in seams:
        group = group+csr_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
        for a,da,b,db in ((a,da,b,db),(b,db,a,da)):
            beside[a,da],onward[a,da] = beside[b,db^1],db^1
    _,label = connected_components(group,directed=False)
    order = np.argsort(label,kind="stable")
    first = np.r_[True,np.diff(label[order])>0]
    slot = np.arange(n)-np.maximum.accumulate(np.where(first,np.arange(n),0))
    joined = np.full((label.max()+1,4),-1)
    joined[label[order][slot<4],slot[slot<4]] = order[slot<4]
    joined = joined[joined[:,1]>=0]
    beyond = np.where(beside>=0,beside[beside,onward],-1)
    pitch = float(np.mean(np.concatenate(pitch)))
    bend = 2.5e-4*mat.get("stiff",.35)**2+2e-6
    if n*48>=2**31 or home.nbytes>=2**31: raise ValueError("Cloth exceeds a 2 GB buffer. Shorten the shot or split the panel at a seam")
    drag = 1-np.exp(-4/mat.get("weight",1)/RATE)
    load = np.array([[*(np.r_[wind,0]*drag/RATE+[0,0,-9.81*spare]),0],[min(.1,bend*spare/(weight*pitch**4)),.05,12/RATE,drag],
                     [.0025+.01*mat.get("thickness",.14),mat.get("friction",.3),floor,.04*mat.get("stretch",.08)],
                     [n,points.shape[1],min(.01,1.1*pitch),max(.02,2.5*pitch)**2]],"f4")
    # As long as the body takes, but no longer than cloth needs to follow when it hardly moves.
    far = np.linalg.norm(np.diff(points[lead:],axis=0,append=points[lead:lead+1]),axis=2).max(1)
    steps = np.ceil(np.clip(np.minimum(np.diff(times),far/.5),.012,None)*RATE).astype(int)
    # The fourth number is where the end is kept, from one. A loop goes round twice. No two rounds fold alike, so the last
    # part of the second one comes over to how the first came in, which is where the second began.
    loop = repeat and keys>1
    plan = [[k,k+1,RATE//5,0] for k in range(lead)]+[[lead,lead,120,0]]*int(rest*RATE/120)+[[lead,lead,2,1]]
    # Whoever puts something on tugs it into place, so it slips until then.
    plan = [[*q,-1,0,0,0] for q in plan]
    for q in plan[:-1]: q[5] = 1
    over = max(2,round(.4*keys)) if loop else 0
    for lap in range(1+loop):
        for k in range(keys if loop else keys-1):
            late = k-keys+over
            to = (keys+late+2)*(late>=-1) if lap<loop else (k+1)%keys+1
            follow = [(keys+late)*n,(keys+late+1)*n,*(np.array([late,late+1])/over)**4*300] if loop and lap and late>=0 else [-1,0,0,0]
            plan.append([lead+k,lead+(k+1)%keys,steps[k],to,*follow])
    state = np.zeros((3,n,4),"f4")
    state[...,:3] = np.concatenate([p.reshape(-1,3) for p,*_ in panels])
    threads = [np.concatenate(t) for t in threads]
    film = np.zeros((keys+over+1,n,4),"f4")
    data = [np.ascontiguousarray(a,kind) for a,kind in (
        (state,"f4"),(np.stack((beside,beyond),1),"i4"),(np.concatenate(threads),"f4"),(joined,"i4"),(np.concatenate((near,np.full(2*n,-1))),"i4"),
        (np.pad(np.stack((points,normals),2),((0,0),(0,0),(0,0),(0,1))),"f4"),(ring,"i4"),(home,"f4"),(film,"f4"))]
    colours = np.r_[0,np.cumsum([len(t) for t in threads])].astype("i4")
    plan = np.array(plan).astype("i4").reshape(-1,4)
    # The same cut on the same body and move falls the same way, so it falls once.
    name = sha256(KEY.encode())
    for a in (*data[:-1],load,plan): name.update(a)
    folder = clay.held(name.hexdigest()[:20])
    try: return clay.read(folder/"film.npy")
    except (OSError,ValueError,EOFError): pass
    chip = native().drape(SOURCE if sys.platform=="darwin" else None,(ct.c_void_p*9)(*(a.ctypes.data for a in data)),
                          (ct.c_long*9)(*(a.nbytes for a in data)),load.ctypes.data_as(ct.c_void_p),plan.ctypes.data_as(ct.c_void_p),
                          len(plan)//2,colours.ctypes.data_as(ct.c_void_p),8,len(joined))
    film = data[8][:keys,:,:3]
    if not np.isfinite(film).all(): raise ValueError("The cloth came apart. Give it a weight and lengths a body can wear")
    if os.getenv("ASHEN_FIT"):
        long = np.concatenate(threads[:4])
        a,b = long[:,:2].astype(int).T
        off = np.linalg.norm(film[:,a]-film[:,b],axis=2)/long[:,2]-1
        print("Metal" if chip else "CPU",n,"points",plan[::2,2].sum(),"steps, threads off by",np.percentile(off*100,[1,50,99,99.9]).round(2),"percent",file=sys.stderr)
    clay.keep(folder,dict(film=film))
    return film


def beneath(points,normals,near,reach):
    """The surface under a garment: points and normals at every key, and the neighbours of each on the same side."""
    rest,up = near
    k = min(24,len(rest))
    d,i = cKDTree(rest).query(rest,k)
    good = ((up[i]*up[:,None]).sum(2)>.2)&(i!=np.arange(len(rest))[:,None])&(d<reach)
    order = np.argsort(~good,axis=1,kind="stable")[:,:8]
    return points,normals,np.where(np.take_along_axis(good,order,1),np.take_along_axis(i,order,1),-1)


def finer(rest,up,p,n,t):
    """Halve the long edges of a skin on its own curve, so cloth does not feel the corners of the mesh."""
    e = np.unique(np.sort(np.concatenate((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]])),1),axis=0)
    e = e[np.linalg.norm(rest[e[:,0]]-rest[e[:,1]],axis=1)>.018]
    def split(p,n):
        a,b,na,nb = p[...,e[:,0],:],p[...,e[:,1],:],n[...,e[:,0],:],n[...,e[:,1],:]
        mid = (a+b)*.5
        mid = mid+.25*(((a-b)*na).sum(-1,keepdims=True)*na+((b-a)*nb).sum(-1,keepdims=True)*nb)*.75
        return np.concatenate((p,mid),-2),np.concatenate((n,norm(na+nb)),-2)
    return *split(rest,up),*split(p,n)


def dress(b,p,n,v,panels,bones=None,period=1,wind=(0,0),repeat=True,lead=0):
    if not bones:
        # One pose at a time knows no motion. Cloth settles where it is cut and its folds go with the skin.
        parts,cut = panels,panels[0][2]
        ids = np.concatenate([np.arange(a,z) for a,z,*_ in parts])
        if "_hung" not in cut:
            q,m = v[None,:,:3].copy(),v[None,:,3:6].copy()
            # It stays near its place, for a fold that wandered would not find its skin again.
            dress(b,q,m,v,[(*part[:3],np.maximum(part[3],.01),*part[4:]) for part in parts],[b],repeat=False)
            cut["_hung"] = np.einsum("nij,nj->ni",frames(v[None,ids,:3],v[None,ids,3:6],parts)[0],q[0,ids]-v[ids,:3])
        fit = p[:,ids]-v[ids,:3]
        first = 0
        for *_,pin,closed,over in parts:
            here = slice(first,first:=first+pin.size)
            fit[:,here] = gaussian_filter(fit[:,here].reshape(-1,*pin.shape,3),(0,4,4,0),mode="nearest").reshape(len(p),-1,3)
        for _ in range(3):
            for a,_,c,_ in stitched(parts): fit[:,a] = fit[:,c] = (fit[:,a]+fit[:,c])*.5
        fit += v[ids,:3]
        fit += np.einsum("fnij,ni->fnj",frames(fit,n[:,ids],parts),cut["_hung"])
        lie(fit,parts,p,n,v,0)
        return
    keys = len(p)-lead
    times = np.arange(keys+1)*period/keys if repeat else np.arange(keys)*period/max(1,keys-1)
    P,N = np.stack([f.points for f in bones]),np.stack([f.normals for f in bones])
    rest,up,P,N = finer(b.points,b.normals,P,N,b.triangles)
    hard = (v[:,12]==-6)&(v[:,2]<b.joints["calf_l"][2])&(v[:,9]<len(b.joints))
    for start,*_,over in panels: hard[start:over] = False
    if hard.any():
        # A foot is as large as its shoe.
        d,i = cKDTree(v[hard,:3]).query(rest,60)
        away = v[hard,:3][i]-rest[:,None]
        out = (away*up[:,None]).sum(2)
        lift = np.where(d*d-out*out<.012**2,out,0).max(1).clip(0,.05)[:,None]
        d,i = cKDTree(rest).query(rest,8)
        lift = lift[i].mean(1)
        rest,P = rest+lift*up,P+lift*N
    def cover(ids,reach):
        nonlocal rest,up,P,N
        if not len(ids): return
        # What lies on the skin takes its place.
        tree = cKDTree(v[ids,:3])
        d,i = tree.query(rest)
        away = v[ids[i],:3]-rest
        keep = ~((d<reach)&((away*up).sum(1)>-.004)&((v[ids[i],3:6]*up).sum(1)>-.2))
        rest,up = np.concatenate((rest[keep],v[ids,:3])),np.concatenate((up[keep],v[ids,3:6]))
        P,N = np.concatenate((P[:,keep],p[:,ids]),1),np.concatenate((N[:,keep],n[:,ids]),1)
    layers = {}
    for panel in panels: layers.setdefault(panel[2]["_layer"],[]).append(panel)
    for _,parts in sorted(layers.items()):
        ids = np.concatenate([np.arange(a,b) for a,b,*_ in parts])
        q = parts[0][2]
        keep = cKDTree(v[ids,:3]).query(rest)[0]<.14
        skin = beneath(P[:,keep],N[:,keep],(rest[keep],up[keep]),.07)
        d,i = cKDTree(rest[keep]).query(v[ids,:3],8)
        # Start on the side the cloth looks to.
        off = d+.08*((up[keep][i]*v[ids,None,3:6]).sum(2)<0)
        near = i[np.arange(len(ids)),off.argmin(1)]
        pin = np.concatenate([part[3].ravel() for part in parts])
        home = np.concatenate((p[:,ids],np.broadcast_to(pin[None,:,None],(len(p),len(ids),1))),2).astype("f4")
        grids = [(p[0,a:b].reshape(*part[3].shape,3),part[2]["_weft"],part[2]["_warp"]) for part in parts for a,b in [part[:2]]]
        film = settle(grids,stitched(parts),home,cloth(q),(*skin,near),times,wind,repeat,lead)
        lie(film,parts,p,n,v,lead)
        cover(ids[::3],.05)


def stitched(parts):
    """The seams of a garment, counted over its pieces laid end to end."""
    starts = np.array([a for a,*_ in parts])
    shift = np.cumsum([0]+[part[3].size for part in parts])[:-1]-starts
    def at(line): return line+shift[np.searchsorted(starts,line,side="right")-1]
    return [(at(a),da,at(b),db) for part in parts for a,da,b,db in part[2]["_seams"]]


def frames(p,n,parts):
    """Along the rows, across them and out of the cloth, at every point."""
    x,up = np.empty((2,*n.shape),"f4")
    first = 0
    for *_,pin,closed,over in parts:
        here = slice(first,first:=first+pin.size)
        grid = p[:,here].reshape(-1,*pin.shape,3)
        x[:,here] = (dx:=np.gradient(grid,axis=2)).reshape(len(p),-1,3)
        normal = np.cross(dx,np.gradient(grid,axis=1)).reshape(len(p),-1,3)
        up[:,here] = normal if (normal*n[:,here]).sum()>0 else -normal
    up = norm(up)
    for a,_,b,_ in stitched(parts): up[:,a] = up[:,b] = norm(up[:,a]+up[:,b])
    x = norm(x-(x*up).sum(-1,keepdims=True)*up)
    return np.stack((x,np.cross(up,x),up),-2)


def lie(film,parts,p,n,v,lead):
    """Write what a garment settled to, with its normals, and carry collars, hems and buttons along with it."""
    p,n = p[lead:],n[lead:]
    ids = np.concatenate([np.arange(a,b) for a,b,*_ in parts])
    p[:,ids] = film
    F = frames(film,n[:,ids],parts)
    n[:,ids] = F[:,:,2]
    trim = np.concatenate([np.arange(b,over) for _,b,*_,over in parts])
    if not len(trim): return
    # Each stitch keeps its place in the frame of the cloth around it.
    rest = v[ids,:3]
    F0 = frames(rest[None],v[None,ids,3:6],parts)[0]
    d,i = cKDTree(rest).query(v[trim,:3],24)
    weights = 1/(d*d+d[:,:1]**2+1.e-7)**2
    weights = (weights/weights.sum(1,keepdims=True))[None,:,:,None]
    local = np.einsum("nkij,nkj->nki",F0[i],v[trim,None,:3]-rest[i])
    p[:,trim] = ((film[:,i]+np.einsum("fnkij,nki->fnkj",F[:,i],local))*weights).sum(2)
    n[:,trim] = np.einsum("fnij,ni->fnj",F[:,i[:,0]],np.einsum("nij,nj->ni",F0[i[:,0]],v[trim,3:6]))


def mantle(q):
    """A flared back cut in cm, gathered at the top."""
    from ..sculpt import xyz
    x = np.linspace(-1,1,65)[None,:]
    u = np.linspace(0,1,97)[:,None]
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
        pins = np.zeros((h,w))
        pins[0] = 1
        skin = np.zeros((2,n+1,1,3))-9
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
            a = np.linspace(0,2*np.pi,9)[:-1]
            points,normals = [],[]
            for i,l in enumerate(bones.limbs):
                if l.kind in ("finger","lid","eye"): continue
                for j in range(len(l.joints)-1):
                    # A limb as rings of skin, close enough for the cloth to slide along.
                    line = l.joints[j+1]-l.joints[j]
                    x = norm(np.cross(line,[.31,.87,.42]))
                    out = np.cos(a)[:,None]*x+np.sin(a)[:,None]*np.cross(norm(line),x)
                    u = np.linspace(0,1,max(2,int(np.linalg.norm(line)/.04)))[:,None,None]
                    r = l.flat*(l.radii[j]+(l.radii[j+1]-l.radii[j])*u)
                    k = bones.start[i]+j
                    turn = R[:,k].transpose(0,2,1)
                    points.append((l.joints[j]+line*u+r*out).reshape(-1,3)@turn+T[:,k,None])
                    normals.append(np.broadcast_to(out,(len(u),8,3)).reshape(-1,3)@turn)
            if points: skin = np.concatenate(points,1),np.concatenate(normals,1)
            R,T = R[:,at],T[:,at]
        else:
            R,T = np.tile(np.eye(3),(n+1,1,1)),np.zeros((n+1,3))
            home = [0,0,made.height]
        fit = ((p+np.asarray(q.get("offset",0)))*.01+home)@R[:,None].transpose(0,1,3,2)+T[:,None,None]
        mat = cloth(q)
        weft,warp = (np.linalg.norm(np.diff(flat,axis=k),axis=2)*.01 for k in (1,0))
        points,normals = skin
        home = np.dstack((fit.reshape(n+1,-1,3),np.broadcast_to(pins.ravel(),(n+1,h*w))))
        near = cKDTree(points[0]).query(home[0,:,:3])[1]
        points = settle([(fit[0],weft,warp)],[],home,mat,(*beneath(points,normals,(points[0],normals[0]),.1),near),np.linspace(0,duration,n+1),wind,False,floor=-1.e8)
        made.panels = np.pad(points.reshape(n+1,-1,3),((1,1),(0,0),(0,0)),mode="edge")
        made.fabric = Fabric(sheet(1,1,w,h)[1],h*w,rounds=1,thickness=mat.get("thickness",.28)*.01)
        made.dressed = key
    at = np.clip(t/duration,0,1)*(len(made.panels)-3)
    return made.fabric.mesh(between(made.panels,1+at),q.get("color","#8e242b"))
