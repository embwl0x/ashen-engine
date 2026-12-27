"""Lay out flat gores, stitch their common edges and keep the motion of each cut."""
import ctypes as ct
from functools import cache, partial
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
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
KEYS,LONG,OVER = 30,120,12                   # keys in a second, in one stretch of a long move, and while one stretch comes over to the next


def settle(panels,seams,home,mat,skin,times,wind,repeat=False,lead=0,floor=0,rest=.4,going=None,start=None,onto=None):
    """Let a garment fall on a moving body. panels are grids of points at the first key with the lengths of their threads
    along the rows and between them, and how many times stiffer each point is than the cloth alone. seams join two lines of points, each with the side it is open to. home holds the
    places of all points at every key and how firmly they are held there. skin is points and normals at every key, the
    neighbours of each, and which ones each stitch starts on: one of what it is worn on, of the head and of what
    lies under that, or none. going is where the place all is measured from stands at every key, so somebody may go far.
    Gives the points at every key and the state they were left in, from which another call can start. The last keys come
    over to those of onto."""
    points,normals,ring,near = skin
    starts = np.r_[0,np.cumsum([p.shape[0]*p.shape[1] for p,*_ in panels])]
    n,keys = starts[-1],len(home)-lead
    beside = np.full((n,4),-1)
    threads = [[] for _ in range(8)]
    spare = 1/RATE**2
    weight = .16*mat.get("weight",1)
    pitch = []
    for begin,(p,weft,warp,_) in zip(starts,panels):
        h,w = p.shape[:2]
        at = begin+np.arange(h*w).reshape(h,w)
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
    load = np.array([[0]*4,[min(.1,bend*spare/(weight*pitch**4)),.05,12/RATE,drag],
                     [.0025+.01*mat.get("thickness",.14),mat.get("friction",.3),floor,.04*mat.get("stretch",.08)],
                     [n,points.shape[1],min(.01,1.1*pitch),max(.02,2.5*pitch)**2]],"f4")
    # As long as the body takes, but no longer than cloth needs to follow when it hardly moves.
    far = np.linalg.norm(np.diff(points[lead:],axis=0,append=points[lead:lead+1]),axis=2).max(1)
    steps = np.ceil(np.clip(np.minimum(np.diff(times),far/.5),.012,None)*RATE).astype(int)
    # The fourth number is where the end is kept, from one. A loop goes round twice. No two rounds fold alike, so the last
    # part of the second one comes over to how the first came in, which is where the second began.
    loop = repeat and keys>1
    # Whoever puts something on tugs it into place, so it slips until then.
    plan = [] if start else [[k,k+1,RATE//5,0,-1,1,0,0] for k in range(lead)]+[[lead,lead,120,0,-1,1,0,0]]*int(rest*RATE/120)+[[lead,lead,2,1,-1,0,0,0]]
    still = len(plan)
    over = max(2,round(.4*keys)) if loop else len(onto)-1 if onto is not None else 0
    for lap in range(1+loop):
        for k in range(keys if loop else keys-1):
            late = k-keys+over+(not loop)
            to = (keys+late+2)*(late>=-1) if loop and not lap else (k+1)%keys+1
            follow = [(keys+late)*n,(keys+late+1)*n,*(np.array([late,late+1])/over)**4*300] if over and lap==loop and late>=0 else [-1,0,0,0]
            plan.append([lead+k,lead+(k+1)%keys,steps[k],to,*follow])
    plan = np.array(plan).astype("i4").reshape(-1,8)
    # In a place that moves along, air comes towards whoever goes, and a change of pace throws what does not hold on.
    go = np.zeros((len(plan),3))
    if going is not None and keys>1:
        go[still:] = np.diff(going,axis=0)/steps[:keys-1,None]
        go[:still] = go[still]
    air = np.zeros((len(plan),2,4),"f4")
    air[:,0,:2] = np.broadcast_to(wind,(keys,2))[plan[:,0].clip(lead)-lead]/RATE*drag
    air[:,0,:3] += [0,0,-9.81*spare]-go*drag
    air[:,1,:3] = -np.diff(go,axis=0,prepend=start[2] if start else go[:1])
    state = np.zeros((3,n,4),"f4")
    state[...,:3] = np.concatenate([p.reshape(-1,3) for p,*_ in panels])
    state[...,3] = np.concatenate([faced.ravel() for *_,faced in panels])
    film = np.zeros((keys+over+1,n,4),"f4")
    mates = np.concatenate((near[0],np.full(2*n,-1),*near[1:]))
    if start: state[:2],mates[:2*n],mates[3*n:],film[0] = start[0],*np.split(start[1],[2*n]),start[0][1]
    if onto is not None: film[keys:,:,:3] = onto
    threads = [np.concatenate(t) for t in threads]
    data = [np.array(a,kind,order="C") for a,kind in (
        (state,"f4"),(np.stack((beside,beyond),1),"i4"),(np.concatenate(threads),"f4"),(joined,"i4"),(mates,"i4"),
        (np.pad(np.stack((points,normals),2),((0,0),(0,0),(0,0),(0,1))),"f4"),(ring,"i4"),(home,"f4"),(film,"f4"))]
    colours = np.r_[0,np.cumsum([len(t) for t in threads])].astype("i4")
    if not start:
        # The same cut on the same body and move falls the same way, so it falls once.
        name = sha256(KEY.encode())
        for a in (*data[:-1],load,plan,air): name.update(a)
        folder = clay.held(name.hexdigest()[:20])
        try: return clay.read(folder/"film.npy"),[clay.read(folder/f"{k}.npy") for k in ("state","mates","go")]
        except (OSError,ValueError,EOFError): pass
    chip = native().drape(SOURCE if sys.platform=="darwin" else None,(ct.c_void_p*9)(*(a.ctypes.data for a in data)),
                          (ct.c_long*9)(*(a.nbytes for a in data)),load.ctypes.data_as(ct.c_void_p),plan.ctypes.data_as(ct.c_void_p),
                          air.ctypes.data_as(ct.c_void_p),len(plan),colours.ctypes.data_as(ct.c_void_p),8,len(joined))
    film = data[8][:keys,:,:3]
    if not np.isfinite(film).all(): raise ValueError("The cloth came apart. Give it a weight and lengths a body can wear")
    if os.getenv("ASHEN_FIT"):
        long = np.concatenate(threads[:4])
        a,b = long[:,:2].astype(int).T
        off = np.linalg.norm(film[:,a]-film[:,b],axis=2)/long[:,2]-1
        print("Metal" if chip else "CPU",n,"points",plan[:,2].sum(),"steps, threads off by",np.percentile(off*100,[1,50,99,99.9]).round(2),"percent",file=sys.stderr)
    # Three states and two lists of mates take turns, so put the last ones where a new count begins.
    done = plan[:,2].sum()
    state = [data[0].reshape(3,n,4)[[done%3,(done+1)%3]],np.concatenate([data[4][k*n:][:n] for k in (0,1+done%2,3,4)]),go[-1:]]
    if not start: clay.keep(folder,dict(film=film,**dict(zip(("state","mates","go"),state))))
    return film,state


def beneath(rest,up,reach):
    """The neighbours of each point of a surface, on the same side of it: the nearest one each way, so that whatever
    slides over it finds a way on, also where pieces lie double."""
    d,i = cKDTree(rest).query(rest,min(48,len(rest)))
    good = ((up[i]*up[:,None]).sum(2)>.2)&(d>.002)&(d<reach)
    side = norm(np.cross(up,np.where(abs(up[:,2:])<.8,[[0,0,1.]],[[1.,0,0]])))
    away = rest[i]-rest[:,None]
    way = np.arctan2(np.einsum("nkj,nj->nk",away,np.cross(up,side)),np.einsum("nkj,nj->nk",away,side))//(np.pi/4)%8
    each = np.where(good[:,None]&(way[:,None]==np.arange(8)[:,None]),d[:,None],9).argmin(2)
    ring = np.take_along_axis(np.where(good,i,-1),each,1)
    ring[np.take_along_axis(way,each,1)!=np.arange(8)] = -1
    return -np.sort(-ring,1)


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


def dressing(b,f,keys):
    """The way from the pose clothes are cut for to the first pose of a move, turning every joint in its socket. Whoever
    stands elsewhere or looks another way gets dressed there."""
    M = f.frames
    joints = np.array(list(b.joints.values()))
    to = np.array(list(f.joints.values()))
    face = Rotation.from_euler("z",np.arctan2(M[0,1,0]-M[0,0,1],M[0,0,0]+M[0,1,1])).as_matrix()
    shift = (to[0]-face@joints[0])*[1,1,0]
    local = Rotation.from_matrix([(M[h] if h>=0 else face).T@R for R,h in zip(M,b.parent)]).as_rotvec()
    way = []
    for u in np.arange(keys)/keys:
        u = u*u*(3-2*u)
        turn = Rotation.from_rotvec(u*local).as_matrix()
        at = joints@face.T+shift
        at += u*(to-at)
        for i,h in enumerate(b.parent):
            if h>=0: turn[i],at[i] = turn[h]@turn[i],at[h]+turn[h]@(joints[i]-joints[h])
            else: turn[i] = face@turn[i]
        way.append(b.flesh(turn,at-(turn@joints[:,:,None])[:,:,0],[]))
    return way


def stretch(b,v,panels,crown,stood,carried,wind,k,last):
    """What clothes do in one stretch of a move that does not come round again. stood(i) is the body at key i, up to the
    last one. Each stretch starts on its own, a little early, and the one before comes over to it. So any part of a long
    move can be made without the rest, and is the same whoever asks."""
    def run(first,end,lead=0,**more):
        bodies = [stood(i) for i in range(first,end+1)]
        if lead: bodies = dressing(b,bodies[0],lead)+bodies
        return dress(b,v,panels,crown,bodies,partial(carried,bodies),np.arange(first,end+2)/KEYS,wind(np.arange(first,end+1)),lead=lead,**more)
    def come(at): return run(max(0,at-OVER),at,7)
    first,end = k*LONG,min(last,(k+1)*LONG)
    start = come(first)
    return run(first,end,start=start,onto=come(end) if end<last else None) if first<end else start


def dress(b,v,panels,crown,bodies,carried,times,wind,repeat=False,lead=0,start=None,onto=None):
    """Let all garments fall, one over the other. carried(ids) says where the skin takes stitches at every key. Gives for each
    layer its pieces, its points at every key and the state it was left in."""
    P,N = np.stack([f.points for f in bodies]),np.stack([f.normals for f in bodies])
    turn = np.stack([f.frames[list(b.joints).index("head")] for f in bodies]).transpose(0,2,1)
    head = (crown[0]-b.joints["head"])@turn+np.stack([f.joints["head"] for f in bodies])[:,None],crown[1]@turn
    going = np.zeros((len(P),1,3))
    if not repeat:
        going[:,0,:2] = P[:,:,:2].mean(1)
        going[:lead] = going[lead]
        P = P-going
    low = 0 if repeat else P[lead:,:,2].min()
    rest,up,P,N = finer(b.points,b.normals,P,N,b.triangles)
    hard = (v[:,12]==-6)&(v[:,2]<b.joints["calf_l"][2])&(v[:,9]<len(b.joints))
    for first,*_,over in panels: hard[first:over] = False
    if hard.any():
        # A foot is as large as its shoe.
        d,i = cKDTree(v[hard,:3]).query(rest,60)
        away = v[hard,:3][i]-rest[:,None]
        out = (away*up[:,None]).sum(2)
        lift = np.where(d*d-out*out<.012**2,out,0).max(1).clip(0,.05)[:,None]
        d,i = cKDTree(rest).query(rest,8)
        lift = lift[i].mean(1)
        rest,P = rest+lift*up,P+lift*N
    under = rest,up,P,N
    layers,done = {},[]
    for panel in panels: layers.setdefault(panel[2]["_layer"],[]).append(panel)
    for k,(_,parts) in enumerate(sorted(layers.items())):
        ids = np.concatenate([np.arange(a,b) for a,b,*_ in parts])
        p,n = carried(ids)
        p = p-going
        def start_on(rest,up):
            # On the side the cloth looks to.
            d,i = cKDTree(rest).query(v[ids,:3],8)
            off = d+.08*((up[i]*v[ids,None,3:6]).sum(2)<0)
            return i[np.arange(len(ids)),off.argmin(1)]
        near,skin,m = [],[],0
        close = any(cKDTree(x).query(y[::7])[0].min()<.12 for x,y in zip(head[0]-going,p))
        for there,(r,u,x,y) in ((True,(rest,up,P,N)),(close,(*crown,head[0]-going,head[1])),(k>0,under)):
            near.append(np.full(len(ids),-1))
            if not there: continue
            some = cKDTree(v[ids,:3]).query(r)[0]<(.14 if r is not crown[0] else 9)
            ring = beneath(r[some],u[some],.025)
            near[-1] = start_on(r[some],u[some])+m
            skin.append((x[:,some],y[:,some],np.where(ring<0,-1,ring+m)))
            m += some.sum()
        skin = [np.concatenate(q,-2) for q in zip(*skin)]
        pin = np.concatenate([part[3].ravel() for part in parts])
        home = np.concatenate((p,np.broadcast_to(pin[None,:,None],(len(p),len(ids),1))),2).astype("f4")
        sizes = np.cumsum([0]+[part[3].size for part in parts])
        grids = [(p[0,a:z].reshape(*part[3].shape,3),part[2]["_weft"],part[2]["_warp"],part[2]["_faced"]) for part,a,z in zip(parts,sizes,sizes[1:])]
        film,state = settle(grids,stitched(parts),home,cloth(parts[0][2]),(*skin,near),times,wind,repeat,lead,low,going=None if repeat else going[lead:,0],
                            start=start and start[k][2],onto=onto and onto[k][1]-going[-1-OVER:])
        done.append((parts,film+going[lead:],state))
        if k==len(layers)-1: break
        # What lies on the skin takes its place, with its collar.
        own,lie = trimmed(parts,v)
        p[lead:] = film
        own,(p,n) = v[own],lie(p,n)
        # The side of a collar that faces the neck holds nothing up.
        i = cKDTree(v[ids,:3]).query(own[:,:3])[1]
        some = (own[:,12]!=-6)&((own[:,3:6]*v[ids[i],3:6]).sum(1)>0)
        # Stitches of a seam are in one place and count once.
        for a,_,b,_ in stitched(parts): some[b] = False
        own,p,n = own[some],p[:,some],n[:,some]
        # What lies over it feels the lie of the cloth, not the side of every crease.
        near = cKDTree(own[:,:3]).query(own[:,:3],25)[1]
        around = csr_matrix((np.ones(near.size,"f4"),near.ravel(),np.arange(0,near.size+1,25)))
        n = np.stack([norm(around@x) for x in n])
        d,i = cKDTree(own[:,:3]).query(rest)
        away = own[i,:3]-rest
        under = rest,up,P,N
        keep = ~((d<.05)&((away*up).sum(1)>-.004)&((own[i,3:6]*up).sum(1)>-.2))
        rest,up = np.concatenate((rest[keep],own[:,:3])),np.concatenate((up[keep],own[:,3:6]))
        P,N = np.concatenate((P[:,keep],p),1),np.concatenate((N[:,keep],n),1)
    return done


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


def trimmed(parts,v):
    """The stitches of a garment, first those of its pieces and then its collars, hems and buttons, and lie(film,n), which
    gives points and normals of all of them. film is what the pieces settled to and n about where they look."""
    ids = np.concatenate([np.arange(a,b) for a,b,*_ in parts])
    trim = np.concatenate([np.arange(b,over) for _,b,*_,over in parts])
    if len(trim):
        # Each stitch keeps its place in the frame of the cloth around it.
        rest = v[ids,:3]
        F = frames(rest[None],v[None,ids,3:6],parts)[0]
        d,i = cKDTree(rest).query(v[trim,:3],24)
        weights = 1/(d*d+d[:,:1]**2+1.e-7)**2
        weights = (weights/weights.sum(1,keepdims=True))[None,:,:,None]
        local = np.einsum("nkij,nkj->nki",F[i],v[trim,None,:3]-rest[i])
        looks = np.einsum("nij,nj->ni",F[i[:,0]],v[trim,3:6])
    def lie(film,n):
        if len(film)>16: return tuple(map(np.concatenate,zip(*(lie(film[k:k+16],n[k:k+16]) for k in range(0,len(film),16)))))
        F = frames(film,n,parts)
        if not len(trim): return film,F[:,:,2]
        return (np.concatenate((film,((film[:,i]+np.einsum("fnkij,nki->fnkj",F[:,i],local))*weights).sum(2)),1),
                np.concatenate((F[:,:,2],np.einsum("fnij,ni->fnj",F[:,i[:,0]],looks)),1))
    return np.concatenate((ids,trim)),lie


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
        points,_ = settle([(fit[0],weft,warp,np.zeros((h,w)))],[],home,mat,(points,normals,beneath(points[0],normals[0],.1),(near,*np.full((2,h*w),-1))),np.arange(n+2)*duration/n,wind,floor=-1.e8)
        made.panels = np.pad(points.reshape(n+1,-1,3),((1,1),(0,0),(0,0)),mode="edge")
        made.fabric = Fabric(sheet(1,1,w,h)[1],h*w,rounds=1,thickness=mat.get("thickness",.28)*.01)
        made.dressed = key
    at = np.clip(t/duration,0,1)*(len(made.panels)-3)
    return made.fabric.mesh(between(made.panels,1+at),q.get("color","#8e242b"))
