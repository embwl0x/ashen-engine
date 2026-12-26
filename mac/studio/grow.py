"""Branches, sprays and stones. The first triangles carry the silhouette, the last the finest tips."""
from copy import copy
from functools import lru_cache

import numpy as np

from .sculpt import Figure, norm, pigment, triangle_count, xyz
from .world import settle

# Height in metres, base radius and crown radius in heights, limbs, fall, leaf, length and colour.
KINDS = {
    "oak":       (10,.052,.72,21,.05,"round",.016,"#688630"),
    "birch":     (12,.014,.22,24,.18,"round",.009,"#97ab43"),
    "fir":       (13,.019,.185,76,.06,"needle",.009,"#305842"),
    "pine":      (16,.016,.22,47,.02,"needle",.012,"#456133"),
    "palm":      (9,.024,.42,19,.32,"blade",.093,"#568435"),
    "willow":    (10,.045,.51,18,.52,"blade",.022,"#889e3a"),
    "dead":      (8,.044,.43,12,0,"none",.01,"#796555"),
    "bush":      (1.3,.028,.69,18,.13,"round",.046,"#658030"),
    "fern":      (.65,.009,1.1,15,.46,"blade",.25,"#679b35"),
    "grass":     (.74,.004,.23,60,.29,"blade",.019,"#98a247"),
    "flowers":   (.51,.007,.44,13,.12,"round",.095,"#ffb753"),
    "mushroom":  (.25,.12,.56,1,.16,"round",.24,"#a44429"),
    "vine":      (3,.008,.07,36,.08,"heart",.083,"#648134"),
    "coral":     (1,.088,.63,14,-.08,"none",.04,"#f56c50"),
    "boulder":   (1,.2,.78,10,0,"none",.1,"#79746b"),
    "slab":      (.42,.2,2.4,9,0,"none",.1,"#827865"),
    "cliff":     (9,.2,.65,12,0,"none",.1,"#77695a"),
    "crystal":   (1.4,.2,.22,6,0,"none",.1,"#70b7ce")}
STONE = ("boulder","slab","cliff","crystal")


def plant(kind="oak", *, height=None, trunk=None, branching=None, spread=None, droop=None, leaf=None,
          leaf_size=None, color=None, seed=0, age=1):
    if kind not in KINDS:
        raise ValueError("Choose "+", ".join(KINDS))
    args = tuple(a if a is not None else b for a,b in zip((height,trunk,spread,branching,droop,leaf,leaf_size,color), KINDS[kind]))
    if args[0]<=0 or not 1<=args[3]<=128 or args[5] not in ("round","heart","blade","needle","none"):
        raise ValueError("Use positive height, 1 to 128 branches and round, heart, blade, needle or none for leaf")
    return growing(grown(kind,seed,*args),age)


def growing(mesh, age):
    if age == 1: return mesh
    if not 0 <= age <= 1: raise ValueError("Use age from 0 to 1")
    # Height comes first, then the limbs open out and the last leaves unfold.
    m = copy(mesh)
    p = mesh.positions.copy()
    bud = np.clip((age-.48)/.52,0,1)
    p += (mesh.buds-p)*(1-bud*bud*(3-2*bud))
    p *= np.array([max(age,.0001)**1.23]*2+[max(age,.0001)**.75])
    m.positions,m.age = p,age
    return settle(m)


@lru_cache(maxsize=32)
def grown(kind, seed, h, trunk, spread, branches, droop, leaf, length, color):
    rng = np.random.default_rng(seed)
    rand, normal = rng.uniform, rng.normal
    green = pigment(color)
    bark = green if kind in (*STONE,"coral") else pigment({"birch":"#dddbca","palm":"#8c704c","fern":"#778337",
            "flowers":"#487127","vine":"#565e32","mushroom":"#e9d6ac"}.get(kind,"#604635"))
    parts, cuts = [], []
    def add(p,n,paint,faces,tip=False):
        # Each row shares a cutting order and a colour. A bud remembers where its leaf began.
        rows,w = p.shape[:2]
        f = np.broadcast_to(np.asarray(paint).reshape(-1,3),(rows,3))
        look = np.column_stack((f,np.full(rows,.87),np.zeros(rows),np.full(rows,.01 if tip else .9)))
        parts.append((p.reshape(-1,3),norm(n).reshape(-1,3),look.repeat(w,0),
                      (np.arange(rows)[:,None]*w+np.ravel(faces)).ravel(),np.repeat(p[:,0],w,0) if tip else p.reshape(-1,3)))
    def cut():
        cuts.append(sum(len(a[3]) for a in parts)//3)

    def tubes(path,radius,sides,paint=bark,rough=0):
        a = np.arange(sides)*2*np.pi/sides
        axis = norm(np.gradient(path,axis=1))
        x = norm(np.cross(axis[:,0],np.eye(3)[abs(axis[:,0]).argmin(1)]))
        y = norm(np.cross(axis,x[:,None]))
        x = np.cross(y,axis)
        n = x[:,:,None]*np.cos(a)[:,None]+y[:,:,None]*np.sin(a)[:,None]
        r = np.asarray(radius)*np.ones(path.shape[:2])
        r = r[:,:,None]*(1+rough*normal(size=(len(path),1,sides)))
        p = path[:,:,None]+r[...,None]*n
        u = np.arange(sides)
        i = np.arange(path.shape[1]-1)[:,None]*sides+u
        j = i-u+(u+1)%sides
        add(p.reshape(len(path),-1,3),n,paint,np.stack((i,j,i+sides,j,j+sides,i+sides),2))

    def leaves(p,a,b,paint,fold=False):
        mid = p+.4*a
        if fold and leaf in ("round","heart"):
            shoulder = .09 if leaf=="heart" else .28
            q = np.stack((p,p+shoulder*a-b,p+.72*a-.75*b,p+a,p+.72*a+.75*b,p+shoulder*a+b,mid+.24*np.cross(a,b)/length),1)
            faces = [0,1,6,1,2,6,2,3,6,3,4,6,4,5,6,5,0,6]
        elif fold:
            peak = mid+norm(np.cross(a,b))*np.linalg.norm(b,axis=1)[:,None]*.38
            q = np.stack((p,mid-b,p+a,mid+b,peak),1)
            faces = [0,1,4,1,2,4,2,3,4,3,0,4]
        else:
            q = np.stack((p,mid-b,p+a,mid+b),1)
            faces = [0,1,2,0,2,3]
        n = norm(np.cross(a,b))
        add(q,n[:,None]+.36*norm(q-mid[:,None]),paint,faces,True)

    start = rand(0,6.28)
    def radial(a): return xyz(np.cos(a),np.sin(a),0)
    up = np.array([0.,0.,1.])
    a = start+2.4*np.arange(branches)+rand(-.28,.28,branches)
    out, side = radial(a), radial(a+np.pi/2)
    conifer = kind in ("fir","pine")
    if kind in STONE or kind=="mushroom":
        crystal, cap = kind=="crystal", kind=="mushroom"
        if cap: tubes(np.array([[up*-.03,up*.22,out[0]*.07+up*.68]]),[trunk*1.3,trunk*.84,trunk],16)
        z,r = (([.64,.59,.67,.85,.97,1],[0,1,.98,.78,.39,0]) if cap else
               ([-.2,.73,1],[1,1,0]) if crystal else ([-.28,.14,.73,.94,1],[.87,1,.92,.63,0]))
        count = 32 if cap else max(4,branches)
        ring = radial(start+np.arange(count)*6.283185/count)
        q = np.array(z)[:,None,None]*up+np.array(r)[:,None,None]*spread*ring
        if cap:
            q += .07*out[0]
            q[:,:,2] += .016*np.cos(5*ring[:,0]+2*ring[:,1])*np.array(r)[:,None]
        elif crystal:
            q[1] += up*rand(-.12,.1,(count,1))
            q += np.array(z)[:,None,None]*out[0]*rand(.13,.38)
            q[-1] += side[0]*spread*.43
        else:
            q[:-1] += rand(-.13,.13,(len(z)-1,count,3))*[spread,spread,1]
            q += np.array(z)[:,None,None]*out[0]*spread*.26
        v = np.roll(q,-1,1)
        p = np.stack((q[:-1],v[:-1],v[1:],q[1:]),2).reshape(-1,4,3)
        n = norm(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
        tint = green*rand(.51,1.35,(len(p),1))
        if crystal: tint[count:] *= 1.7
        if cap:
            tint[count:] = green
            tint[:count] = bark*.76
            n = norm((p-.07*out[0]-.61*up)*[1,1,2])
            n[:count] = -up
        else: n = n[:,None]+.15*norm(p-p.mean(1,keepdims=True))
        add(p,n,tint,[0,1,2,0,2,3])
    elif kind in ("grass","fern","flowers","palm"):
        palm, grass = kind=="palm", kind=="grass"
        root = .14*out[0]+.86*up if palm else np.zeros(3)
        if palm: tubes(np.array([[-.03*up,.29*up,.59*up+out[0]*.04,root]]),trunk*np.array([1.45,.9,.74,1]),12)
        run = rand(.24,1,(branches,1))
        t = np.linspace(0,1,7)[None,:,None]
        reach = spread*run*out
        lift = rand(.71,1.12,(branches,1))*(.36 if palm else 1)
        path = root+t*reach[:,None]*(.42+.58*t)+up*t*(lift[:,None]-droop*run[:,None]*t)
        if grass:
            # A tuft starts over a patch of soil. The longest blades arch over the rest.
            path[:,:,:2] *= .61
            path += reach[:,None]*.52+t*t*(side*rand(-.085,.085,run.shape)+out*run*.058)[:,None]
            path[:,:,2] *= rand(.52,1.13,(branches,1))
            path[:,:,2] -= .015
            width = side[:,None]*length*(1-t**1.4)
            p = np.stack((path-width,path+width),2).reshape(branches,-1,3)
            i = 2*np.arange(6)
            add(p,np.repeat(norm(np.cross(side[:,None],np.gradient(path,axis=1))),2,1),
                green*rand(.32,1.19,(branches,1)),np.stack((i,i+1,i+2,i+1,i+3,i+2),1),True)
            parts[-1][2][:,:3] *= (.21+.85*np.tile(np.repeat(t.ravel(),2),branches))[:,None]
        else:
            tubes(path,trunk*(1-.89*t[:,:,0]),4)
            count = 9 if kind=="flowers" else 42 if palm else 24
            j = np.arange(count*branches)//count
            u = (np.arange(len(j))%count)/count
            if kind=="flowers":
                p = path[j,-1]
                d = radial(6.28*u+a[j])
                leaves(p,length*(d+up*.34),length*.39*np.cross(up,d),green*rand(.8,1.3,(len(j),1)),True)
                leaves(path[:,2],out*.25+up*.06,side*.05,bark,True)
            else:
                k = 1.1+4.86*u
                i = k.astype(int)
                p = path[j,i]+(path[j,i+1]-path[j,i])*(k-i)[:,None]
                d = side[j]*np.where(np.arange(len(j))%2,1,-1)[:,None]+.36*out[j]
                d += up*(.24-.71*u[:,None]+rand(-.13,.13,(len(j),1)))
                size = length*(1-u**2)[:,None]*rand(.72,1.18,(len(j),1))
                leaves(p,d*size,norm(np.cross(up,d))*size*(.12 if palm else .23),green*rand(.6,1.3,(len(j),1)),True)
    else:
        low = {"oak":.235,"bush":.035,"fir":.085,"pine":.42,"coral":.11,"vine":.01}.get(kind,.27)
        z = np.linspace(low,.97,branches)[:,None]
        curl = .015 if conifer else .065
        spine = np.vstack((-up*.025,up*.065,z*up+curl*np.cumsum(normal(size=(branches,3))*[1,1,0],0)/np.sqrt(branches)))
        if kind=="vine": spine[2:] = z*up+out*spread
        radius = trunk*np.maximum(.035,1-spine[:,2])**.88
        radius[0] *= 1.6
        roots = spine[2:]
        reach = (1-z)**(.84 if conifer else .42)*rand(.7,1.18,z.shape)
        width = spread*reach*out
        lift = (1-z)*rand(.34,.79,z.shape)
        if conifer: lift *= .12
        bend = roots+rand(.32,.71,z.shape)*width+up*(rand(.18,.74,z.shape)*lift-droop*reach*.55)+side*reach*rand(-.12,.12,z.shape)
        ends = roots+width+up*(lift-droop*reach*.25)
        limbs = np.stack((roots,bend,ends),1)
        if not conifer:
            # Carry a slow bend and smaller kinks right out to the ends. Sprays start on this same line.
            t = np.linspace(0,1,9)[None,:,None]
            limbs = roots[:,None]*(1-t)**2+2*t*(1-t)*(2*bend-.5*(roots+ends))[:,None]+ends[:,None]*t*t
            limbs[:,1:-1] += normal(size=limbs[:,1:-1].shape)*reach[:,None]*.017
        # First the distant silhouette, then individual sprays, finally wood and separate leaves.
        # Drop the broadest triangles as soon as there are enough fine ones to take their place.
        n = 7 if conifer else 13
        j = np.repeat(np.arange(branches),n)
        u = rand(.08,1,(len(j),1))
        where = (.39+.61*u)*(limbs.shape[1]-1)
        k = where[:,0].astype(int)
        p = limbs[j,k]+(limbs[j,k+1]-limbs[j,k])*(where-k[:,None])
        fan = np.where(np.arange(len(j))%2,1,-1)[:,None]*side[j]
        size = (.26+.74*reach[j])*(.072 if conifer else .186)
        step = size*(fan*rand(.22,1.1,u.shape)+out[j]*rand(-.42,.58,u.shape)+up*rand(.04,1.06,u.shape))
        if kind=="oak":
            step += out[j]*size*.27
            size *= 1.18
        if conifer: step *= [.75,.75,.4]
        tips = p+step
        if leaf!="none":
            tubes(np.array([[spine[0],spine[-1]]]),[trunk,.002],4)
            if conifer:
                k = rng.permutation(branches)[::2]
                leaves(roots[k],width[k]+up*lift[k],(.54*side[k]+up*.37)*spread*reach[k],green*.72)
            else:
                k = rng.permutation(len(j))[::3]
                leaves(tips[k]-up*size[k]*.63,up*size[k]*1.2,fan[k]*size[k]*.66,green*.79)
            cut()
            k = rng.permutation(len(j))
            width = norm(np.cross(step[k],up)+.03*up)*size[k]
            leaves(p[k],1.14*step[k],width*.35,green*rand(.5,.98,u.shape))
            if not conifer:
                for sign in (-1,1):
                    leaves(tips[k],.53*step[k]+sign*.47*width,width*.24,green*rand(.57,1.16,u.shape))
            cut()
        tubes(spine[None],radius,6 if conifer else 23,rough=.124)
        taper = np.linspace(.61,.048,limbs.shape[1])
        tubes(limbs,radius[2:,None]*taper*rand(.51,1.14,z.shape),4 if conifer else 9,rough=.09)
        if not conifer and kind!="vine":
            foot = out[:7]*trunk
            tubes(np.stack((foot*.24+up*.13,foot*1.2+up*.024,foot*2.85-up*.014),1),trunk*np.array([.67,.43,.08]),7)
        middle = p+step*.54+fan*size*.13
        tubes(np.stack((p,middle,tips),1),size*([.135,.085,.018] if kind=="coral" else [.052,.03,.007]),4)
        if kind=="willow":
            tips -= up*droop*rand(.33,1,u.shape)
            tubes(np.stack((p+step,tips),1),[.0016,.0004],3)
        if leaf!="none":
            # Twigs leave a bough in different directions. Each carries a fan of leaves.
            count = 4 if conifer else 9
            i = np.repeat(np.arange(len(j)),count)
            delta = norm(normal(size=(len(i),3))+up*.19)*size[i]*rand(.21,.64,(len(i),1))
            start = tips[i] if kind!="willow" else tips[i]+(p[i]+step[i]-tips[i])*rand(0,1,(len(i),1))
            if kind=="oak":
                start = tips[i]+(middle[i]-tips[i])*rand(0,.92,(len(i),1))
                delta += size[i]*(.21*up+.14*out[j[i]])
            if conifer: delta *= [.84,.84,.54]
            tubes(np.stack((start,start+delta),1),size[i]*[.013,.002],3)
            k = np.repeat(np.arange(len(i)),9 if conifer else 14)
            rng.shuffle(k)
            center = start[k]+delta[k]*rand(.12,1,(len(k),1))
            a = norm(normal(size=center.shape)+norm(delta[k])*.68-up*droop)
            b = norm(np.cross(a,normal(size=a.shape)))
            scale = length*rand(.76,1.65,(len(k),1))
            tint = green*rand(.55,1.26,(len(k),1))*(.58+center[:,2:]*.63)
            tint[:,0] *= rand(.74,1.37,len(k))
            leaves(center,a*scale,b*scale*dict(needle=.18,blade=.2,round=.42,heart=.63)[leaf],tint,not conifer)
            cut()
            cuts.insert(-1,cuts[-2]+(cuts[-1]-cuts[-2])//3)
    if not cuts: cut()
    p,n,f,indices,bud = zip(*parts)
    order = np.concatenate([q+k for q,k in zip(indices,np.cumsum([0]+list(map(len,p))))])
    if len(cuts)==4:
        base = cuts[1]*3
        # Interleave wood and fine leaves in pairs of triangles, so the tree never passes through a bare winter.
        head = order[:base]
        tail = order[base:].reshape(-1,6)
        wood = len(tail)-len(parts[-1][3])//6
        rank = np.r_[np.linspace(0,.55,wood),np.linspace(0,1,len(tail)-wood)]
        order = np.r_[head,tail[np.argsort(rank)].ravel()]
    p = np.concatenate(p)
    scale = h/max(.001,p[:,2].max())
    mesh = Figure(p*scale,np.concatenate(n),np.concatenate(f).astype("f4"),order.astype("u4"))
    if kind in STONE: mesh.surface[:,5] = .74
    if kind=="mushroom": mesh.surface[-len(parts[-1][0]):,5] = .31
    if kind=="crystal": mesh.surface[:,3:6] = .23,.41,.04
    mesh.buds = np.asarray(np.concatenate(bud)*scale,"f4")
    mesh.cuts = tuple(cuts)
    mesh.radius = np.linalg.norm(mesh.positions[:,:2],axis=1).max()
    mesh.rule = kind,seed,(h,trunk,spread,branches,droop,leaf,length,color)
    return settle(mesh)


def scatter(ground, barriers, radius, *, count=500, slope=(0,60), height=(-1e9,1e9), size=(.8,1.25),
            seed=0, lean=0, clumps=.25):
    """Sample in proportion to face area, then leave room round every foot."""
    from scipy.spatial import cKDTree
    from .swarm import turns
    rng = np.random.default_rng(seed)
    m = ground.mesh
    q = m.positions @ ground.transform.T+ground.position
    a,b,c = (q[m.corners] if hasattr(m,"corners") else q).reshape(-1,3,3).transpose(1,0,2)
    cross = np.cross(b-a,c-a)
    area = np.linalg.norm(cross,axis=1)
    n = cross/np.maximum(1e-12,area[:,None])
    low,high = np.cos(np.radians(slope))
    area[(n[:,2]<high-1e-7)|(n[:,2]>low+1e-7)] = 0
    if getattr(m,"alive",0)==20:
        area[np.rint(m.surface[m.corners[::3],5]*128).astype(int)%16==0] = 0
    area[(np.maximum.reduce([a[:,2],b[:,2],c[:,2]])<height[0])|
         (np.minimum.reduce([a[:,2],b[:,2],c[:,2]])>height[1])] = 0
    total = area.cumsum()
    i = np.searchsorted(total,rng.random(count)*total[-1],side="right") if total[-1] else np.array([],int)
    u,v = rng.random((2,len(i),1))
    u = np.sqrt(u)
    p = a[i]*(1-u)+(b[i]*(1-v)+c[i]*v)*u
    scale = rng.uniform(*size,len(i))
    r = radius*scale
    keep = (p[:,2]>=height[0])&(p[:,2]<=height[1])
    for close,margin,boxes in barriers:
        gap = np.full(len(p),np.inf)
        for lo,hi in boxes:
            d = np.maximum(0,np.maximum(lo[:2]-p[:,:2],p[:,:2]-hi[:2]))
            gap = np.minimum(gap,np.linalg.norm(d,axis=1))
        keep &= gap<=margin if close else gap>margin+r
    if clumps:
        x,y = p[:,:2].T/max(1e-4,np.sqrt(total[-1]/count)*1.6)
        patch = np.sin(x+.71*y+seed)+np.sin(y-.36*x)+np.cos(2.7*x-1.9*y)+.53*np.cos(.32*y+seed)
        keep &= rng.random(len(i)) < 1-clumps+clumps*np.clip(.44+.44*patch,0,1)
    # At most one candidate per cell bounds the neighbour search even on a tiny surface.
    j = np.flatnonzero(keep)
    if len(j)>1 and radius>0:
        cell = np.floor(p[j,:2]/(radius*size[1])).astype(np.int64)
        j = j[np.unique(cell,axis=0,return_index=True)[1]]
        x,y = cKDTree(p[j,:2]).query_pairs(2*radius*size[1],output_type="ndarray").T
        a,b = j[x],j[y]
        overlap = np.linalg.norm(p[a,:2]-p[b,:2],axis=1)<r[a]+r[b]
        # Keep the first in each neighbourhood. Its losers no longer get to reject their neighbours.
        a,b = np.minimum(a,b)[overlap],np.maximum(a,b)[overlap]
        while len(a):
            first = np.ones(len(i),bool)
            first[b] = False
            keep[b[first[a]]] = False
            live = keep[a]&keep[b]
            a,b = a[live],b[live]
        j = j[keep[j]]
    turn = turns([0,0,1],rng.uniform(0,6.283,len(j)))
    if lean:
        axis = n[i[j]]
        turn = turns(np.cross([0,0,1],axis),lean*np.arccos(np.clip(axis[:,2],-1,1))) @ turn
    tint = rng.uniform(.72,1.17,(len(j),1))*rng.uniform(.88,1.12,(len(j),3))
    return p[j],turn*scale[j,None,None],tint,j


def cover(scene, names, requests, cache):
    from hashlib import blake2b
    from .scene import bounds, corners
    from .schema import Problem
    from .swarm import Swarm
    labeled = [*names, *(getattr(o,"owner",None) for o in scene.objects[len(names):])]
    objects = list(scene.objects)
    def find(name):
        indices = [i for i,k in enumerate(labeled) if k and (k==name or k.startswith(name+"."))]
        if not indices: raise Problem("cover", f"Nothing called {name}. Give the name of an object")
        return indices
    for keys,options in requests:
        opts = dict(options)
        on = opts.pop("on")
        for field in ("slope","height","size"):
            if field in opts and opts[field][0]>opts[field][1]:
                raise Problem("cover."+field,"Give the lower limit first")
        ground = objects[find(on)[0]]
        ids = [i for i,key in enumerate(labeled) if key in keys]
        if any(hasattr(objects[i],"records") for i in ids):
            raise Problem("cover","Give cover one thing or a group without copies")
        barriers = []
        for close in (False,True):
            near = opts.pop("near" if close else "away",{})
            if isinstance(near,str): near = [near]
            if not isinstance(near,dict): near = dict.fromkeys(near,5 if close else 0)
            if not close:
                near = {**{k:0 for k,o in zip(labeled,objects) if k and k!=on and k.split(".")[-1] in ("road","roads","water")
                           and not (scene.reflection_z is not None and o.material.reflection)},**near}
            for k,margin in near.items():
                barriers.append((close,margin,[bounds(objects[i]) for i in find(k)]))
        low,high = opts.get("height",(-1e9,1e9))
        if scene.reflection_z is not None: low = max(low,scene.reflection_z+.001)
        opts["height"] = low,high
        radius = 0
        for i in ids:
            o = objects[i]
            if hasattr(o.mesh,"rule"):
                kind,seed,args = o.mesh.rule
                meshes = [grown(kind,seed+k,*args) for k in range(3)]
                if not o.transform[:2,2].any() and not opts.get("lean"):
                    width = max(m.radius for m in meshes)
                    radius = max(radius,width*np.linalg.norm(o.transform[:2,:2],2)+np.linalg.norm(o.position[:2]))
                    continue
            else: meshes = [o.mesh]
            box = np.vstack([corners(m) for m in meshes]) @ o.transform.T+o.position
            radius = max(radius,np.linalg.norm(box if opts.get("lean") else box[:,:2],axis=1).max())
        m = ground.mesh
        key,source = tuple(keys),m
        if m.positions.flags.writeable:
            digest = blake2b(digest_size=16)
            for a in (m.positions,getattr(m,"corners",())): digest.update(np.ascontiguousarray(a))
            source = digest.digest()
        signature = source,ground.position.tobytes(),ground.transform.tobytes(),repr((barriers,opts,radius))
        if key not in cache or cache[key][0]!=signature:
            cache[key] = signature,scatter(ground,barriers,radius,**opts),{}
        p,turn,tint,j = cache[key][1]
        for i in ids:
            o = objects[i]
            saved = cache[key][2]
            state = id(o.mesh),o.position.tobytes(),o.transform.tobytes(),o.material,o.casts_shadow,getattr(o,"traced",True)
            if i in saved and state==saved[i][0]:
                many = copy(saved[i][1])
            elif not len(j):
                many = Swarm(o.mesh,[])
            else:
                many = Swarm.of(o,turn,p)
                many.records[:,24:27] *= tint
                many.ids = j
                saved[i] = state,many
            if hasattr(o,"studio_primitive"): many.studio_primitive = o.studio_primitive
            many.owner = labeled[i]
            many.covered = True
            scene.objects[i] = many


@lru_cache(maxsize=16)
def reduced(points, indices, want):
    """Keep a mesh's paint and normals. Only the order of corners changes, shared by all copies."""
    from .lighter import thin
    p = np.frombuffer(points,"f4").reshape(-1,3)
    if indices is None:                         # s.mesh expands faces. Join shared edges again before thinning.
        p,first,f = np.unique(p,axis=0,return_index=True,return_inverse=True)
        face = first[thin(p,f,want)]
    else:
        face = thin(p,np.frombuffer(indices,"u4"),want)
    order = np.asarray(face.ravel(),"u4")
    order.flags.writeable = False
    return order


def seen(scene, camera, aspect, height):
    """Keep a margin for shadows. Only trees that can be seen need their finest leaves."""
    from .swarm import Swarm
    view = camera.matrix(aspect)
    sides = np.array([view[3]+s*view[k] for k in (0,1) for s in (1,-1)])
    sides /= np.linalg.norm(sides[:,:3],axis=1,keepdims=True)
    for i,o in enumerate(list(scene.objects)):
        plant = hasattr(o.mesh,"rule")
        if not plant and not getattr(o,"covered",False): continue
        if not hasattr(o,"records"):
            o = Swarm.of(o,np.eye(3)[None],np.zeros((1,3)))
        if not o.count: continue
        p = o.records[:,3:12:4]
        visible = lambda q: ((q @ sides[:,:3].T+sides[:,3]) > -2*o.reach[:,None]).all(1)
        keep = visible(p)
        if scene.reflection_z is not None: keep |= visible(p*[1,1,-1]+[0,0,2*scene.reflection_z])
        if not plant:
            # Give the engine its own near, middle and distant swarms for shapes it can recut.
            mesh = o.mesh
            trim = (384 < triangle_count(mesh) <= 50000 and
                    not any(hasattr(mesh,k) for k in ("seen","skin","bones","smoke","alive")))
            if trim or hasattr(mesh,"seen"):
                distance = np.linalg.norm(p-camera.eye,axis=1)
                level = np.searchsorted([5,23],distance/np.maximum(.001,o.reach))
                for k in range(3):
                    part = o.subset(keep & (level==k))
                    if trim and k and part.count:
                        indices = np.asarray(mesh.corners,"u4").tobytes() if hasattr(mesh,"corners") else None
                        order = reduced(np.asarray(mesh.positions,"f4").tobytes(),indices,360 if k==1 else 84)
                        if len(order):
                            part.mesh = copy(mesh)
                            part.mesh.corners = order
                    part.known_as = f"cover.{i}.{k}"
                    if k: scene.objects.append(part)
                    else: scene.objects[i] = part
            else:
                scene.objects[i] = o.subset(keep)
            continue
        kind,seed,args = o.mesh.rule
        variants = 3 if o.count>12 else 1
        for j in range(variants):
            which = keep if variants==1 else keep & ((o.ids if o.ids is not None else np.arange(o.count))%variants==j)
            part = o.subset(which)
            if j: part.mesh = growing(grown(kind,seed+j,*args),getattr(o.mesh,"age",1))
            mesh,r = part.mesh,part.records
            part.known_as = f"plant.{i}.{j}"
            if j: scene.objects.append(part)
            else: scene.objects[i] = part
            if not part.count: continue
            h = args[0]
            delta = r[:,3:12:4]+r[:,2:12:4]*h*.5-camera.eye
            dots = height*.5*np.linalg.norm(view[1,:3])*h*np.linalg.norm(r[:,2:12:4],axis=1)/np.maximum(.001,np.linalg.norm(delta,axis=1))
            cuts = mesh.cuts
            # This mesh supplies its own finish. The unused metal channel and data.w bracket the draw.
            r[:,29:31] = 0,-22
            if kind not in STONE: r[:,32:34] = getattr(scene,"wind",(0,0))
            r[:,34] = h*max(.0001,getattr(mesh,"age",1))**.75
            r[:,35] = cuts[-1]
            if kind=="grass":
                r[:,35] = 12*np.ceil(np.clip(dots/74,.32,1)*args[3])
            if len(cuts)==4:
                if kind not in ("fir","pine"): dots *= 1.55
                r[:,35] = 2*np.ceil(np.interp(dots,[22,79,195,420],cuts)*.5)
                r[:,29] = 2*np.floor(np.interp(dots,[59,99,116,187],[0,cuts[0],cuts[0],cuts[1]])*.5)
            part.drawn = int(np.sum(r[:,35]-r[:,29],dtype=float))
