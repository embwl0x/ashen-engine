"""Measured people in a continuous underlayer. Rest and posed meshes are in metres, Z up."""
from functools import cache, cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .clay import normals, subdivide
from .sculpt import norm, rotate
from .schema import PHYSIQUE, validate

PEOPLE = dict(athlete=dict(age=26,muscle=.91,bmi=23,proportions=.72),
              stocky=dict(bmi=33,muscle=.66,proportions=.34),toddler=dict(age=2))
GRIP = dict(relaxed=[.24,.18,.24,.29,.34],open=[0]*5,fist=[.84,1,1,1,1],
            handle=[.82,.79,.8,.82,.83],phone=[.42,.36,.46,.54,.69],cup=[.61,.48,.54,.57,.59])
SIDE = (("_l",1),("_r",-1))
AXES = ("female male","baby child young old","minmuscle averagemuscle maxmuscle",
        "minweight averageweight maxweight","minheight averageheight maxheight",
        "uncommonproportions averageproportions idealproportions","african asian caucasian")


@cache
def kit():
    with np.load(Path(__file__).with_suffix(".npz")) as data: k = SimpleNamespace(**data)
    k.basis = k.basis.astype("f4")/30000
    k.weights = k.weights.astype("f4")
    k.weights /= k.weights.sum(1,keepdims=True)
    k.bones = k.bones.tolist()
    k.terms = [n.split("-") for n in k.names.tolist()]
    return k


def sample(who):
    q = dict(like=who) if isinstance(who,str) else who.copy()
    validate(q,PHYSIQUE,"body")
    if "like" in q:
        name = q.pop("like")
        if name not in PEOPLE: raise ValueError("Try describe body or give a row such as dict(age=38)")
        q = PEOPLE[name] | q
    if min(q.get(k,1) for k in "height weight bmi waist shoulder inseam shoe arms".split())<=0:
        raise ValueError("Give positive measures in cm and kg with inseam shorter than height")
    if not sum(q.get("ancestry",[1])): raise ValueError("Give three ancestry shares such as [1,1,1]")
    rng = np.random.default_rng(q.setdefault("seed",0))
    sex = q.setdefault("sex",int(rng.integers(2)))
    age = q.setdefault("age",rng.uniform(18,84))
    years = [1,2,5,10,15,20,25,45,65,85]
    def curve(f,m):
        return np.interp(age,years,(1-sex)*np.array(f)+sex*np.array(m))
    h = curve([75,86,109,139,162,163,163,163,160,156],[76,88,110,139,171,176,176,176,174,169])
    bmi = curve([17,16,16,18,21,24,26.2,28.6,29.2,26],[17,16,16,18,21,24,26.5,29.1,28.9,26])
    q.setdefault("height",rng.normal(h,h*.041))
    q.setdefault("bmi",bmi*np.exp(rng.normal(0,np.interp(age,[5,16,25],[.09,.17,.24-.05*sex]))))
    q.setdefault("weight",q["bmi"]*(q["height"]/100)**2)
    q["bmi"] = q["weight"]/(q["height"]/100)**2
    q.setdefault("muscle",np.clip(rng.normal(.46+.09*sex-.004*max(0,age-45),.16),0,1))
    q.setdefault("proportions",rng.beta(3,3))
    q.setdefault("ancestry",rng.dirichlet([1]*3).tolist())
    return q,h


def shape(k,q,h):
    age = q["age"]
    a = np.array(q["ancestry"])
    lean = np.interp(age,[2,10,21],[15,16,21])+3*(q["muscle"]-.5)
    axes = [[1-q["sex"],q["sex"]], [np.interp(age,[1,11,25,90],r) for r in np.eye(4)]]
    for v in (q["muscle"],.44+(q["bmi"]-lean)/25,.5+2.2*(q["height"]/h-1),q["proportions"]):
        axes.append(np.maximum(0,1-abs(2*np.clip(v,0,1)-np.arange(3))))
    mix = dict(universal=1)
    for words,values in zip(AXES,axes+[a/a.sum()]): mix.update(zip(words.split(),values))
    c = np.ones(len(k.terms),"f4")
    for i,terms in enumerate(k.terms):
        for word in terms: c[i] *= mix[word]
    delta = ((c@k.blend)@k.basis).reshape(-1,3)[k.back]
    delta[k.flip,0] *= -1
    return (k.v+delta).astype(float)


def seam(p,a,b):
    # Walk both rims in the same direction, taking the shorter next diagonal.
    b = np.roll(b,np.argmin(np.linalg.norm(p[b]-p[a[0]],axis=1))*-1)
    if (p[b[1]]-p[b[-1]])@(p[a[1]]-p[a[-1]])<0: b = np.r_[b[0],b[:0:-1]]
    f,i,j = [],0,0
    while i<len(a) or j<len(b):
        u,v = a[i%len(a)],a[(i+1)%len(a)]
        x,y = b[j%len(b)],b[(j+1)%len(b)]
        if j==len(b) or i<len(a) and np.linalg.norm(p[v]-p[x])<np.linalg.norm(p[y]-p[u]):
            f.append([v,u,x]); i+=1
        else:
            f.append([x,y,u]); j+=1
    return f


def fit(k,p,q):
    n = len(k.weights)
    j = dict(zip(k.bones,p[n:]))
    if "shift" in q:
        if set(q["shift"])-j.keys(): raise ValueError("Shift a bone from describe body such as hand_l")
        shift = np.array([q["shift"].get(b,(0,0,0)) for b in k.bones])
        p[:n] += k.weights@shift*.01
        p[n:] += shift*.01
    z = p[:,2]
    z -= z[:n].min()
    height = q["height"]*.01
    p *= height/z[:n].max()
    # The centre seam crosses between the legs at vertex 11806.
    if "inseam" in q:
        if q["inseam"]>=q["height"]: raise ValueError("Give a taller height in cm than the inseam")
        z[:] = np.interp(z,[0,z[11806],height],[0,q["inseam"]*.01,height])
    for suffix,s in SIDE:
        foot = (k.v[:,2]<-.675)&(k.v[:,0]*s>0)
        if "shoe" in q:
            y = j["foot"+suffix][1]
            p[foot,1] = y+(p[foot,1]-y)*(.01*q["shoe"]/np.ptp(p[:n,1][foot[:n]]))
        arm = np.clip((k.v[:,0]*s-.15)*9,0,1)*np.clip((k.v[:,2]-.05)*10,0,1)
        pivot = j["upperarm"+suffix]
        if "arms" in q:
            wrist = j["hand"+suffix]
            reach = np.minimum(1,np.linalg.norm(p-pivot,axis=1)/np.linalg.norm(wrist-pivot))
            p += (arm*reach)[:,None]*(wrist-pivot)*(q["arms"]-1)
    if "shoulder" in q:
        d = (q["shoulder"]*.01-j["upperarm_l"][0]+j["upperarm_r"][0])*.5
        p[:,0] += d*np.clip(k.v[:,0]/.166,-1,1)*np.clip((.61-k.v[:,2])*12,0,1)*np.clip((k.v[:,2]-.16+np.maximum(0,abs(k.v[:,0])-.2))/.22,0,1)
    p[:,1] += q.get("hump",0)*.01*np.exp(-((k.v[:,2]-.46)/.12)**2)*np.clip(k.v[:,1]*14,0,1)
    # Pin the section on either side of the tape. It stays fixed when fitting mass.
    x,y,r = k.v.T
    core = (abs(x)<.22)&(r>-.61)&(r<.58)
    taper = core*np.clip(np.minimum(.58-r,r+.61)*8,0,1)*np.clip((.22-abs(x))*15,0,1)*np.clip((.5-r)*10,0,1)
    if "waist" in q:
        t = k.t[core[k.t].all(1)]
        a,b,c = t.T
        level = j["spine_02"][2]
        hits = []
        for u,v in ((a,b),(b,c),(c,a)):
            cross = (z[u]<level)!=(z[v]<level)
            u,v = u[cross],v[cross]
            hits.extend(zip(np.flatnonzero(cross),p[u,:2]+(p[v,:2]-p[u,:2])*((level-z[u])/(z[v]-z[u]))[:,None]))
        line = np.array([point for _,point in sorted(hits,key=lambda h:h[0])])
        tape = np.linalg.norm(line[::2]-line[1::2],axis=1).sum()
        band = core*np.clip(2-abs(z-level)/(.04*height),0,1)
        p[:,:2] *= 1+band[:,None]*(q["waist"]*.01/tape-1)
        taper *= 1-band
    # Signed volume at unit density is quadratic in a change of girth.
    t = np.vstack((k.t,seam(p,k.ring,k.collar)))
    move = p[:,:2].copy()
    move[:,0] -= np.sign(x)*np.clip(-r*12,0,1)*np.interp(r,[-.61,-.36,.05],[j[b+"_l"][0] for b in ("foot","calf","thigh")])
    move *= taper[:,None]
    def mass(d):
        v = p.copy()
        v[:,:2] += d*move
        a,b,c = v[t].transpose(1,0,2)
        return (a*np.cross(b,c)).sum()*1000/6
    m = mass(0)
    lo,hi = mass(-1)-m,mass(1)-m
    b = (hi-lo)/2
    change = q["weight"]-m
    disc = b*b+2*(hi+lo)*change
    if disc<0: raise ValueError("Weight too low for these measurements. Omit weight or reduce the girths.")
    p[:,:2] += move*(2*change/(b+disc**.5))
    return j


def frame(d,across):
    z = norm(np.asarray(d))
    if abs(z@norm(np.asarray(across)))>.9999: across = np.eye(3)[np.argmin(abs(z))]
    y = norm(np.cross(z,across))
    return np.stack((np.cross(y,z),y,z),1)


def skeleton(b,u,walk,turn,grip,aim):
    from .person import step
    j,q = b.joints,b.who
    old,child,wide = np.clip([(q["age"]-48)/40,(13-q["age"])/11,(q["bmi"]-22)/18],0,1)
    phase = 2*np.pi*u
    tilt = np.sin(phase) if walk else .62*np.cos(q.get("seed",0)+.25*np.sin(phase))
    lean = 1+9*old+2*child
    R = dict(pelvis=rotate(y=3*tilt,z=-5*np.cos(phase)*walk),spine_01=rotate(-4,-3*tilt),
             spine_03=rotate(4+lean,-2*tilt,10*np.cos(phase)*walk),neck_01=rotate(-.94*lean))
    scale = q["height"]*.01
    shift = np.array([(.018+.014*child)*tilt,0.,0.])*scale
    legs = []
    for suffix,s in SIDE:
        hip,knee,heel = (j[a+suffix] for a in ("thigh","calf","foot"))
        target,foot,contact,_ = step((u+.5*(s<0))%1,"walk" if walk else "idle",s,1+.48*wide+.6*child,1110-210*old-260*child)
        target *= scale/1750
        sole = b.soles[suffix]
        target[2] = -((sole-heel)@foot[2]).min()+(0 if contact else .035*scale*np.sin(np.pi*((u+.5*(s<0))%1-.6)/.4)**2)
        delta = target-j["pelvis"]-R["pelvis"]@(hip-j["pelvis"])-shift
        a,c = np.linalg.norm(knee-hip),np.linalg.norm(heel-knee)
        shift[2] = min(shift[2],delta[2]+np.sqrt(max(0,(a+c)**2-delta[:2]@delta[:2]))-.002)
        legs.append((suffix,s,hip,knee,heel,foot,delta,a,c))
    for suffix,s,hip,knee,heel,foot,d,a,c in legs:
        d -= [0,0,shift[2]]
        m = (d@d+a*a-c*c)/(2*d@d)
        bend = norm(np.cross(d,np.cross([.16*s,-1,0],d)))
        upper = m*d+bend*np.sqrt(max(0,a*a-m*m*(d@d)))
        thigh = frame(upper,[1,0,0])@frame(knee-hip,[1,0,0]).T
        calf = frame(d-upper,[1,0,0])@frame(heel-knee,[1,0,0]).T
        R["thigh"+suffix],R["calf"+suffix],R["foot"+suffix] = R["pelvis"].T@thigh,thigh.T@calf,calf.T@foot
        arm,elbow,wrist = (j[a+suffix] for a in ("upperarm","lowerarm","hand"))
        swing = s*walk*18*np.cos(phase-.25)
        reach = turn.get("upperarm"+suffix,(0,0,0))
        R["clavicle"+suffix] = rotate(y=.23*reach[1],z=-s*(.15*swing+.16*abs(reach[0])))
        A = rotate(swing-lean,s*(-8-6*wide-9*child))@frame([0,0,-1],[1,0,0])@frame(elbow-arm,[1,0,0]).T
        B = rotate(swing-lean-12-9*walk,s*(-4-6*wide))@frame([0,0,-1],[1,0,0])@frame(wrist-elbow,[1,0,0]).T
        R["upperarm"+suffix],R["lowerarm"+suffix] = A,A.T@B
        palm = j["middle_01"+suffix]-wrist
        across = j["index_01"+suffix]-j["pinky_01"+suffix]
        R["hand"+suffix] = B.T@rotate(swing-lean-10-9*walk)@frame([0,0,-1],[0,-1,0])@frame(palm,across).T
        if suffix[1:] in aim:
            upper,lower,hand,edge = aim[suffix[1:]]
            A = frame(upper,[s,0,0])@frame(elbow-arm,[s,0,0]).T
            B = frame(lower,[0,0,1])@frame(wrist-elbow,across).T
            R["upperarm"+suffix],R["lowerarm"+suffix] = A,A.T@B
            R["hand"+suffix] = B.T@frame(hand,edge)@frame(palm,across).T
        curl = grip.get(suffix[1:],"relaxed") if isinstance(grip,dict) else grip
        curls = GRIP[curl] if isinstance(curl,str) else curl
        if len(curls)!=5: raise ValueError("Give five curls from thumb to little finger or try fist")
        for i,(finger,f) in enumerate(zip(("thumb","index","middle","ring","pinky"),curls)):
            axis = norm(-s*frame(palm,across)[:,0] if i else np.cross(across,palm))
            rot = Rotation.from_rotvec(np.radians([66,92,62] if i else [12,22,28])[:,None]*axis*f).as_matrix()
            if i: rot[0] = Rotation.from_rotvec(norm(np.cross(across,palm))*np.radians((i-2)*(-3+2*f))).as_matrix()@rot[0]
            else: rot[0] = Rotation.from_rotvec(norm(palm)*s*f*1.38).as_matrix()@rot[0]
            for h,r in enumerate(rot): R[f"{finger}_0{h+1}"+suffix] = r
    if set(turn)-j.keys(): raise ValueError("Use a bone from describe body such as upperarm_l")
    for bone,r in turn.items(): R[bone] = rotate(*r)@R.get(bone,np.eye(3))
    bones = kit().bones
    M = np.array([R.get(b,np.eye(3)) for b in bones])
    origin = np.array([j[b] for b in bones])
    T = origin-(M@origin[:,:,None])[:,:,0]
    T[0] += shift
    for i,h in enumerate(kit().parent):
        if h>=0: T[i],M[i] = M[h]@T[i]+T[h],M[h]@M[i]
    return M,T


def skin(b,M,T):
    # Dual quaternions keep the diameter of a turning wrist.
    r = Rotation.from_matrix(M).as_quat(canonical=True)
    for i,h in enumerate(kit().parent):
        if h>=0 and r[i]@r[h]<0: r[i]*=-1
    d = np.column_stack((T*r[:,3:]+np.cross(T,r[:,:3]),-(T*r[:,:3]).sum(1)))
    q = b.skin@np.column_stack((r,d))
    q /= np.linalg.norm(q[:,:4],axis=1,keepdims=True)
    v,w,x,y = q[:,:3],q[:,3:4],q[:,4:7],q[:,7:]
    p = b.points+w*x-y*v+np.cross(v,x+2*(np.cross(v,b.points)+w*b.points))
    # Let the inside of a fold shorten. A rigid blend balloons at the armpit.
    i = b.fold
    A = (b.skin[i]@M.reshape(-1,9)).reshape(-1,3,3)
    linear = (A@b.points[i,:,None])[:,:,0]+b.skin[i]@T
    p[i] += .72*(linear-p[i])
    for _ in range(3): p[i] += b.relax*(b.around@p-p[i])
    return p


def cut(p,attr,t,d):
    # A triangle across the hem has one corner alone. Cut both edges from there.
    inside = d[t]>=0
    count = inside.sum(1)
    split = (count==1)|(count==2)
    one = count[split]==1
    row = t[split]
    a,b,c = np.take_along_axis(row,(np.argmax(inside[split]==one[:,None],1)[:,None]+np.arange(3))%3,1).T
    i,j = np.tile(a,2),np.r_[b,c]
    f = (d[i]/(d[i]-d[j]))[:,None]
    u,v = np.arange(len(p),len(p)+len(i)).reshape(2,-1)
    def extend(x): return np.vstack((x,x[i]+f*(x[j]-x[i])))
    return extend(p),extend(attr),np.vstack((t[~split],np.c_[a,u,v],np.c_[u,b,c],np.c_[u,c,v])),np.r_[count[~split]==3,one,~one,~one]


class Body(SimpleNamespace):
    @cached_property
    def tree(self): return cKDTree(self.points)

    def distance(self,points):
        """Signed distance near the cloth, in metres. Project on the nearest tangent plane."""
        _,i = self.tree.query(points)
        return ((points-self.points[i])*self.normals[i]).sum(-1)

    def join(self,ring):
        """Append another neck rim in winding order. Returns points, triangles and smooth normals."""
        p = np.vstack((self.points,ring))
        t = np.vstack((self.triangles,seam(p,self.ring,np.arange(len(self.points),len(p)))))
        return p,t,normals(p,t)

    def pose(self,u=0,*,walk=False,turn=None,grip="relaxed",aim=None):
        """One turn of a walk or a quiet breath. Add local XYZ degrees by bone. Grip takes five curls from thumb to little finger, or l and r rows. For aim give l or r four directions along the upper arm, forearm, fingers and toward the index finger."""
        M,T = skeleton(self,u,walk,turn or {},grip,aim or {})
        p = skin(self,M,T)
        if walk: p[:,2] += self.soft*np.sin(4*np.pi*u-.9)
        j = dict(zip(kit().bones,(M@np.array(list(self.joints.values()))[:,:,None])[:,:,0]+T))
        floor = p[self.feet,2].min() if self.feet.any() else 0
        p[:,2] -= floor
        for pos in j.values(): pos[2] -= floor
        n = normals(p,self.triangles)
        if self.neighbours is not None:
            # Accentuate the small changes in slope across a nail, knuckle or tendon.
            n = norm(n+self.fine*(n-self.neighbours@n))
        return Body(hems=self.hems,points=p,triangles=self.triangles,normals=n,joints=j,uv=self.uv,
                    weights=self.weights,ring=self.ring,cloth=self.cloth,who=self.who,frames=M,pixels=self.pixels)

    def parts(self,color,skin):
        from .sculpt import Figure, pigment, SKIN, FABRIC
        p,t,attr = self.points,self.triangles,np.column_stack((self.uv,self.normals,self.hems))
        if self.pixels>1400: p,attr,t = subdivide(p,attr,t)
        p,attr,t,fabric = cut(p,attr,t,attr[:,5])
        bare,t = t[~fabric],t[fabric]
        if self.who["age"]<18: p,attr,t,pants = cut(p,attr,t,attr[:,6])
        else: pants = np.zeros(len(t),bool)
        for faces,dye,label,kind in ((t[~pants],color,"",FABRIC),(t[pants],"#233246",".pants",FABRIC),(bare,skin,".skin",SKIN)):
            if not len(faces): continue
            ids,f = np.unique(faces,return_inverse=True)
            surface = np.empty((len(ids),6),"f4")
            surface[:,:3],surface[:,3:5],surface[:,5] = pigment(dye),attr[ids,:2]*2200,kind
            yield label,Figure(p[ids],norm(attr[ids,2:5]),surface,f.ravel().astype("u4"))

    def draw(self,s,color="#355064",pos=(0,0,0),*,name="body",skin="#b67953",heading=0):
        """Draw a smooth suit in a Python shot. Pass head=True to body for the fitting head."""
        for label,mesh in self.parts(color,skin):
            s.add(mesh,pos=pos,rot=(0,0,heading),name=name+label)


def body(who=None,*,pixels=1080,head=False):
    """Start with athlete, stocky, toddler or a row. Give seed, age in years, weight in kg, height, waist, shoulder, inseam and shoe in cm.
    Sex runs from 0 to 1, as do muscle and proportions. Ancestry takes three shares. Set arms as a ratio, hump in cm, shift by bone in XYZ cm or missing to a list of bones.
    Pixels is the tallest projection in this shot. Points, normals, triangles, uv, weights, joints and ring share the same rest frame."""
    k = kit()
    q,h = sample({} if who is None else who)
    p = shape(k,q,h)
    j = fit(k,p,q)
    t = np.vstack((k.t,seam(p,k.ring,k.collar))) if head else k.t[~k.head[k.t[:,0]]]
    for bone in q.get("missing",[]):
        if bone not in k.bones: raise ValueError("Try a bone from describe body such as calf_l")
        skip = np.array([n==bone for n in k.bones])
        for i,parent in enumerate(k.parent): skip[i] |= parent>=0 and skip[parent]
        keep = k.weights[:,skip].sum(1)<.6
        cut = t[keep[t].sum(1)==2]
        rim = np.vstack([cut[:,[d,(d+1)%3]][~keep[cut[:,d-1]]] for d in range(3)])
        t = t[keep[t].all(1)]
        if len(rim):
            start = rim[0,0]
            fan = np.column_stack((rim,np.full(len(rim),start)))
            t = np.vstack((t,fan[(rim!=start).all(1)]))
    # Each coarser point survives the previous collapse. Slide into place before dropping the triangles.
    weights = k.weights
    for limit,target in ((700,k.mid),(240,k.far)):
        if pixels>=limit: break
        if pixels>limit*.6:
            mix = (limit-pixels)/(.4*limit)
            p[:len(target)] += (p[target]-p[:len(target)])*mix
            weights = (1-mix)*k.weights+mix*k.weights[target]
            break
        t = target[t]
        t = t[(t!=np.roll(t,1,1)).all(1)]
    ids,t = np.unique(t,return_inverse=True)
    t = t.reshape(-1,3)
    v = p[ids]
    w = weights[ids]
    soft = np.exp(-((k.v[ids,2]-.09)/.14)**2)*np.clip((q["bmi"]-19)/20,0,1)*.009
    soles = {b:p[(k.v[:,2]<-.69)&(k.v[:,0]*s>0)] for b,s in SIDE}
    near = (~k.cloth[ids]&~k.head[ids])[:,None]*np.clip((pixels-650)/1800,0,.45)
    edge = t.ravel()
    neighbours = csr_matrix((1/np.bincount(edge)[edge],(edge,np.roll(t,-1,1).ravel()))) if near.any() else None
    x,y,z = k.v[ids].T
    wrist = (.43-abs(x))*.5+(y+.176)*.7+(z-.245)*.5
    cuff = np.where(abs(x)>.32,wrist+.014,z+.678)
    cuff[k.head[ids]] = -.02
    hems = np.c_[cuff,np.minimum(.16-z,.24-abs(x))]
    fold = np.flatnonzero((w[:,[3,4,5,6,13,14,17,18,19,20]].sum(1)>.02)&(w.max(1)<.999))
    around = csr_matrix((1/np.bincount(edge)[edge],(edge,np.roll(t,-1,1).ravel())),shape=(len(v),len(v)))[fold]
    relax = np.minimum(.48,2*(1-w[fold].max(1)))[:,None]*min(1,pixels/650)
    return Body(fold=fold,around=around,relax=relax,hems=hems,points=v,pixels=pixels,fine=near,neighbours=neighbours,triangles=t,normals=normals(v,t),joints=j,uv=k.uv[ids],weights=w,ring=np.searchsorted(ids,k.ring),
                cloth=k.cloth[ids],who=q,skin=csr_matrix(w),feet=k.v[ids,2]<-.69,soles=soles,soft=soft)


def stride(people,keys=24):
    """Bake one walk for a row of bodies at the same detail. Call the result with a phase per person for points and normals."""
    def loop(b):
        frames = [b.pose(i/keys,walk=True) for i in range(keys)]
        return np.array([[f.points,f.normals] for f in frames],"f4")
    data = np.stack([loop(b) for b in people])
    def at(u):
        t = np.asarray(u)%1*keys
        i = np.arange(len(data))
        j = t.astype(int)%keys
        a,b = data[i,j],data[i,(j+1)%keys]
        p,n = (a+(b-a)*np.asarray(t%1,"f4").reshape(-1,1,1,1)).transpose(1,0,2,3)
        return p,norm(n)
    return at
