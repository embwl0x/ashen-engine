"""A draw from ICT-FaceKit, in cm. Measures are changes in proportion, independent of skull size."""
from functools import cache, lru_cache
import json
from pathlib import Path
import numpy as np

from . import clay, human
from .sculpt import pigment, rotate

# Multi-PIE 68. The first point on each cornea is its forward pole.
L = [1225,1888,1052,367,1719,1722,2199,1447,966,3661,4390,3927,3924,2608,3272,4088,3443,
     268,493,1914,2044,1401,3615,4240,4114,2734,2509,978,4527,4942,4857,1140,2075,1147,4269,3360,
     1507,1542,1537,1528,1518,1511,3742,3751,3756,3721,3725,3732,5708,5695,2081,0,4275,6200,6213,
     6346,6461,5518,5957,5841,5702,5711,5533,6216,6207,6470,5517,5966]
# Back, forehead, crown, helix, lobe, pinna, mid-cheek and cheekbone.
L += [10294,8315,10527,8441,7036,6865,2270,4346]
MEASURES = dict(jaw=[12,4,0],cheeks=[14,2,0],length=[27,8,2],nose=[35,31,0],noseLength=[27,33,2],
    spacing=[42,39,0],open=[37,41,2],lips=[51,57,2],mouth=[54,48,0],tip=[31,30,1],chin=[57,8,2],
    chinFront=[33,8,1],chinWidth=[9,7,0],ridge=[27,21,1],tilt=[36,39,2],arch=[19,37,2],
    cheekHeight=[75,4,2],cheekFront=[2,75,1],bite=[33,51,1],angle=[2,4,2],bridge=[39,28,1],
    root=[39,27,1],wings=[35,31,0],orbit=[37,19,1],fold=[37,38,2],width=[16,0,0],full=[3,74,1],
    smile=[48,62,2],asymmetry=[48,54,2],forehead=[70,27,2],slope=[69,27,1],depth=[68,27,1],
    ear=[71,72,2],flare=[73,16,0])

FEEL = dict(rest={},joy=dict(smile=.81,cheekSquint=.46,jawOpen=.18,mouthUpperUp=.28),
    tired=dict(blink=.41,browInnerUp=.23,jawOpen=.07,mouthFrown=.22),
    surprise=dict(brows=.92,eyeWide=.82,jawOpen=.47,mouthFunnel=.39),
    anger=dict(brows=-.96,noseSneer=.53,eyeSquint=.54,mouthPress=.7),
    sad=dict(browInnerUp=.92,mouthFrown=.93,blink=.18,mouthShrugLower=.43),
    fear=dict(browInnerUp=1,eyeWide=.74,mouthStretch=.77,jawOpen=.28),
    disgust=dict(noseSneer=.9,mouthUpperUp_L=.7,brows=-.57,eyeSquint=.65),
    doubt=dict(browOuterUp_L=.96,browDown_R=.68,mouthLeft=.72,eyeSquint_R=.59),
    grin=dict(smile=1,eyeSquint=.58,mouthUpperUp=.5,mouthLowerDown=.25,jawOpen=.22),
    pout=dict(mouthPucker=.78,browDown=.29),wink=dict(eyeBlink_R=1,smile=.38,mouthSmile_R=.44,browOuterUp_L=.54))


@cache
def kit():
    with np.load(Path(__file__).with_suffix(".npz")) as f:
        b,t,I = f["base"],f["tri"].astype("i4"),f["modes"]*f["scale"]
        # The file is sparse. Dense rows avoid a scatter for each active muscle.
        moves = {}
        for k in f.files[6:-2]:
            row = f[k]
            moves[k] = np.zeros_like(b)
            moves[k][row[:,0]] = row[:,1:]/4000
    # Remove the common magnification and centre each draw at eye height.
    for v in (b[None],I):
        v -= v[:,[21451,23021]].mean(1,keepdims=True)
    area = np.r_[L[:68],10527,10294]
    size = np.einsum("ijk,jk->i",I[:,area],b[area])/(b[area]**2).sum()
    I -= size[:,None,None]*b
    b += np.array([0,-8.55,human.EYES],"f4")
    return b,I,t,moves


@cache
def detail(key):
    with np.load(Path(__file__).with_suffix(".npz")) as f: return f[key]


@cache
def rim():
    b,_,t,_ = kit()
    t = t[:22288]
    e = np.concatenate([t[:,[i,i-2]] for i in range(3)])
    edge,n = np.unique(np.sort(e,axis=1)@[len(b),1],return_counts=True)
    ids = edge[n==1]
    v = np.unique(np.r_[ids//len(b),ids%len(b)])
    return v[b[v,2]<145]


def weights(w):
    from .face import FACE
    from .schema import Problem
    b,I,_,_ = kit()
    seed = w["seed"]
    z = np.random.default_rng(seed).normal(size=len(I))*w.get("spread",1.24)
    young = np.clip((18-w["age"])/15,0,1)
    sex = (w["male"]-.5)*(1-young)
    want = dict(jaw=2.6*sex-1.45*young,chinWidth=2*sex-young,ridge=2.3*sex-young,
                open=-.8*sex+.65*young,lips=-1.1*sex-.66*np.clip((w["age"]-34)/51,0,1),noseLength=sex-1.6*young)
    explicit = {k:(v-FACE[k][0])/FACE[k][2] for k,v in w["face"].items() if k in MEASURES}
    explicit.update(w.get("wish",{}))
    rows,values,errors = [],[],[]
    for k,v in (want|explicit).items():
        if isinstance(v,(list,tuple)): a,c,axis,v = v
        elif k in MEASURES: a,c,axis = MEASURES[k]
        else: raise Problem("who.wish."+k,"Give [landmark,landmark,axis,spreads] or try describe wish")
        if a not in range(len(L)) or c not in range(len(L)) or axis not in range(3):
            raise Problem("who.wish."+k,"Give two landmarks 0–75 and axis 0, 1 or 2, such as [12,4,0,2]")
        row = I[:,L[int(a)],int(axis)]-(I[:,L[int(c)],int(axis)] if a!=c else 0)
        if not np.any(row): raise Problem("who.wish."+k,"Those landmarks move together on this axis. Try [12,4,0,2].")
        rows.append(row/np.linalg.norm(row))
        values.append((-1.8 if v in ("short","narrow","low","thin","small") else 1.8) if isinstance(v,str) else v)
        errors.append(w.get("tolerance",.38) if k in explicit else 1.22)
    for points in w.get("_photos",[]):
        from .match import seat
        home = marks(b)
        keys = sorted(points.keys() & home.keys())
        if len(keys)<5: continue
        at = np.array([home[k] for k in keys])
        pixels = np.array([points[k] for k in keys])
        view = seat(at,pixels,136,at.mean(0))
        scale = np.exp(view.v[3])
        modes = np.array([[m[k] for k in keys] for m in map(marks,I)])
        rows.extend(np.einsum("nij,knj->nik",view.slope(at)[0],modes).reshape(-1,len(I))/scale)
        values.extend(((pixels-view(at))/scale).ravel())
        errors.extend([.14]*(2*len(keys)))
    M = np.asarray(rows,float)
    # Solve in mode space even for hundreds of picture marks.
    scale = 1/np.maximum(errors,1e-6)
    A = M*scale[:,None]
    z += np.linalg.lstsq(np.vstack((A,np.eye(len(z)))),np.r_[(values-M@z)*scale,np.zeros_like(z)],rcond=None)[0]
    if blend:=w.get("blend"):
        from .cast import resolved
        from .cast.people import person
        other,u = blend
        z += u*(weights(resolved(person(other,0),0))-z)
    return z.astype("f4")


def shape(w,m):
    b,I,_,_ = kit()
    age,sex = w["age"],w["male"]
    young,old = np.clip([(18-age)/15,(age-34)/51],0,1)
    weight = w.get("weight",(w["build"]-1)*4+(w["waist"]-1)*2)
    def blend(v,u):
        i = min(len(v)-2,int(u))
        return v[i]+(u-i)*(v[i+1]-v[i])
    v = blend(detail("ages"),np.interp(age,[1,10,22,80],range(4)))
    v = blend(blend(v,sex),np.clip(w["body"]["muscle"]*2,0,2))
    gain = blend(v,np.clip(weight*(1-.54*young)+1+.32*young,0,2)).astype("f4")
    p = b+(weights(w)@I.reshape(len(I),-1)).reshape(b.shape)*(1-.33*young)
    p += (gain@detail("growth").reshape(len(gain),-1)).reshape(b.shape)
    x,y,z = (b-[0,0,human.EYES]).T
    front = np.clip((-y-1)/4,0,1)
    ear = np.clip((abs(x)-6.8)/1.42,0,1)*np.exp(-((z+1)/4)**4-((y-.8)/3)**4)
    p[:,0] += np.sign(x)*ear*(.41*m["point"]-.58)
    p[:,2] += ear*(m["point"]*np.clip((z+1)/2,0,1)+.13*old*(z+1))
    # The cords converge above the hollow between the collarbones.
    throat = np.maximum(human.smooth_(-7,-13,z)*human.smooth_(-8,-4,y),human.smooth_(-12,-17,z))
    r = np.hypot(p[:,0],p[:,1]-1.6)
    width = 4.25+.64*sex-.75*young+.56*np.clip(weight,-1,1)+.048*(z+13)**2
    cord = np.exp(-((abs(x)-.37*(z+17))/.64)**2)
    pit = np.exp(-(x/1.6)**2-((z+16)/2)**2)
    width += (.32*cord-.59*pit)*human.smooth_(1,-2,y)
    narrow = throat*(1-width/np.maximum(.1,r))
    p[:,0] *= 1-narrow
    p[:,1] += (1.6-p[:,1])*narrow
    p[:,2] -= throat**2*(4+np.maximum(0,p[:,2]-b[:,2]))
    # The back of the bust ends much higher than the front. Tuck the entire rim under cloth.
    p[rim(),2] = np.minimum(p[rim(),2],132)
    p[rim(),:2] *= .84
    # The lip seam is slightly open on the neutral mesh.
    distance = np.maximum(0,p[L[62],2]-p[L[66],2])
    p[:,2] -= (.035+.5*distance)*np.tanh((z+6.96)*16)*np.exp(-((z+6.96)/.63)**2-(x/2.34)**4)*front
    p[:,1] += old*creases()
    p[:,2] -= .41*old*np.exp(-((abs(x)-4.7)/2)**2-((z+4)/2.4)**2)*front
    if w.get("shift"):
        from .match import shifted
        from .schema import Problem
        home = marks(p)
        if set(w["shift"])-home.keys(): raise Problem("who.shift","Choose "+", ".join(home))
        p = shifted(p[:9409:3],home,w["shift"])(p).astype("f4")
    return p


@cache
def creases():
    x,y,z = (kit()[0]-[0,0,human.EYES]).T
    lines = .14*np.cos(6*z+.15*x*x)*np.exp(-((z-4.3)/1.32)**2-(x/5)**4)
    lines += .095*np.cos(10*z+.65*x*x)*np.exp(-((abs(x)-5.1)/.95)**2-(z/.85)**2)
    lines += .16*np.exp(-((abs(x)-2.17+.43*(z+5.4))/.31)**2-((z+5.7)/1.94)**2)
    return (lines*np.clip((-y-2)/3,0,1)).astype("f4")


def feeling(value):
    from .schema import Problem
    q = dict(like=value) if isinstance(value,str) else value.copy()
    name = q.pop("like","rest")
    if name not in FEEL: raise Problem("who.feel", "Give a row such as {smile:0.6} or "+", ".join(FEEL))
    return FEEL[name]|q


def expression(w,t):
    from .portrait import mouth_at
    value = w.get("feel",{})
    if isinstance(value,(list,tuple)):
        i = np.searchsorted([v[0] for v in value],t)
        a,b = value[max(0,i-1)],value[min(i,len(value)-1)]
        u = human.smooth_(a[0],b[0],t) if b[0]>a[0] else 0
        x,y = feeling(a[1]),feeling(b[1])
        q = {k:x.get(k,0)*(1-u)+y.get(k,0)*u for k in x.keys()|y.keys()}
    else: q = feeling(value)
    seed = w["seed"]
    beat = t+.81*seed
    blink = np.clip(1-abs(beat%(2.6+.15*(seed%6))-.93)/.101,0,1)
    q.setdefault("blink",blink)
    q.setdefault("smile",.095+w.get("mood",0)*.48+.017*np.sin(beat*2.1))
    q.setdefault("brows",.021*np.sin(beat*2.6))
    if "speech" in w or "mouth" in w or w.get("together"):
        a,r,e,l = w.get("mouth") or mouth_at(w.get("speech"),t)
        if w.get("together") and "speech" not in w and "mouth" not in w: a = max(0,np.sin(t*2+seed))*(.21+.19*np.sin(t*23+seed))
        q.update(jawOpen=.49*a,mouthFunnel=.62*r,mouthPucker=.34*r,mouthUpperUp=.46*e,
                 mouthLowerDown=.22*e,mouthStretch=.21*e,tongue=l)
    smile,brow = q.pop("smile"),q.pop("brows")
    q.setdefault("mouthSmile",max(0,smile))
    q.setdefault("mouthFrown",max(0,-smile))
    q.setdefault("browInnerUp",max(0,brow))
    q.setdefault("browOuterUp",max(0,brow))
    q.setdefault("browDown",max(0,-brow))
    q.setdefault("eyeBlink",q.pop("blink"))
    return q


def motion(w,p,t,lead=0):
    from .schema import Problem
    moves = kit()[3]
    q = expression(w,t)
    d = np.zeros_like(p)
    d[:,1] = creases()*(.54*q.get("mouthSmile",0)+.48*q.get("browInnerUp",0))
    if lift:=q.pop("tongue",0):
        x,y,z = kit()[0][14062:17039].T
        tip = np.clip((2.2-abs(x))*.8,0,1)*np.clip((-y-5)/2,0,1)*np.clip((153-z)*1.5,0,1)
        d[14062:17039] += (lift*tip)[:,None]*[0,-.27,1.35]
    for sign,side,i in ((1,"_L",21451),(-1,"_R",23021)):
        eye = slice(i,i+770)
        yaw = q.get("right",0)+lead+1.6*np.tanh(6*np.sin(t*3+w["seed"]))-sign*1.7
        up = q.get("up",0)+.94*np.sin(4*t+w["seed"])-1.1
        yaw += sign*24*(q.get("eyeLookOut"+side,0)-q.get("eyeLookIn"+side,0))
        up += 20*(q.get("eyeLookUp"+side,0)-q.get("eyeLookDown"+side,0))
        axis = p[eye]-p[i]-[0,1.59,0]
        dilate = q.get("PupilDilate"+side,q.get("PupilDilate",0))
        if dilate:
            radius = np.linalg.norm(axis[:,[0,2]],axis=1)
            d[eye] = axis*[1,0,1]*(dilate*.63*np.clip(2-radius/.32,0,1))[:,None]
        d[eye] += axis@(rotate(-up,0,yaw)-np.eye(3)).T
        q.setdefault("eyeLookUp"+side,.55*max(0,up/20))
        q.setdefault("eyeLookDown"+side,.55*max(0,-up/20))
    for k,v in q.items():
        if k in ("right","up"): continue
        for name in ([k] if k in moves else [k+"_L",k+"_R"]):
            if name not in moves: raise Problem("who.feel."+k,"Try smile or a shape from describe feel")
            if v:
                d += float(v)*moves[name]
    return d


@cache
def cut(j):
    from .cast import cluster
    from scipy.sparse import csr_matrix,eye
    b,_,t,_ = kit()
    if j>=2:
        # Include socket walls. Otherwise the eyes become holes in a small silhouette.
        end = 14062
        skin = t[t.max(1)<end]
        ids,_,t = cluster(b[:end],clay.normals(b[:end],skin),skin,(1.04,3.12)[j-2])
        return ids,t.reshape(-1,3),None
    end = 11248
    skin = t[t.max(1)<end]
    # Keep socket triangles attached to the lips and lids. An iris is shaded through the cornea.
    take = np.r_[0:21451,21451:22221,23021:23791,24591:24999]
    slot = np.full(len(b),-1,"i4")
    slot[take] = np.arange(len(take))
    t = slot[t]
    t = t[t.min(1)>=0]
    if j:
        # Keep eye, lip and socket edges separate while merging subpixel triangles.
        groups = np.searchsorted([11248,14062,17039,19247,21451,23021,24591],take,side="right")
        p = b[take].copy()
        p[:,0] += 40*groups
        # A closed lip or lid must still be able to open.
        x,y,z = (b[take]-[0,0,human.EYES]).T
        seam = (take<end)&(y<-5)&(((abs(x)<3.3)&(abs(z+7)<1.2))|((abs(abs(x)-3)<2)&(abs(z)<1)))
        p[seam,0] = 400+take[seam]
        ids,_,t = cluster(p,clay.normals(b[take],t),t,.56)
        return take[ids],t.reshape(-1,3),None
    # Smooth the outside once, reusing the same linear map on each expression.
    e = np.concatenate([skin[:,[i,i-2]] for i in range(3)])
    edge,k = np.unique(np.sort(e,axis=1)@[end,1],return_inverse=True)
    a,c = edge//end,edge%end
    mid = k.reshape(3,-1).T+len(take)
    fine = [np.column_stack((skin[:,i],mid[:,i],mid[:,i-1])) for i in range(3)]
    rows,cols = np.r_[a,c],np.r_[c,a]
    N = len(take)
    adj = csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(N,N))
    smooth = eye(N)+.43*(adj-eye(N).multiply(adj.sum(1))).multiply(1/np.maximum(1,adj.sum(1)))
    from scipy.sparse import vstack
    M = csr_matrix((np.full(len(rows),.5),(np.tile(np.arange(len(a)),2),rows)),shape=(len(a),N))
    return take,np.vstack([*fine,mid,t[len(skin):]]),vstack((smooth,.5*M+.5*M@smooth)).astype("f4").tocsr()


def fur(p,w,m,j,add):
    from scipy.spatial import cKDTree
    from .strands import ribbons
    rng = np.random.default_rng(w["seed"])
    b = kit()[0][:9409]
    front = np.flatnonzero(b[:,1]<-5)
    tree = cKDTree(b[front][:,[0,2]])
    count = (620,180)[j]
    sign = rng.choice([-1,1],count)
    a = rng.uniform(1.13,5.61,count)
    height = 1.62+.28*np.sin((a-1.8)*1.17)+.45*(m["arch"]-1)
    height += rng.normal(0,.135,count)*np.clip(m["brow"],.45,2)*(1.4-.16*a)
    root = np.column_stack((sign*a,height+human.EYES))
    end = root+np.column_stack((sign*rng.uniform(.32,.78,count),.16-.10*(a-2)+rng.normal(0,.1,count)))
    line = np.linspace(root,end,6,axis=1)
    dist,near = tree.query(line,4)
    weight = 1/np.maximum(.015,dist)**2
    weight /= weight.sum(2,keepdims=True)
    ids = front[near]
    path = (p[ids]*weight[:,:,:,None]).sum(2)
    path[:,:,[0,2]] += line-(b[ids]*weight[:,:,:,None]).sum(2)[:,:,[0,2]]
    path[:,:,1] -= [.015,.052,.067,.07,.06,.042]
    # Lashes fan away from the skin. Carry their roots with the lid during a blink.
    guide = detail("lashes")
    row = rng.integers(0,len(guide),count//3)
    u = rng.uniform(1,17,len(row))
    a,c = guide[row,u.astype(int)],guide[row,u.astype(int)+1]
    lash = p[a]+(p[c]-p[a])*(u%1)[:,None,None]
    lash = lash[:,:1]+(lash-lash[:,:1])*rng.uniform(.43,.9,(len(row),1,1))*np.where(row%6<3,1,.59)[:,None,None]
    f = ribbons(np.vstack((path,lash)),(.014,.028)[j],np.minimum([.055,.036,.029],w["hair"]["tone"])[None])
    add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5],f.normals)
    return np.repeat(np.r_[ids[:,:,0].ravel(),np.where((u%1)[:,None]>.5,c,a).ravel()],2)


def fit_roots(p,m,rings):
    """Sample both skulls along each root's radius. Let long loose ends return to the old fall."""
    from scipy.spatial import cKDTree
    from .cast.skin import kept
    origin = np.array([0,.8,human.EYES+1],"f4")
    q = p.reshape(-1,2*rings,3)
    root = q[:,0]-origin
    ray = root/np.maximum(.1,np.linalg.norm(root,axis=1,keepdims=True))
    def radius(v):
        shell = v[(v[:,2]>149)&(abs(v[:,0])<7.95)]-origin
        r = np.linalg.norm(shell,axis=1)
        d,i = cKDTree(shell/r[:,None]).query(ray,6)
        return np.mean(r[i],axis=1)
    lift = radius(m["_vault"])-radius(kept("v1")[:,:3])
    fall = human.smooth_(141,154,q[:,:,2])
    q += (ray*lift[:,None])[:,None]*fall[:,:,None]
    return p


def face(w,m,j,add):
    from .schema import Problem
    for k in ("speech","feel"):
        keys = w.get(k)
        if isinstance(keys,(list,tuple)):
            times = [q["at"] if k=="speech" else q[0] for q in keys]
            if times[0]<0 or any(a>=b for a,b in zip(times,times[1:])):
                raise Problem("who."+k,"Give increasing times in seconds starting at zero or later")
    b,_,tris,_ = kit()
    p = shape(w,m)
    # Cut the hat and comb for this vault.
    vault = p[:11248]-[0,0,human.EYES]
    cap = vault[(vault[:,2]>2)&(abs(b[:11248,0])<7.64)]
    m.update(width=np.ptp(cap[:,0])/14.6,depth=np.ptp(cap[:,1])/18.6,forehead=cap[:,2].max()/10.8,slope=1)
    brow = (vault[:,2]>.3)&(vault[:,2]<2.6)&(abs(vault[:,0])<5)
    m.update(_vault=p[:11248],spacing=(p[21451,0]-p[23021,0])/6.7,_brow=vault[brow,1].min())     # glasses sit in front of these eyes
    hair,skin = w["hair"],w["skin"]
    take,t,M = cut(j)
    def fit(a): return a if M is None else M@a
    home = b[take]-[0,0,human.EYES]
    x,y,z = home.T
    a = abs(x)
    rgb = np.tile(pigment(skin["color"]),(len(take),1))
    kind = np.full(len(take),-9.,"f4")
    outer = take<11248
    rgb[outer] *= detail("shade")[take[outer],None]
    if hair.get("length",8):
        edge = human.above_line(home)-human.retreat(home,hair.get("hairline",0),hair["recession"])
        shade = human.smooth_(0,1.25,edge)*min(.97,hair.get("density",1))*(z>-7)
        rgb += (hair["tone"]-rgb)*shade[:,None]
    beard = max(hair["stubble"],.8 if hair.get("beard") else 0)
    color = pigment(hair["beardColor"]) if "beardColor" in hair else np.array(hair["tone"])*(.57 if hair.get("beard") else .09)
    rgb += (np.minimum(color,rgb)-rgb)*(.67*beard*human.shaved(home))[:,None]
    old = m["age"]
    lip = ((a/2.53)**2+((z+7.04+.15*np.exp(-((a-.68)/.48)**2))/.91)**2<1.03)&(y<-8.9)
    rgb[lip] = pigment(skin["makeup"]) if "makeup" in skin else rgb[lip]*[.86,.52,.57]
    kind[lip] = -9.19
    brow = 1.62+.28*np.sin((a-1.8)*1.17)+.45*(m["arch"]-1)
    shade = np.exp(-((z-brow)/(.27+.05*m["brow"]))**2-((a-3.32)/2.22)**6)*(y<-4)
    rgb += (np.minimum(hair["tone"],rgb)-rgb)*(.72*shade[:,None])
    well = np.exp(-((a-.86)/.53)**4-((z+4.23)/.43)**4)*(y<-9)*(y>-10.25)
    rgb *= (1-.86*well)[:,None]
    bag = np.exp(-((z+1.48-.16*(a-3)**2)/.21)**2-((a-3)/1.64)**4)
    fold = np.exp(-((a-2.21+.46*(z+5.4))/.24)**2-((z+5.7)/1.94)**2)
    rgb *= (1-(.12+.37*old)*(bag+fold)*(y<-5))[:,None]
    if j>=2:
        socket = np.exp(-((a-3.1)/1.65)**4-(z/.94)**2)
        brow = np.exp(-((a-3.15)/2)**4-((z-1.6)/.55)**2)
        rgb *= (1-(.47*socket+.36*brow)*(y<-5))[:,None]
        add(p[take],t,rgb,(False,[136,147,151],[1,2,2]),kind)
        if any(k in w for k in ("feel","speech","mouth")):
            return lambda time,lead: (motion(w,p,time,lead)[take],np.empty((0,3)))
        return
    if spots:=skin.get("spots",old*.44): rgb *= 1-spots*human.smooth_(.76,.96,human.grain(home/.27,w["seed"]))[:,None]
    if scar:=skin.get("scar"):
        d = ((x-scar[0]+.28*(z-scar[1]))/.13)**2+((z-scar[1])/max(.01,scar[2]))**2
        rgb += np.exp(-d)[:,None]*[.17,.061,.055]*(y<-4)[:,None]
    for mark in skin.get("paint",[]):
        d = np.linalg.norm((p[take]-[0,0,human.EYES]-mark["at"])/mark["size"],axis=1)
        rgb += (pigment(mark["color"])-rgb)*np.clip((1-d)*6,0,1)[:,None]
    rgb[take>=11248] = [.007,.001,.001]
    rgb[take>=14062] = [.075,.012,.012]
    rgb[take>=17039] = [.36,.29,.23]
    rgb[take>=24591] = pigment(skin["color"])*[.94,.59,.54]
    kind[take>=11248] = -9.3
    rgb[(take>=19247)&(take<21451)] *= .47
    eye = (take>=21451)&(take<24591)
    kind[eye],rgb[eye] = -10,pigment(w["face"]["eyes"])
    uv = np.zeros((len(take),2),"f4")
    pole = np.where(take[eye]<23021,21451,23021)
    uv[eye] = (p[take[eye]]-p[pole])[:,[0,2]]/w["face"]["iris"]
    rest = fit(p[take])
    n = clay.normals(rest,t)
    neutral = clay.normals(p[:11248],tris[:22288]).astype("f4")
    if j: n[outer] = neutral[take[outer]]
    add(rest,t,fit(rgb),(False,[136,147,151],[1,2,2]),fit(kind),fit(uv),n)
    roots = fur(p,w,m,j,add)
    if length:=hair.get("beard") or (.065 if beard>.25 and j==0 else 0):
        f = human.beard(None,(p[:11248],neutral,None,tris[:22288]),color,length=length,count=max(1,int(3700*beard)),seed=w["seed"])
        add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5]*[1,3 if length>.2 else 1.1],f.normals)
        from scipy.spatial import cKDTree
        step = 12 if length<.6 else 24
        roots = np.r_[roots,np.repeat(cKDTree(p[:11248]).query(f.positions[::step]*100)[1],step)]
    def play(time,lead,actor=w):
        d = motion(actor,p,time,lead)
        change = fit(d[take])
        dn = np.empty((0,3),"f4")
        if (not j or "feel" in actor or "speech" in actor or "mouth" in actor) and np.max(abs(d[:9409]))>.075:
            diff = clay.normals(p[:11248]+d[:11248],tris[:22288])-neutral
            dn = np.zeros((len(take),3),"f4")
            dn[outer] = diff[take[outer]]
            dn = fit(dn)
        return np.vstack((change,d[roots])),dn
    return play


@lru_cache(maxsize=12)
def parts(text):
    """The same surfaces for a speaking portrait or a sculpture, before the body bends."""
    from .cast import resolved
    from .cast.skin import comb
    from .cast.people import person
    w = resolved(person(json.loads(text),0),0)
    w["wear"] = []
    h = w["hair"]
    ink = pigment(h["color"][0] if isinstance(h["color"],list) else h["color"])
    h.update(ink=ink,tone=ink*(1-h["grey"])+np.array([.38,.36,.33])*h["grey"])
    m = dict(human.MEASURES,age=np.clip((w["age"]-34)/51,0,1),male=w["male"],build=w["build"],waist=w["waist"],
             blood=w["skin"]["blood"])|w["face"]|w["body"]
    out = []
    def add(p,t,c,bone,k,uv,n):
        s = np.column_stack((c,uv,np.broadcast_to(k,len(p)))).astype("f4")
        out.append((p,n,s,t.ravel().astype("u4")))
    play = face(w,m,0,add)
    if (hair:=comb(w,m,0,add)) is not None:
        out.append((hair.positions*100,hair.normals,hair.surface,hair.corners))
    return out,play,m


def speak(s,time,opts,seed,skin,hair,eyes,blink,gaze):
    from .portrait import mouth_at
    from .cast.people import person
    q = person(opts["head"],0)
    q.setdefault("seed",seed)
    q["skin"] = q["skin"]|dict(color=skin) if isinstance(q.get("skin"),dict) else skin
    if "jaw" in opts: q.setdefault("wish",{}).setdefault("jaw",opts["jaw"]*1.8)
    q.setdefault("hair",dict(color=hair,length=0 if opts.get("cut")=="none" else 8))
    q["face"] = dict(eyes=eyes)|q.get("face",{})
    pieces,play,m = parts(json.dumps(q))
    mouth = opts.get("mouth") or mouth_at(opts.get("speech"),time)
    feel = dict(smile=opts.get("smile",.08),brows=opts.get("brow",0),blink=blink,right=24*gaze[0],up=24*gaze[1])
    for side,sign in (("L",1),("R",-1)):
        feel["mouthSmile_"+side] = max(0,.49*sign*opts.get("smirk",0))
        feel["browOuterUp_"+side] = opts.get("brow_left" if sign>0 else "brow_right",0)
    d,dn = play(time,0,dict(seed=seed,feel=feel,mouth=mouth))
    for index,(p,n,attr,t) in enumerate(pieces):
        a = attr.copy()
        k = a[:,5].copy()
        a[:,5] = np.select([k<-11,k==-10,k<-9.15],[-3,-4,-2],-1)
        a[k!=-10,3:5] = (p[:,[0,2]]-.37*p[:,1:2])[k!=-10]*10
        if len(d):
            p,d = p+d[:len(p)],d[len(p):]
            if len(dn): n,dn = n+dn,()
        if not index:
            low = human.smooth_(146,143,p[:,2])*human.smooth_(-9,-5,p[:,1])
            p = p+(np.array([0,1,144])-p)*low[:,None]
        s.parts.append(((p-[0,0,human.EYES])*10,n,a,t))
    return list(mouth)


def marks(p):
    out = {k:p[L[i]] for i,k in ((27,"nose top"),(30,"nose tip"),(33,"nose base"),(51,"lip top"),
                                  (57,"lip bottom"),(62,"mouth top"),(66,"mouth bottom"),(8,"chin"))}
    out["forehead"] = p[L[69]]
    for side,ids in (("left",[42,45,44,46,22,24,26,35,54]),("right",[39,36,37,41,21,19,17,31,48])):
        names = ("eye inner","eye outer","eye top","eye bottom","brow inner","brow peak","brow outer","nose side","mouth corner")
        out.update({side+" "+name:p[L[i]] for i,name in zip(ids,names)})
        sign = 1 if side=="left" else -1
        for name,z in (("top",1.6),("bottom",-4.2)):
            out[side+" ear "+name] = p[np.argmin(((kit()[0][:9409]-[8*sign,1,human.EYES+z])**2).sum(1))]
    return out


def join(top,bottom):
    """Keep the two neck rings in winding order. Walk around both, advancing the nearer end."""
    sides,loops = [],[]
    for (p,n,s,t),sign,z in ((top,1,143.5),(bottom,-1,141)):
        t = t.reshape(-1,3)
        inside = (p[:,2]-z)*sign>0
        keep = inside[t].all(1)
        edge = t[~keep&(inside[t].sum(1)==2)]
        a = np.argmin(inside[edge],1)
        i = np.arange(len(a))
        step = dict(zip(edge[i,(a+1)%3],edge[i,(a+2)%3]))
        ring = [next(iter(step))]
        while step and (v:=step.pop(ring[-1],ring[0]))!=ring[0]: ring.append(v)
        # Keep landmark numbering above the join, including the ears.
        ids = np.union1d(t[keep].ravel(),np.arange(9409) if sign==1 else np.empty(0,int))
        t = np.searchsorted(ids,t[keep])
        loops.append(np.searchsorted(ids,ring))
        sides.append((p[ids],n[ids],s[ids],t.reshape(-1,3)))
    p,n,s = (np.vstack(pair) for pair in list(zip(*sides))[:3])
    # Never interpolate between two packed complexion seeds on a triangle.
    s[:,3:5] += 4*(np.floor(s[0,3:5]/4)-np.floor(s[:,3:5]/4))
    offset = len(sides[0][0])
    a,b = loops[0],loops[1][::-1]+offset
    b = np.roll(b,-np.linalg.norm(p[b]-p[a[0]],axis=1).argmin())
    arc = lambda r: np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[np.r_[r,r[0]]],axis=0),axis=1))]
    u,v = arc(a),arc(b)
    i = j = 0
    stitch = []
    while i<len(a) or j<len(b):
        x,y = a[i%len(a)],b[j%len(b)]
        if j==len(b) or i<len(a) and u[i+1]/u[-1]<v[j+1]/v[-1]:
            i += 1
            stitch.append([x,a[i%len(a)],y])
        else:
            j += 1
            stitch.append([x,b[j%len(b)],y])
    t = np.vstack((sides[0][3],sides[1][3]+offset,stitch)).astype("u4")
    neck = np.r_[a,b]
    # The two cuts have different spacing. Smooth the throat across the long thin triangles.
    radial = p[neck]-[0,1.6,0]
    radial[:,2] = .95
    n[neck] = radial/np.linalg.norm(radial,axis=1,keepdims=True)
    return p,n,s,t.ravel()


def sculpt(doc,out,body):
    from .whole import shows
    w = doc["who"].copy()
    w["_photos"] = [q["points"] for k,q in (doc.get("match") or {}).items() if shows(k,q)=="face" and q.get("points")]
    for q in doc["parts"].values():
        if "eye" in q: w["face"] = w["face"]|dict(eyes=q["color"],iris=q["iris"])
        if q.get("grow")=="hair": w["hair"] = w["hair"]|q|dict(grey=0)
    pieces,play,m = parts(json.dumps(w))
    (p,n,s,t),fur,*extra = pieces
    d,dn = play(0,0)
    p = p+d[:len(p)]
    if len(dn): n = n+dn
    def put(name,a):
        out[name] = (*(np.asarray(x,dt) for x,dt in zip(a,("f4","f4","f4","u4"))),np.empty((0,3),"f4"))
    eye = s[:,5]==-10
    def subset(mask):
        take = np.flatnonzero(mask)
        return p[take],n[take],s[take],np.searchsorted(take,t[mask[t]]).astype("u4")
    for name,q in doc["parts"].items():
        if "eye" in q: put(name,subset(eye))
        if q.get("grow")=="hair" and extra: put(name,extra[-1])
        if q.get("grow") in ("brows","lashes"):
            a,b,c,f = fur
            k = 620*12
            left = q["grow"]=="brows"
            take = slice(None,k) if left else slice(k,None)
            put(name,((a+d[len(p):len(p)+len(a)])[take],b[take],c[take],f[f<k] if left else f[f>=k]-k))
    a,b,c,f = subset(~eye)
    put(body,join((a,b,human.complexion(c,a,b,m),f),out[body][:4]))
