"""A draw from ICT-FaceKit, in cm. Measures are changes in proportion, independent of skull size."""
from functools import cache, lru_cache
import json
from pathlib import Path
import numpy as np

from . import clay, human
from .sculpt import pigment, rotate, norm

# Multi-PIE 68. The first point on each cornea is its forward pole.
L = [1225,1888,1052,367,1719,1722,2199,1447,966,3661,4390,3927,3924,2608,3272,4088,3443,
     268,493,1914,2044,1401,3615,4240,4114,2734,2509,978,4527,4942,4857,1140,2075,1147,4269,3360,
     1507,1542,1537,1528,1518,1511,3742,3751,3756,3721,3725,3732,5708,5695,2081,0,4275,6200,6213,
     6346,6461,5518,5957,5841,5702,5711,5533,6216,6207,6470,5517,5966]
MEASURES = dict(jaw=[12,4,0],cheeks=[14,2,0],length=[27,8,2],nose=[35,31,0],noseLength=[27,33,2],
    spacing=[42,39,0],open=[37,41,2],lips=[51,57,2],mouth=[54,48,0],tip=[31,30,1],chin=[57,8,2],
    chinFront=[33,8,1],chinWidth=[9,7,0],ridge=[27,21,1],tilt=[36,39,2],arch=[19,37,2],
    cheekHeight=[2,4,2],cheekFront=[1,3,1],bite=[33,51,1],angle=[2,4,2],bridge=[39,28,1],
    root=[39,27,1],wings=[35,31,0],orbit=[37,19,1],fold=[37,38,2],width=[16,0,0],full=[13,3,0],
    smile=[48,62,2],asymmetry=[48,54,2],forehead=[19,37,2],slope=[19,27,1])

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
        moves = {k:(a[:,0].astype(int),a[:,1:].astype("f4")/4000) for k in f.files[4:] for a in [f[k]]}
    # Remove the common magnification and centre each draw at eye height.
    for v in (b[None],I):
        v -= v[:,[21451,23021]].mean(1,keepdims=True)
    area = np.r_[L,10527,10956]
    size = np.einsum("ijk,jk->i",I[:,area],b[area])/(b[area]**2).sum()
    I -= size[:,None,None]*b
    b += np.array([0,-8.55,human.EYES],"f4")
    return b,I,t,moves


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
    draw = lambda k: np.random.default_rng(k).normal(size=len(I))
    z = draw(seed)
    if blend:=w.get("blend"):
        other,u = blend
        z += u*(draw(int(other))-z)
    z *= w.get("spread",1.24)
    young,old = np.clip([(18-w["age"])/14,(w["age"]-34)/51],0,1)
    sex = w["male"]*(1-young)-.5
    weight = (w["build"]-1)*5
    # Soft observations leave room for the individual. Explicit wishes take precedence.
    want = {k:1.6*sex*FACE[k][1]/FACE[k][2] for k in ("jaw","length","cheeks","nose","mouth","ridge","lips","chinFront","open")}
    want.update(full=weight*2.2+1.6*young, noseLength=.52*old-1.6*young+.55*sex)
    want["lips"] -= old
    want["open"] += young-.68*old
    want["length"] -= 1.5*young
    explicit = {k:(v-FACE[k][0])/FACE[k][2] for k,v in w["face"].items() if k in MEASURES}
    explicit.update(w.get("wish",{}))
    rows,values,errors = [],[],[]
    for k,v in (want|explicit).items():
        if isinstance(v,(list,tuple)): a,c,axis,v = v
        elif k in MEASURES: a,c,axis = MEASURES[k]
        else: raise Problem("who.wish."+k,"Give [landmark,landmark,axis,spreads] or try describe wish")
        if a not in range(len(L)) or c not in range(len(L)) or axis not in range(3) or a==c:
            raise Problem("who.wish."+k,"Give two different landmarks 0–67 and axis 0, 1 or 2, such as [12,4,0,2]")
        row = I[:,L[int(a)],int(axis)]-I[:,L[int(c)],int(axis)]
        rows.append(row/np.linalg.norm(row))
        values.append((-1.8 if v in ("short","narrow","low","thin","small") else 1.8) if isinstance(v,str) else v)
        errors.append(w.get("tolerance",.38) if k in explicit else 1.95)
    M = np.asarray(rows,float)
    return (z+M.T@np.linalg.lstsq(M@M.T+np.diag(np.square(errors)),values-M@z,rcond=1e-6)[0]).astype("f4")


def shape(w,m):
    b,I,_,_ = kit()
    p = b+(weights(w)@I.reshape(len(I),-1)).reshape(b.shape)
    x,y,z = (b-[0,0,human.EYES]).T
    young,old = np.clip([(18-w["age"])/14,(w["age"]-34)/51],0,1)
    # The scans stop at adulthood. Round the vault above a growing lower face.
    front = np.clip((-y-1)/4,0,1)
    ear = np.clip((abs(x)-6.8)/1.42,0,1)*np.exp(-((z+1)/4)**4-((y-.8)/3)**4)
    p[:,0] += np.sign(x)*ear*(m["flare"]-1+.29*m["point"])
    p[:,2] += ear*((z+1)*(m["ear"]-1)+m["point"]*np.clip((z+1)/2,0,1))
    cheek = np.exp(-((abs(x)-4.5)/2.1)**2-((z+4.7)/2.6)**2)*front
    p[:,2] -= 1.32*old*cheek+.34*old*np.exp(-((z+3.7)/1.4)**2-(x/1.6)**2)*front
    p[:,1] += young*(.19*np.minimum(-z,6).clip(0)*front-.73*cheek)
    p[:,2] += young*(.2*np.maximum(z,0)-.22*np.minimum(z,0)*front)
    # Pull the bottom of the bust inside the neckline. Leave the jaw free.
    throat = human.smooth_(-9,-15,z)*human.smooth_(-8,-4,y)
    throat = np.maximum(throat,human.smooth_(-12,-17,z))
    r = np.hypot(p[:,0],p[:,1]-1.6)
    narrow = throat*np.maximum(0,1-(4.34+.53*m["male"]+.21*np.maximum(0,143-p[:,2]))/np.maximum(.01,r))
    p[:,0] *= 1-narrow
    p[:,1] += (1.6-p[:,1])*narrow
    p[:,2] -= 4*throat**2
    p[:,2] += throat**2*(np.minimum(p[:,2],b[:,2]-4)-p[:,2])
    # The back of the bust ends much higher than the front. Tuck the entire rim under cloth.
    p[rim(),2] = np.minimum(p[rim(),2],132)
    p[rim(),:2] *= .84
    # The lip seam is slightly open on the neutral mesh.
    distance = np.maximum(0,p[L[62],2]-p[L[66],2])
    p[:,2] -= (.043+.5*distance)*np.tanh((z+6.96)*16)*np.exp(-((z+6.96)/.63)**2-(x/2.34)**4)*front
    p[:,1] += .16*old*np.cos(6*z+.21*x*x)*np.exp(-((z-4.25)/1.32)**2-(x/5)**4)*front
    if w.get("shift"):
        from . import sculpture
        doc = dict(parts={"skin":{"from":"body"}},shift=w["shift"])
        p = sculpture.sent(doc,{"skin":(b[:11248],)},m,None)(p).astype("f4")
    return p


def feeling(value):
    from .schema import Problem
    q = dict(like=value) if isinstance(value,str) else value.copy()
    name = q.pop("like","rest")
    if name not in FEEL: raise Problem("who.feel", "Give a row such as {smile:0.6} or "+", ".join(FEEL))
    return FEEL[name]|q


def expression(w,t):
    from .portrait import mouth_at
    value = w.get("feel",{})
    if isinstance(value,list):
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
        d[eye] = (p[eye]-p[i]-[0,1.59,0])@(rotate(-up,0,yaw)-np.eye(3)).T
    for k,v in q.items():
        if k in ("right","up"): continue
        for name in ([k] if k in moves else [k+"_L",k+"_R"]):
            if name not in moves: raise Problem("who.feel."+k,"Try smile or a shape from describe feel")
            if v:
                ids,change = moves[name]
                d[ids] += float(v)*change
    return d


@cache
def cut(j):
    from .cast import cluster
    from scipy.sparse import csr_matrix,eye
    b,_,t,_ = kit()
    end = 11248
    skin = t[t.max(1)<end]
    if j>=2:
        ids,_,t = cluster(b[:end],clay.normals(b[:end],skin),skin,(1.27,3.42)[j-2])
        return ids,t.reshape(-1,3),None
    # Keep socket triangles attached to the lips and lids. An iris is shaded through the cornea.
    take = np.r_[0:21451,21451:22221,23021:23791,24591:24999]
    slot = np.full(len(b),-1,"i4")
    slot[take] = np.arange(len(take))
    t = slot[t]
    t = t[t.min(1)>=0]
    if j: return take,t,None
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


@cache
def lashes():
    # The first 38 points form the first two rows, then one row of 19 at a time.
    b,_,t,_ = kit()
    q = t[t[:,0]>=25351].reshape(12,5,18,2,3)
    edges = np.concatenate((q[:,:,:,0,:],q[:,:,:,1,2:]),3)
    steps = []
    for i,layer in enumerate(edges.transpose(1,0,2,3)):
        # Find the 19 points shared with the next row of quads.
        side = edges[:,i+1 if i<4 else 3].reshape(12,-1)
        shared = (layer[:,:,:,None]==side[:,None,None,:]).any(3)
        def row(mask):
            v = np.array([np.unique(a[m]) for a,m in zip(layer,mask)])
            return np.take_along_axis(v,b[v,0].argsort(1),1)
        if not i: steps.append(row(~shared))
        steps.append(row(shared if i<4 else ~shared))
    return np.stack(steps,2)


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
    # Each strip of 114 points runs along 19 roots and five steps out.
    # Follow the quad edges from each root to the tip.
    guide = lashes()
    row = rng.integers(0,len(guide),count//3)
    u = rng.uniform(1,17,len(row))
    a,c = guide[row,u.astype(int)],guide[row,u.astype(int)+1]
    lash = p[a]+(p[c]-p[a])*(u%1)[:,None,None]
    lash = lash[:,:1]+(lash-lash[:,:1])*rng.uniform(.48,.93,(len(row),1,1))
    f = ribbons(np.vstack((path,lash)),(.014,.028)[j],np.minimum([.055,.036,.029],w["hair"]["tone"])[None])
    add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5],f.normals)
    return np.repeat(np.r_[ids[:,:,0].ravel(),np.where((u%1)[:,None]>.5,c,a).ravel()],2)


def face(w,m,j,add):
    b,I,tris,_ = kit()
    p = shape(w,m)
    # Cut the hat and comb for this vault.
    vault = p[:11248]-[0,0,human.EYES]
    cap = vault[(vault[:,2]>2)&(abs(b[:11248,0])<7.64)]
    m.update(width=np.ptp(cap[:,0])/14.6,depth=np.ptp(cap[:,1])/18.6,forehead=cap[:,2].max()/10.8,slope=1)
    hair,skin = w["hair"],w["skin"]
    take,t,M = cut(j)
    def fit(a): return a if M is None else M@a
    home = b[take]-[0,0,human.EYES]
    x,y,z = home.T
    a = abs(x)
    rgb = np.tile(pigment(skin["color"]),(len(take),1))
    kind = np.full(len(take),-9.,"f4")
    if hair.get("length",8):
        edge = human.above_line(home)-human.retreat(home,hair.get("hairline",0),hair["recession"])
        shade = human.smooth_(0,1.25,edge)*min(.97,hair.get("density",1))*(z>-7)
        rgb += (hair["tone"]-rgb)*shade[:,None]
    beard = max(hair["stubble"],.8 if hair.get("beard") else 0)
    color = pigment(hair["beardColor"]) if "beardColor" in hair else np.array(hair["tone"])*(.57 if hair.get("beard") else .09)
    rgb += (np.minimum(color,rgb)-rgb)*(.67*beard*human.shaved(home))[:,None]
    old = m["age"]
    lip = ((a/2.53)**2+((z+7.04+.11*np.exp(-x*x/.21))/.96)**2<1.03)&(y<-8.9)
    rgb[lip] = pigment(skin["makeup"]) if "makeup" in skin else rgb[lip]*[.79,.54,.57]
    kind[lip] = -9.19
    brow = 1.62+.28*np.sin((a-1.8)*1.17)+.45*(m["arch"]-1)
    shade = np.exp(-((z-brow)/(.27+.05*m["brow"]))**2-((a-3.32)/2.22)**6)*(y<-4)
    rgb += (np.minimum(hair["tone"],rgb)-rgb)*(.72*shade[:,None])
    well = np.exp(-((a-.86)/.43)**2-((z+4.56)/.27)**2)*(y<-9.4)
    rgb *= (1-.86*well)[:,None]
    bag = np.exp(-((z+1.48-.16*(a-3)**2)/.21)**2-((a-3)/1.64)**4)
    fold = np.exp(-((a-2.21+.46*(z+5.4))/.24)**2-((z+5.7)/1.94)**2)
    rgb *= (1-(.12+.37*old)*(bag+fold)*(y<-5))[:,None]
    if j>=2:
        socket = np.exp(-((a-3.1)/1.65)**4-(z/.94)**2)
        brow = np.exp(-((a-3.15)/2)**4-((z-1.6)/.55)**2)
        rgb *= (1-(.77*socket+.56*brow)*(y<-5))[:,None]
        return add(p[take],t,rgb,(False,[136,147,151],[1,2,2]),kind)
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
    add(rest,t,fit(rgb),(False,[136,147,151],[1,2,2]),fit(kind),fit(uv),n)
    roots = fur(p,w,m,j,add)
    if length:=hair.get("beard") or (.065 if beard>.25 and j==0 else 0):
        f = human.beard(None,(p[:11248],n[:11248],None,tris[:22288]),color,length=length,count=max(1,int(3700*beard)),seed=w["seed"])
        add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5]*[1,3 if length>.2 else 1.1],f.normals)
        from scipy.spatial import cKDTree
        step = 12 if length<.6 else 24
        roots = np.r_[roots,np.repeat(cKDTree(p[:11248]).query(f.positions[::step]*100)[1],step)]
    neutral = clay.normals(p[:11248],tris[:22288]).astype("f4")
    def play(time,lead,actor=w):
        d = motion(actor,p,time,lead)
        change = fit(d[take])
        dn = np.zeros((len(take),3),"f4")
        if np.max(abs(d[:9409]))>.075:
            dn[:11248] = clay.normals(p[:11248]+d[:11248],tris[:22288])-neutral
        return np.vstack((change,d[roots])),fit(dn)
    return play
