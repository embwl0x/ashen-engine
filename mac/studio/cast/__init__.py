"""Rest meshes shared by all moves of a sculpture."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.sparse import csr_matrix

from .. import clay, body, head as faces, face as features
from ..sculpt import Figure, rotate, norm
from .people import PEOPLE, PATTERN, row, person, garment
from ..hair import HAIR
from .cut import tailor
from . import drape


def locks(p,scale=1):
    """Keep the outline of the mass of strands. Individual ribbons vanish when clustered."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .. import cloth
    p = p/scale
    lo = p.min(0)-4
    grid = np.zeros(np.ceil(p.max(0)-lo+5).astype(int))
    np.add.at(grid,tuple((p-lo).round().astype(int).T),1)
    field = gaussian_filter(grid,.84)
    q,f = cloth.surface_nets(lambda x: 1.35-map_coordinates(field,(x-lo).T,order=1),lo,lo+grid.shape,1.2)
    t = cloth.triangles(f)
    return q*scale,clay.normals(q,t),np.ones((len(q),6)),t.ravel()


def cluster(p,n,c,cell):
    """Keep one vertex per cell, on the surface, with the average normal. Never join different parts."""
    grid = p/cell+[0,.5,.5]
    if np.max(cell)>11.5:
        # Put a cell boundary through each shin and forearm. A limb inside one cell becomes a line.
        x,y,z = p.T
        legs = z<98
        arms = (np.abs(x)>18)&(z>60)&(z<140)
        axis = np.where(arms,np.interp(z,[80,107,135],[31,25,17]),8)
        grid[:,0] = np.where(arms|legs,np.sign(x)*(1+(np.abs(x)>axis)+arms*2),grid[:,0])
        grid[:,1] = (y-1)/16
        grid[:,2] = np.where(z>140,7+(z-140)/10,(z+16)/22.3)
    x,y,z = np.floor(grid).astype('i8').T
    _,first,k = np.unique((x*1000003+y)*1000003+z,return_index=True,return_inverse=True)
    a,b,d = k[c.reshape(-1,3)].T
    t = np.stack((a,b,d),1)[(a!=b)&(a!=d)&(b!=d)]
    # Front and back of a fold can land on the same three points.
    r,s,u = np.sort(t,axis=1).T
    t = t[np.unique((r*len(first)+s)*len(first)+u,return_index=True)[1]]
    used,order = np.unique(t.ravel(),return_inverse=True)
    many = np.bincount(k)[:,None]
    mean = lambda q: np.stack([np.bincount(k,w) for w in q.T],1)/many
    q = mean(p)
    dist = ((p-q[k])**2).sum(1)
    near = np.full(len(q),np.inf)
    np.minimum.at(near,k,dist)
    take = near[k]==dist
    first[k[take]] = np.flatnonzero(take)
    normals = norm(mean(n)[used])
    zero = ~normals.any(1)
    normals[zero] = n[first[used[zero]]]
    return first[used],normals,order.astype("u4")


DOTS = (3.86,8.1,17.)


def cells(p,dot):
    x,y,z = p.T
    face = (z>144)&(y<-3)&(np.abs(x)<8)
    hand = (np.abs(x)>17)&(z<126)
    return dot/np.where(face,4 if dot<4 else 1.6,np.where(hand,1.78 if dot<4 else 1.3,1))[:,None]


def resolved(q,seed):
    seed = q.get("seed",q.get("body",{}).get("seed",seed))
    rng = np.random.default_rng([seed,41])
    given = q.get("body",{})
    if "like" in given: given = row(given,body.PEOPLE)
    for curl in q.get("grip",{}).values():
        if isinstance(curl,str) and curl not in body.GRIP: raise ValueError("Give five finger curls or try "+", ".join(body.GRIP))
    male = given.get("sex",q.get("sex",given.get("male",q.get("male",float(rng.beta(.32,.32))))))
    age = given.get("age",q.get("age",rng.uniform(18,80)))
    if isinstance(age,list):
        if age[1]<age[0]: raise ValueError("Give age from young to old, such as [60,85]")
        age = rng.uniform(*age)
    weight = given.get("weight",q.get("weight"))
    kg = weight if isinstance(weight,(int,float)) and weight>2 else None
    size = dict(seed=seed,age=age,sex=male)
    if "height" in q: size["height"] = q["height"]*100
    if "ancestry" in q: size["ancestry"] = q["ancestry"]
    size.update({k:v for k,v in given.items() if k in body.PHYSIQUE["properties"] and k not in ("arms","muscle","waist")})
    if kg: size["weight"] = kg
    size["seed"] = seed
    if len(size.get("ancestry",[1]*3))!=3: raise ValueError("Give three ancestry shares such as [1,1,1]")
    if given.get("waist",0)>3: size["waist"] = given["waist"]
    size,_ = body.sample(size)
    bmi = np.interp(age,[2,10,18,45,85],[16,17,22,25,24])
    build = given.get("build",q.get("build",1+rng.normal(0,.105)))
    waist = given.get("waist",q.get("waist",build))
    if waist>3: waist = build
    if kg or "bmi" in given: build = waist = (size["bmi"]/bmi)**.42
    w = dict(q,seed=seed,height=size["height"]/100,age=age,male=male,build=build,waist=waist)
    if kg: w.pop("weight",None)
    skin,hair = w.get("skin",{}),w.get("hair",{})
    w["skin"] = dict(color=skin) if isinstance(skin,str) else skin.copy()
    w["hair"] = dict(length=hair) if isinstance(hair,(int,float)) else dict(color=hair) if str(hair).startswith("#") else row(hair,HAIR)
    w["hair"].setdefault("length",round(rng.uniform(2,12+27*(1-male)),1))
    w["hair"].setdefault("curl",round(rng.uniform(0,1),2))
    if "eyes" not in w.get("face",{}):
        iris = rng.choice(["#352624","#49322b","#573d2d","#654f39","#596052","#536673"],p=[.29,.23,.18,.11,.09,.1])
        w["face"] = dict(w.get("face",{}),eyes=iris)
    features.identity(w)
    measures = w["body"]
    if not kg and "bmi" not in given:
        size["weight"] = bmi*w["height"]**2*(w["build"]*w["waist"])**.84
    size.pop("bmi")
    size.update(arms=measures["arms"],muscle=float(np.clip(measures["muscle"],0,1)))
    size.setdefault("shoulder",size["height"]*.21*measures["shoulders"])
    size.setdefault("inseam",size["height"]*np.interp(age,[2,10,18],[.34,.43,.46])*measures["legs"])
    size.setdefault("shift",{f"thigh_{k}":[s*10*(measures["hips"]-1),0,0] for k,s in SIDES})
    if "missing" in w: size["missing"] = [BONES.get(k,k) for k in w["missing"]]
    w["body"] = measures | {k:v for k,v in size.items() if k not in ("age","seed","height","sex")}
    return w


SIDES = (("l",1),("r",-1))
BONES = dict(body="pelvis",**{"body.1":"spine_03"},chest="spine_03",waist="spine_01",neck="neck_01")
for side,s in SIDES:
    for name,joint in zip("arm arm.1 arm.2 shoulder elbow hand leg leg.1 leg.2 knee foot".split(),
                          "upperarm lowerarm hand upperarm lowerarm hand thigh calf foot calf foot".split()):
        BONES[("left_" if s>0 else "right_")+name] = joint+"_"+side


def dressed(value,index,base,dyes,rng,seed):
    q = person(value,index)
    w = resolved(q,seed)
    w.setdefault("wear",PEOPLE[base]["wear"])
    for i,k in enumerate(("color","trousers","accent","hair")):
        c = w["hair"].pop("color",None) if k=="hair" else w.pop(k,None)
        if c: dyes[i] = int((rng.choice(c) if isinstance(c,list) else c)[1:],16)
    ink = (np.array([int(dyes[3])>>k&255 for k in (16,8,0)])/255)**2.2
    w["hair"].update(ink=ink.tolist(),tone=(ink+(np.array([.38,.36,.33])-ink)*w["hair"]["grey"]).tolist())
    dyes[3] = int.from_bytes((255*np.clip(w["hair"]["tone"],0,1)**(1/2.2)).astype("u1").tobytes(),"big")
    wear = w["wear"]
    w["wear"] = [garment(g) for g in (wear if isinstance(wear,list) else [wear])]
    if not any("length" in g and "span" not in g and g.get("top",140)>=135 for g in w["wear"]): w["wear"].insert(0,PATTERN["tee"])
    if not any("legs" in g or not g.get("opening") and "span" not in g and "panels" not in g and g.get("top",140)-g.get("length",0)<75 for g in w["wear"]): w["wear"].append(PATTERN["jeans"])
    w["wear"].extend(garment(g) for g in w.pop("carry",[]))
    if not any("shoe" in g for g in w["wear"]): w["wear"].append(PATTERN["shoes"])
    return w,w["height"]/1.69


def performance(b,w,move,u):
    """Direct the measured joints. The body sets contact, balance and finger bends."""
    a = 2*np.pi*u
    s,c = np.sin(a),np.cos(a)
    walk = move in ("walk","run")
    turn = dict(spine_03=[w.get("posture",0)+w.get("load",0)*.18+6*w.get("hurry",0),0,0],
                head=[3*c-3*w.get("mood",0),0,(4 if walk else 12)*s])
    aim,grip = {},w.get("grip",{}).copy()
    for side,d in SIDES:
        arm = "upperarm_"+side
        turn[arm] = [0,-d*(2+min(8,max([0]+[g.get("flare",0)*.55 for g in w["wear"]]))),0]
        if move=="sit":
            turn.update({k+"_"+side:[x,0,0] for k,x in zip(("thigh","calf","foot"),(-91,92,-1))})
            aim[side] = [(d*.43,-.27,-1),(-d*.12,-1,-.11),(0,-1,-.35),(0,0,1)]
        if move in ("wave","cheer","point","talk","clap","dance"):
            if move=="clap": aim[side] = [(d*.25,-.58,-1),(-d*.91,-1,.43),(-d*(.41+.32*c),-1,.74),(0,0,1)]
            elif move=="talk" and d>0: aim[side] = [(.3,-.23,-1),(-.2+.24*c,-1,.18+.55*s),(-.35,-1,.3),(0,0,1)]
            elif move=="point" and d<0: aim[side] = [(0,-1,0),(0,-1,.1),(0,-1,0),(0,0,1)]
            elif move in ("cheer","dance") or move=="wave" and d<0:
                aim[side] = [(d*.7,-.3,.25),(.41*s,-.22,1),(.54*c,-.09,1),(-d,0,0)]
        for g in w["wear"]:
            if BONES.get(g.get("on"),g.get("on"))!="hand_"+side: continue
            curl = g.get("grip",0)
            if "grip" in g: grip.setdefault(side,"phone" if curl<0 else [curl]*5)
            if g.get("reading"): turn["head"] = [24,0,d*8]
            if "hold" in g: aim[side] = [(d*x,-y,z) for x,y,z in g["hold"]]+[(0,0,1)]
            elif g.get("reading"): aim[side] = [(d*.18,-.55,-1),(-d*.54,-1,1.15),(-d*.27,-.46,.85),(-d,0,0)]
            else: aim[side] = [(d*.32,0,-1),(d*.07,-.08,-1),(0,0,-1),(0,-1,0)]
    track = w.get("pose",{})
    if isinstance(track,list):
        from ..bones import between_poses
        first,last,h = between_poses(track,u*track[-1]["at"])
        def blend(x,y):
            if isinstance(x,dict) and isinstance(y,dict): return {k:blend(x.get(k,0),y.get(k,0)) for k in x.keys()|y.keys()}
            if isinstance(x,dict) or isinstance(y,dict): return x if h<.5 else y
            return (1-h)*np.asarray(x)+h*np.asarray(y)
        track = blend(first["pose"],last["pose"]) if last else first["pose"]
    for name,v in track.items():
        k = BONES.get(name,name)
        if isinstance(v,dict) and ("at" in v or "offset" in v):
            target = np.array(v["at"])*.01-b.joints[k] if "at" in v else np.array(v["offset"])
            d = 1 if k.endswith("_l") else -1
            aim[k[-1]] = [target+[.12*d,.18,-.2],target-[.12*d,.18,-.2],v.get("fingers",[0,-1,0]),[0,0,1]]
        else: turn[k] = v.get("turn",[0]*3) if isinstance(v,dict) else v
    f = b.pose(u,walk=walk,turn=turn,aim=aim,grip=grip,do=dict(run=1,lean=9) if move=="run" else None)
    for v in track.values():
        if isinstance(v,dict) and "move" in v:
            delta = np.asarray(v["move"])*.01
            f.points += delta
            for joint in f.joints.values(): joint += delta
    return f


CODE = hashlib.sha1(b"".join(f.read_bytes() for f in (*Path(__file__).parent.glob("*.py"),Path(body.__file__),Path(faces.__file__)))+drape.KEY.encode()).hexdigest()


@lru_cache(maxsize=96)
def loop(style,move):
    w = json.loads(style)
    who = {k:v for k,v in w["body"].items() if k in body.PHYSIQUE["properties"] and k!="legs"}     # legs is a length here and extra feet there
    who.update(age=w["age"],seed=w["seed"],height=w["height"]*100,sex=w["male"])
    age,height = w["age"],w["height"]
    actions,track = w.get("moves"),w.get("pose")
    beat = (1+.06*np.sin(w["seed"])+.002*(age-35))*np.exp(-.2*w.get("hurry",0))/w.get("rhythm",1)
    period = dict(walk=beat,run=.66*beat,wave=1.6,cheer=1.6,clap=.64,dance=1).get(move,3.2)
    if isinstance(track,list): period = track[-1]["at"]
    if actions: period = max((q.get("to",0) for q in actions if isinstance(q,dict)),default=0)
    if period<=0: raise ValueError("End the pose or move after zero, for instance at 2 seconds")
    stride = 2*w.get("step",0)
    foot = None
    if not stride and (actions or move in ("walk","run")):
        # During flat contact the sole moves back exactly as fast as the person travels.
        foot = body.body(dict(who,missing=[]),pixels=125)
        walk = body.stride([foot],keys=5)
        heel = foot.weights[:,list(foot.joints).index("foot_l")].argmax()
        stride = float(walk([.4])[0][0,heel,1]-walk([.2])[0][0,heel,1])*5
    step = stride if not actions and move in ("walk","run") else 0
    @lru_cache(None)
    def level(j,head,seed=None):
        keep = j>=1 and head>=2 and not actions and not any(k in w for k in ("mouth","feel","speech","look")) and not any("sculpture" in q for q in w["wear"])
        if keep and "ink" in w["hair"]:
            # The distant ribbon takes its dye from the instance. Share the same bake.
            hair = dict(w["hair"],tone=[.055,.037,.029])
            hair.pop("ink")
            return loop(json.dumps(dict(w,hair=hair)),move)[0](j,head)
        if keep:
            folder = clay.held(hashlib.sha1((CODE+style+move+str((j,head))).encode()).hexdigest()[:20])
            try:
                p,n,s,t = (clay.read(folder/(k+".npy")) for k in "pnst")
                return [Figure(a,b,s,t) for a,b in zip(p,n)]
            except (OSError,ValueError,EOFError): pass
        person = w if seed is None else dict(w,seed=seed)
        b = foot if j==3 and foot and not who.get("missing") and seed is None else body.body(dict(who,seed=person["seed"]),pixels=(1080,400,310,125)[j])
        keys = int(np.ceil(period*30))+1 if actions else max((16,14,10,8)[j] if step else 8,2*len(track) if isinstance(track,list) else 0)
        frames,travel = [],[]
        for u in np.arange(keys)/(keys-bool(actions)):
            act,phase,offset,yaw = move,u,0,0
            if actions:
                act = "idle"
                for q in actions:
                    if isinstance(q,str): q = dict(move=q)
                    start,end = q.get("from",0),q.get("to",period)
                    dt = np.clip(u*period-start,0,end-start)
                    if q["move"]=="turn": yaw += q.get("by",90)*dt/max(.001,end-start)
                    else:
                        if start<=u*period<end: act,phase = q["move"],dt/beat
                        if q["move"] in ("walk","run"): offset += stride*dt/beat
            f = performance(b,w,act,phase)
            spin = rotate(z=yaw)
            travel.append(spin@[0,-offset,0])
            if actions:
                f.points = f.points@spin.T+travel[-1]
                f.normals,f.frames = f.normals@spin.T,spin@f.frames
                f.joints = {k:spin@v+travel[-1] for k,v in f.joints.items()}
            frames.append(f)
        M = np.array([f.frames for f in frames],"f4")
        T = np.array([list(f.joints.values()) for f in frames],"f4")-(M@np.array(list(b.joints.values()))[:,:,None])[...,0]
        extra = [np.tile(np.eye(3,4),(keys,1,1))]
        for g in w["wear"]:
            if "swing" in g:
                at = np.array(g.get("offset",[0,0,0]))*.01
                A = np.array([rotate(*(np.array(g["swing"])*np.sin(a+np.radians(g.get("phase",0))))) for a in np.arange(keys)*2*np.pi/keys])
                extra.append(np.dstack((A,at-A@at)))
        transforms = np.concatenate((np.concatenate((M,T[...,None]),3),np.stack(extra,1)),1).astype("f4")
        v,t,panels,hair,play,place,bodyids,throat,screen = tailor(person,b,j,head,BONES)
        # All the stitches nearest one skin point share its blend of frames.
        pick = v[:,9].astype(int)
        joints = len(b.joints)
        skin = csr_matrix(b.weights.astype("f4"))@transforms[:,:joints].transpose(1,0,2,3).reshape(joints,-1)
        mix = np.concatenate((transforms,skin.reshape(len(b.points),keys,3,4)[::-1].transpose(1,0,2,3)),1)
        p,n = np.empty((2,keys,len(v),3),"f4")
        for i,M in enumerate(mix):
            A = M[pick]
            p[i] = np.einsum("ijk,ik->ij",A[:,:,:3],v[:,:3])+A[:,:,3]
            n[i] = np.einsum("ijk,ik->ij",A[:,:,:3],v[:,3:6])
        for a,f in enumerate(frames):
            p[a,:len(bodyids)],n[a,:len(bodyids)] = f.points[bodyids],f.normals[bodyids]
        # Turn the skin under the shoulder seam, keeping the measured rim at the jaw.
        x,_,z = b.points[bodyids].T/(height/1.69)
        neck = b.points[b.ring].mean(0)/(height/1.69)
        tuck = np.clip((neck[2]-z)/.032,0,1)*np.clip((z-neck[2]+.30)/.075,0,1)*np.clip((.21-abs(x))/.08,0,1)
        p[:,:len(bodyids)] -= (.014*height*tuck[:,None])*(n[:,:len(bodyids)]+[0,0,.53])
        if throat:
            # Fair the joined rings in the posed skin so the skull can turn independently.
            local = t.reshape(-1,3)
            band = np.asarray(throat)
            for _ in range(4):
                strip = local[np.isin(local,band).any(1)]
                band,tri = np.unique(strip,return_inverse=True)
            tri = tri.reshape(-1,3)
            a,c = tri.ravel(),np.roll(tri,1,1).ravel()
            adj = csr_matrix((np.ones(len(a),"f4"),(a,c)),shape=(len(band),)*2)
            adj = adj+adj.T
            mean = adj.multiply(1/adj.sum(1)).tocsr()
            blend = np.isin(band,throat).astype("f4")
            for _ in range(3): blend = np.maximum(blend,.56*(adj@blend>0))
            x = p[:,band].transpose(1,0,2).reshape(len(band),-1)
            for _ in range(7): x += (.57*blend[:,None])*(mean@x-x)
            x = x.reshape(len(band),keys,3).transpose(1,0,2)
            p[:,band] = x
            for i,y in enumerate(x):
                normal = clay.normals(y,tri)
                n[i,band] = norm(n[i,band]+blend[:,None]*(norm(normal+mean@normal)-n[i,band])+[0,0,1e-6])     # a folded point keeps a side
        if panels and j<3:
            drape.dress(p,n,v,panels,frames,period,np.array(w.get("wind",[0,0]))+[0,step/period],not actions)
        if keep and hair is None:
            surface = v[:,[6,7,8,10,11,12]].copy()
            if j==3:
                # Keep pieces apart when two layers would land in one cell.
                own,_,t = cluster(v[:,:3]+np.column_stack((v[:,6]*4,v[:,12],np.zeros(len(v)))),v[:,3:6],t,np.where(v[:,2:3]<.1*height,.031,.068)*height/1.7)
                p,n,surface = p[:,own],n[:,own],surface[own]
            clay.keep(folder,dict(p=p,n=n,s=surface,t=t))
            surface.flags.writeable = t.flags.writeable = False
            return [Figure(a,b,surface,t) for a,b in zip(p,n)]
        kinds = np.where((v[:,12]<-8.5)&(v[:,12]>-12),np.rint(-v[:,12]),21).astype(int)
        order = np.argsort(-kinds,kind="stable")
        back = np.empty_like(order)
        back[order] = np.arange(len(order))
        t = back[t].astype("u4")
        surface = v[order][:,[6,7,8,10,11,12]].copy()
        t.flags.writeable = surface.flags.writeable = False
        parts = []
        for kind in np.unique(kinds)[::-1]:
            ids = np.flatnonzero(kinds[order]==kind)
            take = slice(ids[0],ids[-1]+1)
            corners = t[(t>=ids[0])&(t<=ids[-1])]-np.uint32(ids[0])
            corners.flags.writeable = False
            parts.append((kind,take,surface[take],corners))
        poses = [Figure(x[order],y[order],surface,t) for x,y in zip(p,n)]
        h = list(b.joints).index("head")
        heads = transforms[:,h].copy()
        heads[:,:,3] += heads[:,:,:3]@place[:3]
        heads[:,:,:3] *= place[3]
        poses[0].parts = parts,hair,heads
        if actions: poses[0].travel = np.array(travel)
        if play or "look" in w:
            target = back[int(place[4]):int(place[5])]
            cuts = np.r_[0,np.flatnonzero(np.diff(target)!=1)+1,len(target)]
            runs = [(slice(a,b),int(target[a])) for a,b in zip(cuts,cuts[1:])]
            if throat:
                collar = back[band[band<place[4]]]
                follow = np.clip((v[band[band<place[4]],2]-b.joints["neck_01"][2]+.01)/.05,0,1)[:,None]
            motion = lru_cache(3)(play) if play else None
            def awake(p,n,t,j,turn,u):
                A = heads[j]*(1-u)+heads[(j+1)%keys]*u
                if screen and head<2:
                    turn = None
                    x,y,z = (p[back[screen]].mean(0)-A@[0,-.07,1.568,1])@A[:,:3]
                    right,up = np.degrees([np.arctan2(x,-y),np.arctan2(z,np.hypot(x,y))])
                    from ..head import expression
                    actor = dict(person,feel=expression(person,t)|dict(up=up+1.8,right=right))
                    d,dn = play(t,0,actor)
                elif play:
                    lead = 0 if turn is None else 9*turn[1,0]
                    d,dn = motion(round(t*60)/60,round(lead,1)) if head else play(t,lead)
                if play:
                    for src,start in runs:
                        if src.start>=len(d): break
                        a,r = d[src],dn[src]
                        p[start:start+len(a)] += (a@A[:,:3].T)*.01
                        if len(r): n[start:start+len(r)] += r@(A[:,:3].T/place[3])
                if turn is not None:
                    pivot = A@[0,0,1.51,1]
                    if throat:
                        p[collar] += follow*((p[collar]-pivot)@(turn.T-np.eye(3)))
                        n[collar] += follow*(n[collar]@(turn.T-np.eye(3)))
                    for src,start in runs:
                        sl = slice(start,start+src.stop-src.start)
                        p[sl] = (p[sl]-pivot)@turn.T+pivot
                        n[sl] = n[sl]@turn.T
            poses[0].awake = awake
            poses[0].reading = bool(screen)
        else:
            radii = np.sqrt(np.einsum("kij,kij->ki",p,p).max(1))
            for pose,r in zip(poses,np.maximum(radii,np.roll(radii,-1))): pose.radius = r
        return poses
    return level,period,step
