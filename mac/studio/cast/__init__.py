"""Rest meshes shared by all moves of a sculpture."""
from functools import lru_cache
from copy import copy
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile
from ..shared import whole
import json

import numpy as np
from scipy.sparse import csr_matrix

from .. import clay, human, rig, face as features
from ..sculpt import Figure, rotate, norm
from .people import PEOPLE, PATTERN, HAIR, row, person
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
    seed = q.get("seed",seed)
    rng = np.random.default_rng([seed,41])
    male = q.get("body",{}).get("male",q.get("male",float(rng.beta(.32,.32))))
    age = q.get("age",rng.uniform(18,80))
    if isinstance(age,list):
        if age[1]<age[0]: raise ValueError("Give age from young to old, such as [60,85]")
        age = rng.uniform(*age)
    fat = rng.normal(0,.118)
    w = dict(seed=seed,height=round(rng.normal(1.63+.135*male,.069),3),build=1+fat,waist=1+.7*fat,
             male=male)
    w.update(q,age=age)
    w.update({k:v for k,v in w.get("body",{}).items() if k in ("male","waist","build")})
    skin,hair = w.get("skin",{}),w.get("hair",{})
    w["skin"] = dict(color=skin) if isinstance(skin,str) else skin.copy()
    w["hair"] = dict(length=hair) if isinstance(hair,(int,float)) else dict(color=hair) if str(hair).startswith("#") else row(hair,HAIR)
    w["hair"].setdefault("length",round(rng.uniform(2,12+27*(1-male)),1))
    w["hair"].setdefault("curl",round(rng.uniform(0,1),2))
    if "eyes" not in w.get("face",{}):
        iris = rng.choice(["#352624","#49322b","#573d2d","#654f39","#596052","#536673"],p=[.29,.23,.18,.11,.09,.1])
        w["face"] = dict(w.get("face",{}),eyes=iris)
    return features.identity(w)


def dressed(value,index,base,dyes,rng,seed):
    q = person(value,index)
    w = resolved(q,seed)
    w.setdefault("wear",PEOPLE[base]["wear"])
    for i,k in enumerate(("color","trousers","accent","hair")):
        c = w["hair"].pop("color",None) if k=="hair" else w.pop(k,None)
        if c: dyes[i] = int((rng.choice(c) if isinstance(c,list) else c)[1:],16)
    ink = (np.array([int(dyes[3])>>k&255 for k in (16,8,0)])/255)**2.2
    w["hair"].update(ink=ink.tolist(),tone=(ink+(np.array([.38,.36,.33])-ink)*w["hair"]["grey"]).tolist())
    wear = w["wear"]
    w["wear"] = [row(g,PATTERN) for g in (wear if isinstance(wear,list) else [wear])]
    if not any("length" in g and "span" not in g and "panels" not in g and g.get("top",140)>120 for g in w["wear"]): w["wear"].append(PATTERN["tee"])
    if not any("legs" in g or "span" not in g and "panels" not in g and g.get("top",140)-g.get("length",0)<75 for g in w["wear"]): w["wear"].append(PATTERN["jeans"])
    w["wear"].extend(row(g,PATTERN) for g in w.pop("carry",[]))
    if not any("shoe" in g for g in w["wear"]): w["wear"].append(PATTERN["shoes"])
    h = w.pop("height")/1.69
    return w,h if "height" in q else h*(1-.44*np.clip((17-w["age"])/14,0,1))


def awake(v,frames,w,back,child,start,play):
    """Eyes, lids and breath run on the shot clock, independently of the feet."""
    seed = w["seed"]
    x,y,z = v[:,:3].T
    head = np.flatnonzero((v[:,9]==2)|(v[:,10]==2))
    pull = np.where(v[head,9:10]==2,1,v[head,11:12])
    # Sorting by material leaves the skin, corneas and strands in contiguous runs.
    target = back[start:]
    cuts = np.r_[0,np.flatnonzero(np.diff(target)!=1)+1,len(target)]
    runs = [(slice(a,b),slice(target[a],target[a]+b-a)) for a,b in zip(cuts,cuts[1:])]
    chest = np.flatnonzero((z>1.05)&(z<1.34)&(y<0)&(abs(x)<.16))
    rise = np.exp(-((z[chest]-1.19)/.08)**2)[:,None]
    def act(p,n,t,j,turn,u):
        R = frames[j]
        breath = .003*np.sin(1.93*t+seed)
        p[chest] += rise*R[1,:,1]*breath
        if play:
            after = frames[(j+1)%len(frames)][2,:,:3]
            axis = R[2,:,:3]
            lead = 38*(after[1,0]-axis[1,0])+(0 if turn is None else 9*turn[1,0])
            spin = (axis+u*(after-axis)).T.astype("f4")
            d,dn = play(t,lead)
            for src,dst in runs:
                if src.start>=len(d): break
                a,b = d[src],dn[src]
                p[dst.start:dst.start+len(a)] += a@spin*np.float32(.01*(1+.36*child))
                if len(b): n[dst.start:dst.start+len(b)] += b@spin
        if turn is not None:
            axis = R[2]@[0,.008,1.51,1]
            p[head] += pull*((p[head]-axis)@(turn-np.eye(3)).T)
            n[head] += pull*(n[head]@(turn-np.eye(3)).T)
    return act


@lru_cache(None)
def stride_code():
    here = Path(__file__).parent.parent
    files = [here/(name+".py") for name in ("bones","moves","steps","human","clay","rig","sculpt","schema","head","face")]
    files += [here/"head.npz",here/"body.npz",here.parent/"metal"/"Clay.cpp",*sorted((here/"cast").glob("*.py")),*sorted((here/"cast").glob("*.npz"))]
    return sha256(drape.KEY.encode()+b"".join(p.read_bytes() for p in files)).digest()


@lru_cache(maxsize=96)
def loop(style,move):
    """Pose the skeleton now. Only cut the mesh at the distances the lens needs."""
    w = json.loads(style)
    i,age,b = w["seed"],w["age"],w["build"]
    child,old = np.clip([(17-age)/14,(age-49)/33],0,1)
    m = dict(human.MEASURES,male=w["male"]*(1-child),age=np.clip((age-34)/51,0,1),build=b,waist=w["waist"],blood=w["skin"]["blood"],
             pores=w["skin"].get("pores",1),freckles=w["skin"].get("freckles",.18)) | w.get("measures",{}) | w["body"] | w["face"]
    m["point"] += w["skin"].get("ears",0)
    held = {q["on"]:q for q in w["wear"] if "on" in q}
    bones = {k:q for k,q in human.bones(m).items() if q["as"] not in ("finger","lid")}
    # A longer leg raises the hip and shortens the trunk. Move the cloth and joints together.
    def grow(z,arm):
        leg = np.clip(np.minimum(z-8,(135-z)*1.66),0,79)*(m["legs"]-1-.12*child)
        return z+np.where(arm,np.clip(z-135,-52,0)*(m["arms"]-1-.065*child),leg)
    for k,q in bones.items():
        for point in q["points"]: point[2] = grow(point[2],"arm" in k)
    body = rig.skeleton(bones,.01,0,human.stance(m),human.palms(m))
    mover = body.mover
    actions = w.get("moves")
    clearance = max((min(8,(q.get("length",0)-52)*.15) for q in w["wear"] if "span" not in q),default=0)
    walk = move in ("walk","run") or bool(actions)
    burden = w.get("load",0)+sum(q.get("shoe",0)*.09 for q in w["wear"])
    feel,hurry = w.get("mood",0),w.get("hurry",0)
    phone = {k for k,v in held.items() if v.get("reading")}
    stride,beat,swing,lean = np.random.default_rng(i).uniform(-1,1,4)
    mover.round *= (1+.073*beat+.1*old-.19*child+.003*burden-.07*feel)*np.exp(-.2*hurry)/w.get("rhythm",1)
    mover.pace = w.get("step",.635+.055*stride-.11*old-.06*child+.05*feel+.088*hurry)*2/mover.round/(1+.007*burden)
    if w.get("together"): mover.pace = 1.26/mover.round
    mover.gait = copy(mover.gait)
    mover.gait.duty += .022*lean+.038*old-.018*feel
    mover.gait.lift *= 1.65+.56*swing+.66*child-.57*old+.24*hurry
    period = dict(walk=mover.round,run=mover.quick_round,wave=4*np.pi/7.5,cheer=4*np.pi/7.5,
                  dance=1,clap=.64,talk=2.8).get(move,4.1)
    if move not in mover.able and move not in ("clap","sit","talk"):
        raise ValueError(f"No move {move}. Give a pose track, a model clip or "+", ".join(mover.able))
    act = move if move in mover.able else "idle"
    at = lambda k: body.start[body.named[k]]
    pick = [0,2,at("head"),*(at(side+k)+j for side in ("left_","right_") for k,n in (("arm",3),("leg",4)) for j in range(n)),0,at("head")]
    track = w.get("pose",{})
    if isinstance(track,list):
        if track[-1]["at"]<=0: raise ValueError("End the pose track after zero, for instance at 2 seconds")
        period = track[-1]["at"]
    step = period*(mover.pace if move=="walk" else mover.dash if move=="run" else 0)
    keys = max(16 if walk else 10,len(track)*2 if isinstance(track,list) else 0)
    if actions:
        period = max((q.get("to",0) for q in actions if isinstance(q,dict)),default=0)
        if period<=0: raise ValueError("End moves with a to time in seconds")
        keys,step = int(np.ceil(period*30))+1,0
    swinging = [g for g in w["wear"] if "swing" in g]
    # The same stride serves every distance. Keep the joint matrices at full precision.
    file = drape.BUILD/("stride-"+sha256(stride_code()+json.dumps([style,move,np.__version__]).encode()).hexdigest()+".npy")
    def stance(u):
        a = 2*np.pi*u
        s,c = np.sin(a),np.cos(a)
        shift = {"body":{"move":[2.3*s,0,0]}} if move in ("talk","idle") else None
        if act=="walk": shift = {"body":{"move":[-(1.05+.32*stride)*np.sin(a+1.03),0,0]}}
        pose,go,face = body.turned(period*u,actions or act,shift,0,None)
        go[1] += step*u
        if walk:
            a = 2*np.pi*(period*u/(mover.quick_round if act=="run" else mover.round)+.15)
            s,c = np.sin(a),np.cos(a)
            pose["body.1"] = pose.get("body.1",np.eye(3)) @ rotate(1+3*old+burden*.19+lean*2+7*hurry,(1.45*lean-1.6)*s,2.85*c*swing)
            pose["head"] = pose.get("head",np.eye(3)) @ rotate(-1-4*old-4*feel+22*bool(phone)+.65*np.sin(2*a),lean*(1-2*s),2*s-2.85*c*swing)
        elif act=="idle":
            pose["head"] = rotate(24 if phone else 6*np.sin(2*a),2*c,8 if phone else 5*s if move=="talk" else 19*s)
            pose["body.1"] = rotate(1.8*c,3*s,4*c)
            if move=="sit":
                go += [0,-.02,-.42]
                for side in ("left_leg","right_leg"):
                    pose[side],pose[side+".1"],pose[side+".2"] = rotate(-89),rotate(91),rotate(-2)
        for sign,arm in ((1,"left_arm"),(-1,"right_arm")):
            aim,hand = None,arm.replace("arm","hand")
            if move=="clap": aim = [(sign*.38,.52,-.8),(-sign*.75,1,.4),(-sign*(.67+.48*c),.7,.8)]
            elif move=="talk" and sign>0: aim = [(.25,.23,-.9),(-.2+.24*c,1,.12+.55*s),(-.35,1,.34+.52*s)]
            elif act=="idle" or walk:
                if hand in held and "hold" in held[hand]: aim = [(x*sign,y,z) for x,y,z in held[hand]["hold"]]
                elif hand in phone: aim = [(sign*.13,.5,-1),(-sign*.54,1,1.15),(-sign*.27,.46,.85)]
                elif hand in held:
                    pendulum = (.19 if walk else .04)*sign
                    aim = [(sign*.28,pendulum*s,-1),(sign*.09,.09+pendulum*s,-1),(0,pendulum*(s-.65*c),-1)]
                elif move=="sit": aim = [(sign*.3,.34,-1),(-sign*.36,1,-.2),(0,1,-.3)]
                elif walk or move=="idle":
                    bend = .185+.084*lean+.23*hurry+.08*old
                    swing_ = sign*(.275+.11*swing+.086*feel+.1*hurry)*np.cos(a-.21) if walk else .05*s
                    aim = [(sign*(.204+.027*clearance+.39*(b-1)),swing_-.1,-1),
                           (-sign*.033,swing_+bend-.08*sign*s,-1),(-sign*.12,swing_+.12-.12*sign*s,-1)]
            if aim: pose.update(mover.reach(arm,aim,1,(-sign*.3,-1,.5) if hand in phone else (-sign,0,0) if hand in held else None))
        pose["body.1"] = pose.get("body.1",np.eye(3)) @ rotate(w.get("posture",0))
        if track:
            if isinstance(track,list):
                R,T = body.standing(period*u,actions or act,track)
                face = 0
                go = np.array([0,step*u,0])
            else:
                for k,v in track.items():
                    if not isinstance(v,dict): pose[k] = rotate(*v)
                put = {k:v for k,v in track.items() if isinstance(v,dict)}
                if put: pose = mover.hands(pose,go-[0,step*u,0],put)
                R,T = body.turns(pose)
        else: R,T = body.turns(pose)
        R,T = R[pick],T[pick]+go
        if actions:
            turn = rotate(z=face)
            R,T = turn@R,T@turn.T
        free = [np.eye(3,4)]
        for g in swinging:
            hinge = np.array(g.get("offset",[0,0,0]))*.01
            M = rotate(*(np.array(g["swing"])*np.sin(a+np.radians(g.get("phase",0)))))
            free.append(np.column_stack((M,hinge-M@hinge)))
        return np.concatenate((np.concatenate((R,T[:,:,None]),2),free))
    try: frames = np.load(file)
    except (OSError,ValueError,EOFError):
        frames = np.array([stance(u) for u in np.arange(keys)/(keys-bool(actions))])
        try:
            with whole(file) as new: np.save(new,frames)
        except OSError: pass
    transforms = np.asarray(frames,"f4").transpose(1,3,0,2).reshape(-1,keys*3)
    def cut(person,measure,j,head):
        v,t,panels,hair = tailor(person,measure,j,head)
        v[:,2] = grow(v[:,2]*100,np.isin(v[:,9],[3,4,5,10,11,12]))*.01
        if child:
            mask = (v[:,9]==2)|(v[:,10]==2)
            v[mask,:3] += (v[mask,:3]-[0,0,1.48])*(.36*child)
        # Two weighted homogeneous points per vertex. Normals receive no translation.
        pos = np.column_stack((v[:,:3],np.ones(len(v),"f4")))
        normal = np.column_stack((v[:,3:6],np.zeros(len(v),"f4")))
        weights = np.stack((1-v[:,11],v[:,11]),1)
        col = v[:,9:11,None].astype(int)*4+np.arange(4)
        values = np.stack((pos,normal))[:,:,None]*weights[None,:,:,None]
        skin = csr_matrix((values.ravel(),np.tile(col.ravel(),2),np.arange(2*len(v)+1)*8),shape=(2*len(v),len(transforms)))
        p,n = (skin @ transforms).reshape(2,len(v),keys,3).transpose(0,2,1,3).copy()
        if move=="walk": p[:,:,2] = np.maximum(0,p[:,:,2])
        if panels and (j<2 or any(q.get("panels") or q.get("span") or q.get("length",0)>68 or q.get("top",140)<120 for q in w["wear"])):
            # Tapered collisions follow the skeleton. Hanging cloth receives no leg weights.
            legs = []
            for limb,k in (("left_leg",6),("right_leg",13)):
                if limb in w.get("missing",[]): continue
                chain = np.asarray(bones[limb]["points"])*.01
                for h in range(2):
                    for x,y,z,r in chain[h:h+2]:
                        center = np.asarray(frames)[:,k+h]@[x,y,z,1]
                        extra = .012+.025*(z<.12)+.012*any("legs" in q for q in w["wear"])
                        legs.append(np.column_stack((center,np.full(keys,r*b+extra))))
            over = {"body":np.stack(legs,1)} if legs else {}
            wind = np.array(w.get("wind",[0,0]))+[0,step/period]
            drape.dress(p,n,v,panels,over,period,wind,not actions)
        return p,n,v,t,hair

    @lru_cache(None)
    def level(j,head,seed=None):
        # Share a stride beyond portrait range. A resolved face belongs to the walker, not the coat.
        person,measure = w,m.copy()
        if seed is not None:
            face = features.draw(seed,age,w["male"],(b-1)*5,{})
            person = dict(w,seed=seed,face=w["face"]|{k:face[k] for k in ("arch","brow","ear","flare","point")})
            measure = m | person["face"]
        # Keep a whole walk when no moving eyes, loose hair or outside assets have to be attached.
        saved = file.with_suffix(f".{j}-{head}.npz")
        local = seed is None and not any("sculpture" in q or "shape" in q for q in w["wear"])
        reuse = local and saved.is_file()
        if reuse:
            try:
                with np.load(saved) as data: p,n,v,t,start = (data[k] for k in ("p","n","v","t","start"))
                hair,measure["_face"] = None,(int(start),None)
            except (OSError,ValueError,EOFError,KeyError,BadZipFile): reuse = False
        if not reuse:
            p,n,v,t,hair = cut(person,measure,j,head)
            if local and hair is None and not measure["_face"][1]:
                try:
                    with whole(saved) as new: np.savez(new,p=p,n=n,v=v,t=t,start=measure["_face"][0])
                except OSError: pass
        # A draw has one shader. Keep each surface contiguous so poses can share it.
        kinds = np.where((v[:,12]<-8.5)&(v[:,12]>-12),np.rint(-v[:,12]),21).astype(int)
        order = np.argsort(-kinds,kind="stable")
        back = np.empty_like(order)
        back[order] = np.arange(len(order))
        t = back[t].astype("u4")
        v = v[order]
        surface = v[:,[6,7,8,13,14,12]].copy()
        t.flags.writeable = surface.flags.writeable = False
        parts = []
        for kind in np.unique(kinds)[::-1]:
            ids = np.flatnonzero(kinds[order]==kind)
            take = slice(ids[0],ids[-1]+1)
            corners = t[(t>=ids[0])&(t<=ids[-1])]-np.uint32(ids[0])
            corners.flags.writeable = False
            parts.append((kind,take,surface[take],corners))
        poses = [Figure(x[order],y[order],surface,t) for x,y in zip(p,n)]
        poses[0].parts = parts,hair,np.asarray(frames,"f4")[:,2]
        if actions:
            # The root moves within the mesh on a timed walk. Keep its mark for focus.
            poses[0].travel = (np.asarray(frames)[:,0]@[0,.008,.88,1])*[1,1,0]
        if measure["_face"][1] or "look" in w: poses[0].awake = awake(v,frames,person,back,child,*measure["_face"])
        else:
            radii = np.sqrt(np.einsum("kij,kij->ki",p,p).max(1))
            for pose,r in zip(poses,np.maximum(radii,np.roll(radii,-1))): pose.radius = r
        return poses
    return level,period,step
