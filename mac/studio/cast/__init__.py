"""Rest meshes shared by all moves of a sculpture."""
from functools import lru_cache
from copy import copy
import json

import numpy as np
from scipy.sparse import csr_matrix

from .. import clay, human, rig
from ..sculpt import Figure, rotate, norm
from .people import PEOPLE, PATTERN, row, person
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


def dressed(value,index,base,dyes,rng,scale):
    q = person(value,index)
    w = {**PEOPLE[base],**q}
    if isinstance(q.get("age"),list) and q["age"][1]<q["age"][0]:
        raise ValueError("Give age from young to old, such as [60,85]")
    w.setdefault("seed",base)
    age = w["age"] = rng.uniform(*q["age"]) if isinstance(q.get("age"),list) else w["age"]
    w["skin"] = dict(color=w["skin"]) if isinstance(w["skin"],str) else {"color":PEOPLE[base]["skin"],**w["skin"]}
    hair = w["hair"]
    w["hair"] = dict(color=hair) if isinstance(hair,str) else dict(length=hair) if isinstance(hair,(int,float)) else hair.copy()
    if age>60: dyes[3] = rng.choice([0x99958c,0xbeb9af,0x686661])
    for i,k in enumerate(("color","trousers","accent","hair")):
        c = w["hair"].pop("color",None) if k=="hair" else w.pop(k,None)
        if c: dyes[i] = int((rng.choice(c) if isinstance(c,list) else c)[1:],16)
    wear = w["wear"]
    w["wear"] = [row(g,PATTERN) for g in (wear if isinstance(wear,list) else [wear])]
    if not any("length" in g and "span" not in g and g.get("top",140)>120 for g in w["wear"]): w["wear"].append(PATTERN["tee"])
    if not any("legs" in g or "span" not in g and g.get("top",140)-g.get("length",0)<75 for g in w["wear"]): w["wear"].append(PATTERN["jeans"])
    if not any("shoe" in g for g in w["wear"]): w["wear"].append(PATTERN["shoes"])
    w["wear"].extend(row(g,PATTERN) for g in w.pop("carry",[]))
    w["age"] = round(age)
    h = w.pop("height")/1.69
    fixed = "height" in value if isinstance(value,dict) else isinstance(value,str) and "height" in q
    return w,h if fixed else h*(.96+.08*scale)*(1-.44*np.clip((17-age)/14,0,1))


def awake(v,frames,w):
    """Eyes, lids and breath run on the shot clock, independently of the feet."""
    seed = w["seed"]
    x,y,z = v[:,:3].T
    head = np.flatnonzero((v[:,9]==2)|(v[:,10]==2))
    pull = np.where(v[head,9:10]==2,1,v[head,11:12])
    left = v[head,:3]*100
    lid = (human.blinks(left,1)+human.blinks(left,-1))*(v[head,12]!=-10)
    lids = head[lid>0]
    hinge = np.column_stack((np.sign(x[lids])*.0312,np.full(len(lids),-.07),np.full(len(lids),1.568)))
    shut = (v[lids,:3]-hinge)@(rotate(45)-np.eye(3)).T*lid[lid>0,None]
    iris = np.flatnonzero(v[:,12]==-10)
    chest = np.flatnonzero((z>1.05)&(z<1.34)&(y<0)&(abs(x)<.16))
    rise = np.exp(-((z[chest]-1.19)/.08)**2)[:,None]
    lips = np.flatnonzero((abs(x)<.028)&(abs(z-1.5)<.007)&(y<-.088))
    def act(p,n,t,j,look):
        R = frames[j]
        breath = .003*np.sin(1.93*t+seed)
        p[chest] += rise*R[1,:,1]*breath
        blink = np.clip(1-abs((t+.81*seed)%(2.6+.15*(seed%6))-.93)/.093,0,1)
        if blink: p[lids] += blink*shut@R[2,:,:3].T
        dart = .0011*np.tanh(6*np.sin(3*t+seed))+.0001*look
        p[iris] += R[2,:,:3]@[dart,0,.0005*np.sin(4*t+seed)]
        if w.get("together") and np.sin(t*2+seed)>.1:
            p[lips] -= R[2,:,2]*(.002+.002*np.sin(t*23+seed))
        if look:
            turn = rotate(z=look)
            axis = R[2]@[0,.008,1.51,1]
            p[head] += pull*((p[head]-axis)@(turn-np.eye(3)).T)
            n[head] += pull*(n[head]@(turn-np.eye(3)).T)
    return act


@lru_cache(maxsize=96)
def loop(style,move):
    """Pose the skeleton now. Only cut the mesh at the distances the lens needs."""
    w = json.loads(style)
    i,age,b = w["seed"],w["age"],w["build"]
    child,old = np.clip([(17-age)/14,(age-49)/33],0,1)
    jaw,cheeks,nose,lips,full = np.random.default_rng([i,37]).uniform(-1,1,5)
    m = human.settled(dict(jaw=1+.14*jaw,cheeks=1+.14*cheeks,nose=1+.23*nose,lips=1+.25*lips,
                           full=.35+.32*full+.42*child+.6*(b-1)-.28*old,male=w["male"],age=max(0,(age-20)/60),build=b,waist=w["waist"],
                           shoulders=.93+.52*(b-1)-.1*child,bust=1-child,hips=1-.075*child,
                           freckles=w["skin"].get("freckles",.18),smile=.32*w.get("mood",0)) |
                      w.get("measures",{}) | w.get("body",{}) | {k:v for k,v in w.get("face",{}).items() if k in human.MEASURES})
    held = {q["on"]:q for q in w["wear"] if "on" in q}
    bones = {k:q for k,q in human.bones(m).items() if q["as"] not in ("finger","lid")}
    body = rig.skeleton(bones,.01,0,human.stance(m),human.palms(m))
    mover = body.mover
    actions = w.get("moves")
    clearance = max((min(8,(q.get("length",0)-52)*.15) for q in w["wear"] if "span" not in q),default=0)
    walk = move in ("walk","run") or bool(actions)
    burden = w.get("load",0)+sum(q.get("shoe",0)*.09 for q in w["wear"])
    feel = w.get("mood",0)
    stride,beat,swing,lean = np.random.default_rng(i).uniform(-1,1,4)
    mover.round *= (1+.073*beat+.1*old-.19*child+.003*burden-.07*feel)/w.get("rhythm",1)
    mover.pace = w.get("step",.635+.055*stride-.11*old-.06*child+.05*feel)*2/mover.round/(1+.007*burden)
    if w.get("together"): mover.pace = 1.26/mover.round
    mover.gait = copy(mover.gait)
    mover.gait.duty += .022*lean+.038*old-.018*feel
    mover.gait.lift *= 1.65+.56*swing+.66*child-.57*old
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
    keys = max(24 if walk else 12,len(track)*2 if isinstance(track,list) else 0)
    if actions:
        period = max((q.get("to",0) for q in actions if isinstance(q,dict)),default=0)
        if period<=0: raise ValueError("End moves with a to time in seconds")
        keys,step = int(np.ceil(period*30))+1,0
    swinging = [g for g in w["wear"] if "swing" in g]
    frames = []
    for u in np.arange(keys)/(keys-bool(actions)):
        a = 2*np.pi*u
        s,c = np.sin(a),np.cos(a)
        shift = {"body":{"move":[2.3*s,0,0]}} if move in ("talk","idle") else None
        pose,go,face = body.turned(period*u,actions or act,shift,0,None)
        go[1] += step*u
        if walk:
            a = 2*np.pi*(period*u/mover.round+.15)
            s,c = np.sin(a),np.cos(a)
            pose["body.1"] = pose.get("body.1",np.eye(3)) @ rotate(1+8*old+burden*.19+lean*2,2*s*lean,4*c*swing)
            pose["head"] = pose.get("head",np.eye(3)) @ rotate(-1-7*old-4*feel+.65*np.sin(2*a),lean*(1-2*s),2*s-4*c*swing)
        elif act=="idle":
            pose["head"] = rotate(6*np.sin(2*a),2*c,5*s if move=="talk" else 19*s)
            pose["body.1"] = rotate(1.8*c,3*s,4*c)
            if move=="sit":
                go += [0,-.02,-.42]
                for side in ("left_leg","right_leg"):
                    pose[side],pose[side+".1"],pose[side+".2"] = rotate(-89),rotate(91),rotate(-2)
        for sign,arm in ((1,"left_arm"),(-1,"right_arm")):
            aim = None
            if move=="clap": aim = [(sign*.38,.52,-.8),(-sign*.75,1,.4),(-sign*(.67+.48*c),.7,.8)]
            elif move=="talk" and sign>0: aim = [(.25,.23,-.9),(-.2+.24*c,1,.12+.55*s),(-.35,1,.34+.52*s)]
            elif act=="idle" or walk:
                if arm.replace("arm","hand") in held: aim = [(sign*.32,.08*s,-1),(.02,.13,-1),(0,0,-1)]
                elif move=="sit": aim = [(sign*.3,.34,-1),(-sign*.36,1,-.2),(0,1,-.3)]
                else: pose[arm] = pose.get(arm,np.eye(3)) @ rotate(sign*(8*swing+5*feel-.36*burden)*c if walk else 3*s,sign*(-3-max(0,clearance)-(b-1)*13))
            if aim: pose.update(mover.reach(arm,aim,1))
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
        frames.append(np.concatenate((np.concatenate((R,T[:,:,None]),2),free)))
    transforms = np.asarray(frames,"f4").transpose(1,3,0,2).reshape(-1,keys*3)
    @lru_cache(None)
    def level(j,head):
        v,t,panels,ties,hair = tailor(w,m,j,head)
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
        if panels:
            # Tapered collisions follow the skeleton. Hanging cloth receives no leg weights.
            over = {}
            for sign,side,off in ((1,"left_",0),(-1,"right_",7)):
                for part,k in (("arm",3+off),("leg",6+off)):
                    limb = side+part
                    if limb in w.get("missing",[]): continue
                    chain = np.asarray(bones[limb]["points"])*.01
                    rows = []
                    for h in range(2):
                        a = np.asarray(frames)[:,k+h]
                        for x,y,z,r in chain[h:h+2]:
                            radius = r*b
                            if part=="arm" and z>1.3: radius *= .72
                            rows.append(np.column_stack((a@[x,y,z,1],np.full(keys,radius))))
                    over[limb] = np.stack(rows,1)
            legs = [v for k,v in over.items() if k.endswith("leg")]
            if legs:
                over["body"] = np.concatenate(legs,1)
                over["body"][:,:,3] += [.016,.014,.014,.016]*len(legs)
                if any("legs" in q for q in w["wear"]): over["body"][:,:,3] += .009
                over["body"][:,3::4,3] += .013
            wind = np.array(w.get("wind",[0,0]))+[0,step/period]
            drape.dress(p,n,v,panels,over,period,wind,not actions)
        for cap,seam in ties:
            # The last few rows bend over the deltoid. Blend the pull of the stitch into the sleeve.
            rim = cap[:,-1]
            p[:,rim] = p[:,seam]
            n[:,rim] = n[:,seam]
            for _ in range(3):
                for field in (p,n):
                    arc = field[:,cap]
                    field[:,cap[:,1:-1]] = (arc[:,:,:-2]+2*arc[:,:,1:-1]+arc[:,:,2:])*.25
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
        if head<3: poses[0].awake = awake(v,frames,w)
        return poses
    return level,period,step
