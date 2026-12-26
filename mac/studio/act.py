"""Seek a list of deeds. The path, the fingers and the prop all read the same clock."""
from functools import lru_cache
import json
import re

import numpy as np

from .body import GOALS, SIDE, body, goals
from .locomotion import ease, plan_route
from .sculpt import Figure, Sculpt, norm, rotate, pigment, FABRIC

VERBS = {
    "walk":dict(approach=.38), "run":dict(approach=.48,run=1,lean=9,speed=1.8),
    "limp":dict(approach=.38,limp=.85,speed=.75),
    "sit":dict(sitting=True,seconds=.83), "stand up":dict(sitting=False,seconds=.74),
    "wait":dict(seconds=1),
    "climb":dict(rungs=True), "jump off":dict(flight=.15,land=[0,.56,0]),
    "shake hands":dict(join_r=[0,0,0],beat=2.1,bob=.047,seconds=1.8),
    "dance in hold":dict(join_l=[.39,0,0],join_r=[-.39,0,0],beat=.65,sway=.86,bob=.04,seconds=4),
    "hug":dict(join_l=[.21,-.23,.09],join_r=[-.21,-.21,-.06],lean=11,seconds=2.3),
    "fight stance":dict(reach_l=[-.12,-.64,.25],reach_r=[.2,-.37,.26],grip_l="fist",grip_r="fist",drop=.06,lean=15),
    "scratch":dict(reach_r=[.25,-.18,.48],fingers_r=[.7,0,.8],grip_r="cup",lean=8),
    "talk":dict(reach_l=[.06,-.62,-.37],fingers_l=[-.35,-.7,.3],beat=1.2,sway=.21,seconds=2.4),
    "throw":dict(release=.4,velocity=[0,-3,2.5]),
    "drop":dict(release=.1,velocity=[0,0,0]),
    "hand over":dict(beats=[dict(at=0,touch=1,grasp=1,carry=1),dict(at=.62,touch=1,grasp=1,offer=1),
                            dict(at=.85,touch=1,offer=1),dict(at=1.35,offer=1)]),
    "put back":dict(beats=[dict(at=0,touch=1,grasp=1,carry=1),dict(at=.65,touch=1,grasp=1,lean=12),
                            dict(at=.8,touch=1,lean=12),dict(at=1.24)]),
    "pour":dict(beats=[dict(at=0,carry=1),dict(at=.6,carry=1,tilt=72),dict(at=1.3,carry=1,tilt=96),dict(at=1.96,carry=1)]),
    "stir":dict(beats=[dict(at=0),dict(at=.52,touch=1,lean=10),dict(at=.65,touch=1,grasp=1,lean=10),
                       dict(at=2.2,touch=1,grasp=1,lean=10,turns=2),dict(at=2.36,touch=1,lean=10,turns=2),dict(at=2.8,turns=2)]),
    "drink":dict(beats=[dict(at=0),dict(at=.55,touch=1,lean=9),dict(at=.7,touch=1,grasp=1,lean=9),
                       dict(at=1.38,touch=1,grasp=1,sip=1,tilt=-19),
                       dict(at=1.9,touch=1,grasp=1,sip=1,tilt=-51),
                       dict(at=2.65,touch=1,grasp=1,lean=9),dict(at=2.8,touch=1,lean=9),dict(at=3.3)]),
    "take":dict(beats=[dict(at=0),dict(at=.54,touch=1,lean=12),dict(at=.7,touch=1,grasp=1,lean=12),
                        dict(at=1.24,touch=1,grasp=1,carry=1)]),
    "open":dict(beats=[dict(at=0),dict(at=.52,touch=1,lean=10),dict(at=.7,touch=1,grasp=1,lean=10),
                        dict(at=1.6,touch=1,grasp=1,swing=68),dict(at=2,swing=68)]),
    "stumble":dict(beats=[dict(at=0),dict(at=.23,lean=34,drop=.11,reach_l=[.32,-.83,.24],reach_r=[-.51,-.64,.48]),
                         dict(at=.49,lean=29,drop=.16,reach_l=[.61,-.5,.29],reach_r=[-.75,-.52,.05]),dict(at=1.24)]),
    "jump":dict(flight=.23),
    "move":dict(transport=True,hand="both",route=[dict(walk=1.5)]),
    "help":dict(transport=False,hand="both",route=[dict(walk=-1.5)]),
}
VERBS["catch"] = VERBS["take"]
VERBS["taste"] = dict(VERBS["drink"],speed=1.5)
VERBS.update({k.replace("_"," "):v for k,v in GOALS.items() if k.replace("_"," ") not in VERBS})
PACE = {"slowly":dict(speed=.66),"in a hurry":dict(speed=1.45),"tired":dict(speed=.76,tired=1),
        "angry":dict(speed=1.25,lean=7,grip_l="fist",grip_r="fist")}


def read(word,verbs=VERBS):
    q = dict(like=word) if isinstance(word,str) else word.copy()
    name = q.pop("like","").strip().replace("_"," ")
    if by:=re.search(r" by (\d*\.?\d+)$",name):
        q.setdefault("by",float(by[1]))
        name = name[:by.start()]
    for mood,row in PACE.items():
        if name.startswith(mood+" ") or name.endswith(" "+mood):
            q = row|q
            name = name.removeprefix(mood+" ").removesuffix(" "+mood)
    verb = max((k for k in verbs if name==k or name.startswith(k+" ")),key=len,default="")
    if name and not verb: raise ValueError(f"No deed called {name}. Try describe verb or give beats")
    if name!=verb:
        q.setdefault("thing",re.sub(r"^(?:(?:from|to|on|with|the|a|at) )+","",name[len(verb):].strip()).replace(" ","_"))
    return verbs.get(verb,{})|q


@lru_cache(maxsize=32)
def sites(mesh):
    # Look down the local upright. A loop sticking out past the rim gives a second, thinner grip.
    p = mesh.positions
    lo,hi = p.min(0),p.max(0)
    ring = p[p[:,2]>=hi[2]-.002*(hi[2]-lo[2])]
    top = .5*(ring.min(0)+ring.max(0))
    mid = top.copy()
    mid[2] = (hi[2]+lo[2])*.5
    r = np.ptp(p[:,1])*.5
    out = dict(seat=top,opening=top,hold=mid,hinge=[lo[0],mid[1],lo[2]],radius=r,rim=np.ptp(ring[:,1])*.5)
    # A back or an armrest may be higher than the broadest flat top.
    tri = (p[mesh.corners] if hasattr(mesh,"corners") else p).reshape(-1,3,3)
    a,b,c = tri.transpose(1,0,2)
    area = np.cross(b-a,c-a)
    level = area[:,2]>.99*np.linalg.norm(area,axis=1)
    if level.any():
        _,group = np.unique(a[level,2].round(4),return_inverse=True)
        surface = np.bincount(group,area[level,2]).argmax()
        seat = tri[level][group==surface].reshape(-1,3)
        out["seat"] = .5*(seat.min(0)+seat.max(0))
    for suffix,s in SIDE:
        end = (hi if s>0 else lo)[0]
        tip = p[s*(p[:,0]-end)>-.016]
        if s*(end-mid[0])>1.15*r and np.ptp(tip[:,1])<r and np.ptp(tip[:,2])>.32*np.ptp(p[:,2]):
            out["hold"+suffix] = [end-s*np.ptp(tip[:,1])*.5,mid[1],mid[2]]
            out["radius"] = np.ptp(tip[:,1])*.5
    return out


@lru_cache(maxsize=16)
def faces(mesh,scale):
    from scipy.spatial import cKDTree
    p = mesh.positions*scale
    tri = p[mesh.corners] if hasattr(mesh,"corners") else p
    tri = tri.reshape(-1,3,3)
    edges = np.roll(tri,-1,axis=1)-tri
    normal = np.cross(edges[:,0],edges[:,1])
    ok = np.linalg.norm(normal,axis=1)>1e-13
    if not ok.any(): raise ValueError("Give a solid prop with triangle faces")
    centers = tri.mean(1)
    bins = np.frexp(np.linalg.norm(tri-centers[:,None],axis=-1).max(1))[1]
    groups = []
    for power in np.unique(bins[ok]):
        ids = np.flatnonzero(ok & (bins==power))
        groups.append((cKDTree(centers[ids]),ids,2.**power))
    return groups,tri,edges,norm(normal),tri.min(1),tri.max(1)


def contact(obj,points):
    # A triangle cannot beat the nearest centre if it lies farther away than its own radius beyond it.
    scale = np.linalg.norm(obj.transform,axis=0)
    axes = obj.transform/scale
    p = (points-obj.position)@axes
    groups,tri,edges,n,lo,hi = faces(obj.mesh,tuple(scale))
    bound = np.minimum.reduce([tree.query(p)[0] for tree,_,_ in groups])
    pairs = []
    for tree,index,radius in groups:
        near = tree.query_ball_point(p,bound+radius)
        pairs.append((np.repeat(np.arange(len(p)),list(map(len,near))),index[np.concatenate(near).astype(int)]))
    i,ids = map(np.concatenate,zip(*pairs))
    # A long handle can have hundreds of narrow triangles with the same bounding sphere.
    # Reject their boxes before making the three edge vectors for every pad sample.
    keep = np.ones(len(i),bool)
    for axis in range(3):
        keep &= (lo[ids,axis]<=p[i,axis]+bound[i]) & (hi[ids,axis]>=p[i,axis]-bound[i])
    i,ids = i[keep],ids[keep]
    e,N = edges[ids],n[ids]
    d = p[i,None]-tri[ids]
    above = (d[:,0]*N).sum(-1)
    inside = (np.cross(e,d)*N[:,None]).sum(-1).min(-1)>=0
    along = np.clip((d*e).sum(-1)/(e*e).sum(-1),0,1)
    distance = np.where(inside,abs(above),np.linalg.norm(d-e*along[...,None],axis=-1).min(-1))
    best = np.full(len(p),np.inf)
    np.minimum.at(best,i,distance)
    hit = np.flatnonzero(distance==best[i])
    hit = hit[np.unique(i[hit],return_index=True)[1]]
    return np.copysign(distance[hit],above[hit]),N[hit]@axes.T


@lru_cache(maxsize=16)
def player(row):
    b = body(json.loads(row))
    for i,(mask,bone,*rest) in enumerate(b.bands):
        if bone.startswith("hand"):
            fingers = b.weights[:,21:].sum(1)>.65
            b.bands[i] = mask[~fingers[mask]],bone,*rest
            b.hems[fingers,0] = -.02
    # Round the outer edge of the bent elbow with the same fold weights as the armpit.
    elbow = b.weights[b.fold,19:21].sum(1)
    b.relax[:,0] += .21*np.minimum(elbow,1-elbow)*2
    return b


def climb(levels,place,facing,h):
    # Keep three points planted while the next foot or hand goes up.
    feet = [place+facing@[s*.052*h,0,0] for _,s in SIDE]
    def grip(z,s):
        return min(levels,key=lambda r:abs(r[2]-z-.82*h))+facing@[s*.11*h,.053*h,.021*h]
    hands = [grip(place[2],s) for _,s in SIDE]
    beats = [dict(at=0)]
    steps = [r for r in levels if r[2]<=levels[-1][2]-.72*h] or levels[:1]
    for i,rung in enumerate([*steps,steps[-1]]):
        a = i%2
        hands[1-a] = grip(rung[2],2*a-1)
        foot = rung+facing@[(1-2*a)*.052*h,.09*h,0]
        for spot in (feet[a],(feet[a]+foot)*.5+facing@[0,.06*h,.06*h],foot):
            feet[a] = spot
            beats.append(dict(at=.23*len(beats),foot_l=feet[0],foot_r=feet[1],to=np.mean(feet,0)+facing@[0,.127*h,-.07*h],
                              knee_l=[1.4,-1,0],knee_r=[-1.4,-1,0],hand_l=hands[0],hand_r=hands[1],lean=6,
                              fingers_l=[0,-1,.15],fingers_r=[0,-1,.15],edge_l=[-1,0,0],edge_r=[1,0,0],grip_l="handle",grip_r="handle"))
    beats.append(dict(at=beats[-1]["at"]+.33,to=np.mean(feet,0)))
    return beats


@lru_cache(maxsize=128)
def movement(key,path,seconds,seat0,seat1,load,gravity,tired,limp,drop):
    from scipy.interpolate import CubicSpline
    from .locomotion import balance
    b = player(key)
    j,q = b.joints,b.who
    h = q["height"]*.01
    old = np.clip((q["age"]-45)/40,0,1)
    reserve = (1-.42*old-.21*tired)*np.sqrt(23/q["bmi"])
    n = max(17,7*path.summary["steps"]+1,3*len(drop))
    u = np.linspace(0,1,n)
    dt = seconds/(n-1)
    steps = [path.pose(t*path.starts[-1],1+.42*np.clip((q["bmi"]-22)/18,0,1)) for t in u]
    feet = np.array([[p.feet[s][0][:2] for _,s in SIDE] for p in steps])*h/1750
    planted = np.array([[p.feet[s][-1] for _,s in SIDE] for p in steps],float)
    planted[:,1] *= 1-.86*limp
    support = (feet*planted[:,:,None]).sum(1)/planted.sum(1)[:,None]
    # During double support it costs less to stay near the middle of the stride.
    support[:,1] *= .35
    rise = np.array([p.move.rise*p.activity for p in steps])*h/1750
    depth = np.interp(u,*zip(*drop))*h
    hip = np.column_stack((np.zeros(n),.43*depth))
    hip[:,1] -= .16*rise
    free = np.ones(n)
    seated = np.zeros(n)
    if seat0 or seat1:
        v = u if seat0 else 1-u
        if seat0 and seat1: v = np.zeros(n)
        # Take pressure off the seat before leaving it. On the way down the feet brake the fall.
        off = np.clip((v-.21-.1*old)/(.79-.1*old),0,1)
        seated = 1-off**2*(3-2*off)
        free = np.clip((v-.07)/.26,0,1)
        seat = np.array(seat0 or seat1)
        hip += seated[:,None]*seat[:2]
        depth += seated*(j["pelvis"][2]-seat[2]-.041*h)
        support[:,1] -= .04*h*seated
    # Segment centres along the fitted chain. Both upper arms hang from the shoulders.
    length = j["head"][2]-j["pelvis"][2]
    lever = sum(m*(j[k][2]-j["pelvis"][2]) for m,k in
                ((.32,"spine_02"),(.10,"upperarm_l"),(.081,"head")))/length
    cargo = np.array([0,-.2*h])*np.interp(u,*zip(*load))[:,None]/q["weight"]
    shift,bend = balance(dt,gravity,.54*h-depth,lever,hip,support,cargo,reserve,free)
    # Keep the hips pinned at full contact. Give the shoulders time to catch up to the pelvis.
    envelope = np.minimum(1,5*np.minimum(u,1-u))[:,None]
    shift = (shift-hip)*envelope*(1-seated[:,None]**4)
    bend = np.degrees(np.arctan(bend/length))*envelope
    bend[:,1] *= 1-.27*old
    yaw = np.array([p.swing*p.activity for p in steps])
    delayed = lambda v,s: np.interp(u-s/seconds,u,v)
    return CubicSpline(u,np.column_stack((seated,shift,bend,delayed(yaw,.085),delayed(yaw,.16),
                                          delayed(bend[:,1],.13)-bend[:,1])),bc_type="clamped")


def perform(t,settings,seed,color,pos,heading,props):
    """Resolve named places on the original mesh, in its own units, before moving anything."""
    who = settings.get("who",settings.get("physique",dict(like="athlete",height=100*settings.get("height",1.75))))
    key = json.dumps(dict(seed=seed)| (dict(like=who) if isinstance(who,str) else who))
    b = player(key)
    h = b.who["height"]*.01
    size = h/1.75
    verbs = VERBS|{k:read(v) for k,v in settings.get("verbs",{}).items()}
    rows = [read(w,verbs) for w in settings["do"]]
    held = None
    place,seat,last,start = np.asarray(pos,float),None,None,0.
    for i,row in enumerate(rows):
        name = row.get("thing")
        gravity = row.get("gravity",settings.get("gravity",9.81))
        kg = 0
        if row.get("sitting"): name = name or last
        name = name or held
        if name:
            if name not in props: raise ValueError(f"Give {name} a name in the scene before the person")
            obj = props[name]
            given = getattr(obj,"sites",{})
            spec = sites(obj.mesh)|given
            kg = spec.get("kg",0)
            if site:=row.get("site"):
                if site not in spec: raise ValueError(f"Give {name} a {site} point in sites, in local XYZ")
                spec["hold"] = spec[site]
            if pair:=row.get("handles"):
                for (k,_),key in zip(SIDE,pair):
                    if key not in spec: raise ValueError(f"Give {name} a {key} point in sites")
                    spec["hold"+k] = spec[key]
            elif "hold" in given or site:
                for k in ("hold_l","hold_r"):
                    if k not in given: spec.pop(k,None)
            P,M = obj.position,obj.transform
            last = name
        facing = rotate(z=heading)
        route = row.get("route",[])
        # Stand just in front of the seat, with the back behind the hips.
        sitting = row.get("sitting") or i+1<len(rows) and rows[i+1].get("sitting")
        if "approach" in row or row.get("sitting") and name and np.linalg.norm((P+M@spec["seat"]-place)[:2])>.31*h:
            distance = h
            if name:
                delta = P+M@spec["seat"]-place
                if sitting: delta -= .19*h*norm(M[:,1])
                angle = np.degrees(np.arctan2(delta[0],-delta[1]))
                distance = np.linalg.norm(delta[:2])-(0 if sitting else row["approach"]*size)
                turn = (angle-heading+180)%360-180
                finish = (np.degrees(np.arctan2(M[1,0],M[0,0]))-angle+180)%360-180 if sitting else 0
                route = [dict(turn=turn)] if abs(turn)>.01 else []
            if distance>.001: route = route+[dict(walk=distance)]
            if name and abs(finish)>.01: route.append(dict(turn=finish))
        path = plan_route(dict(route=route,height=h)) if route else None
        beats = row.get("beats")
        if row.get("rungs"):
            if not name or "rungs" not in spec: raise ValueError("Give the ladder sites with rungs, a list of local XYZ centres from the bottom up")
            beats = climb([P+M@v for v in spec["rungs"]],place,facing,h)
        if min(row.get(k,1) for k in ("speed","seconds","flight","release"))<=0:
            raise ValueError("Give positive speed, seconds, flight and release, for example speed=1.2")
        if "flight" in row:
            land = np.array(row.get("land",place),float)
            top = max(place[2],land[2])+row["flight"]
            up,down = np.sqrt(2*(top-np.array([place[2],land[2]]))/gravity)
            air = up+down
            beats = [dict(at=0),dict(at=.31,drop=.1,lean=22),dict(at=.45),
                     dict(at=.45+up,reach_l=[.6,-.23,.48],reach_r=[-.67,-.23,.41]),
                     dict(at=.45+air),dict(at=.61+air,drop=.16,lean=32),dict(at=1.1+air)]
        carry = place+facing@[0,-(.38-.09*kg/(kg+4))*size,.64*h]
        if "release" in row:
            if not name: raise ValueError("Name a prop or take it first")
            velocity = facing@row.get("velocity",[0,0,0])
            at = carry-M@spec["hold"]
            bottom = at[2]+(obj.mesh.positions@M[2]).min()
            fall = (velocity[2]+np.sqrt(velocity[2]**2+2*gravity*max(0,bottom-place[2])))/gravity
            release = row["release"]
            beats = [dict(at=0,touch=1,grasp=1,carry=1),dict(at=release,touch=1,grasp=1,carry=1),
                     dict(at=release+max(.45,fall),lean=8)]
        step = path.starts[-1] if path else 0
        span = beats[-1]["at"] if beats else step or 1.35
        approach = step if "sitting" in row else 0
        if approach: span = 1
        if beats and any(a["at"]>=b["at"] for a,b in zip(beats,beats[1:])): raise ValueError("Give beats increasing at times in seconds")
        speed = row.get("speed",1)*settings.get("tempo",1)
        strain = np.clip((b.who["age"]-45)/40,0,1)+.64*row.get("tired",0)
        speed /= 1+strain*(.72 if "sitting" in row else .24)+.65*kg/b.who["weight"]
        end = row.get("by",start+(approach+row.get("seconds",span))*np.sqrt(size)/speed)
        if end<=start or span<=0: raise ValueError("Give a positive duration or a later by in seconds")
        u = np.clip((t-start)/(end-start),0,1)
        if "release" in row:
            dt = np.clip(span*u-release,0,fall)
            if dt>0:
                obj.position,obj.moved = at+velocity*dt-[0,0,gravity*.5*dt*dt],True
                held = None
        walked = step*u
        support = seat
        if "sitting" in row:
            if approach:
                f = approach/(approach+row.get("seconds",span))
                walked = min(step,walked/f)
                u = max(0,(u-f)/(1-f))
            seat = (P+M@spec["seat"] if name else place+facing@[0,.19*h,.25*h]) if row["sitting"] else None
        if t<=end or i==len(rows)-1: break
        if beats: place = np.asarray(beats[-1].get("to",place))
        if "flight" in row: place = land
        if beats and name:
            tail = beats[-1]
            if "carry" in tail or any("grasp" in beat for beat in beats):
                held = name if tail.get("carry") else None
            if tail.get("offer"):
                obj.position,obj.moved = np.asarray(row["meet"])-M@spec["hold"],True
            if tail.get("swing"):
                pivot = M@spec["hinge"]
                D = rotate(z=tail["swing"])
                obj.position,obj.transform,obj.moved = P+pivot-D@pivot,D@M,True
        if path:
            path = path.moves[-1]
            if row.get("transport") and name: obj.position,obj.moved = P+facing@(path.origin*size*.001),True
            place = place+facing@(path.origin*size*.001)
            heading += path.heading
        start = end

    course = path or plan_route(dict(route=[dict(wait=1)],height=h))
    path = course.pose(walked,1+.42*np.clip((b.who["bmi"]-22)/18,0,1))
    travel = facing@(path.origin*size*.001)
    place = place+travel
    heading += path.heading
    facing = rotate(z=heading)
    if "flight" in row:
        elapsed = np.clip(span*u-.45,0,air)
        place += (land-place)*(elapsed/air)+[0,0,gravity*.5*elapsed*(air-elapsed)]
    if "sitting" in row: beats = [dict(at=0),dict(at=span)]
    carry = place+facing@[0,-(.38-.09*kg/(kg+4))*size,.64*h]
    if "transport" in row:
        if not name: raise ValueError("Give the object to move, as in move the sofa")
        if row["transport"]: P = P+travel
        beats = [dict(at=a,touch=1,grasp=1) for a in (0,span)]
    if not beats:
        pose = {} if route else row
        beats = [dict(at=0),dict(pose,at=.32*span),dict(pose,at=.76*span),dict(at=span)]
    if held==name and held and not any("touch" in q for q in beats):
        beats = [dict(touch=1,grasp=1,carry=1)|q for q in beats]
    def local(point): return None if point is None else tuple(facing.T@(point-place))
    load = tuple((r["at"]/span,kg*r.get("grasp",0)) for r in beats)
    drop = tuple((r["at"]/span,r.get("drop",0)) for r in beats)
    motion = movement(key,course,end-start,local(support),local(seat),load,gravity,row.get("tired",0),row.get("limp",0),drop)
    state = motion(u)
    if "sitting" in row:
        amount = 1-state[0] if support is not None else state[0]
        u = .5-np.sin(np.arcsin(np.clip(1-2*amount,-1,1))/3)
    samples = goals(beats,u*span)
    def val(k): return sum(w*q.get(k,0) for w,q in samples)
    def seated(p): return {} if p is None else dict(seat=p,lap=.72,lean=7)
    look = place+facing@[0,-2,.91*h-.41*size*(seat is not None)]
    if "meet" in row: look = np.asarray(row["meet"])+facing@[0,-.35,.29]
    if name and not route and "sitting" not in row and not held and not row.get("rungs"):
        attention = ease(u*5)*ease((1-u)*5)*(1-val("sip"))
        look += attention*(P+M@spec["hold"]-look)
    phase = 1.68*t+seed
    look += facing@[.09*np.sin(phase*.64)+.025*path.lead,0,.06*np.cos(phase)]
    if "sitting" in row: look[2] += .41*size*(1-u)*(1 if seat is not None else -1)
    look[2] += val("sip")*.53*size
    base = dict(to=place+[0,0,val("lift")],heading=heading,_path=path,_motion=state,gaze=look,
                breath=np.sin(phase),lean=.8*np.sin(phase)+row.get("lean",0)*np.sin(np.pi*u),
                tired=row.get("tired",0),limp=row.get("limp",0),run=row.get("run",0))
    eyes_at = look.copy()
    if i+1<len(rows) and (target:=rows[i+1].get("thing")) in props:
        aim = props[target].position-look
        eyes_at += ease(1+(t-end)/.48)*aim
        look += .32*ease(1+(t-end)/.20)*aim
    track = []
    for beat in beats:
        one = seated(support if beat["at"]==0 else seat)
        q = base|one|beat
        if "like" in beat: q = base|one|read(beat,verbs)
        q.pop("route",None)
        q.pop("beats",None)
        for k,s in SIDE:
            if "join"+k not in q: continue
            if "meet" not in row: raise ValueError("Give both people the same meet point in metres, for example [0,0,1.2]")
            palm = np.asarray(row["meet"])+facing@q["join"+k]+[0,0,q.get("bob",0)*np.sin(2*np.pi*t*q.get("beat",1))]
            q["hand"+k] = palm+facing@[s*.018,.087,0]
            q["fingers"+k],q["edge"+k],q["grip"+k] = [0,-1,0],[0,0,1],"cup"
            q["_align"+k] = facing
        track.append(q)
    reach,grasp = val("touch"),val("grasp")
    grips = {}
    if val("offer") and "meet" not in row: raise ValueError("Give the handover point as meet=[x,y,z] in metres")
    if reach or val("swing") or val("offer"):
        if not name: raise ValueError("Give a thing to reach for, as in drink from the cup")
        def bind(eyes,R,chest,active):
            scale = np.linalg.norm(M,axis=0)
            pivot = M@spec["hinge"]
            D = rotate(z=val("swing"))@facing@rotate(val("tilt"))@facing.T
            at = P+pivot-D@pivot if val("swing") else P+M@spec["hold"]-D@M@spec["hold"]
            lip = eyes+R@[0,-.092*size,-.068*size]
            rim = M@spec["opening"]+facing[:,1]*spec["rim"]*scale[1]
            at += val("sip")*(lip-D@rim-at)
            at -= facing[:,1]*(.18*size*val("sip")*(1-val("sip")))
            at += val("carry")*(carry-D@M@spec["hold"]-at)
            angle = val("turns")*2*np.pi
            at += facing@[.047*np.sin(angle),.047*(1-np.cos(angle)),0]
            if val("offer"): at += val("offer")*(np.asarray(row["meet"])-D@M@spec["hold"]-at)
            if "release" not in row or not dt: obj.position,obj.transform,obj.moved = at,D@M,True
            handles = [spec["hold"+k] for k,_ in SIDE if "hold"+k in spec] or [spec["hold"]]
            side = row.get("hand","both" if spec.get("kg",0)>2*size or spec["rim"]*scale[1]>.11*size else
                           "left" if facing[:,0]@(P+M@spec.get("hold_l",spec["hold"])-place)>0 else "right")
            for suffix,s in SIDE:
                if side not in ("both","left" if s>0 else "right"): continue
                handle = max(handles if s>0 else handles[::-1],key=lambda v:s*facing[:,0]@M@v)
                center = at+D@M@handle
                radius = spec["radius"]*scale[1]
                orient = D@facing@rotate(z=-s*57*val("sip"))
                # Come round the side of the handle. A straight line from the lap cuts through the cup.
                wrist = center+orient@[s*(radius+(.021+.15*(1-reach))*size),.105*size,.09*size*(1-reach)]
                def surface(points,c=center,r=radius,axes=orient):
                    return np.linalg.norm((points-c)@axes[:,:2],axis=1)-r
                if grasp>.99: grips[suffix] = wrist
                for _,q in active:
                    if q.get("touch"):
                        q["hand"+suffix] = wrist
                        q.setdefault("elbow"+suffix,[s*.32,.18,-1])
                        q["fingers"+suffix] = -chest.T@orient[:,1]
                        q["edge"+suffix] = chest.T@orient[:,2]
                        q["hold"+suffix] = surface
                        q["grip"+suffix] = [.12+grasp*max(.23,.88-25*radius/size)]+[.12+.88*grasp]*4
        for q in track: q["_bind"] = bind
    # The body reads its own clock for breathing and small gestures.
    for q in track: q["at"] = t+(q["at"]-u*span)
    p = b.pose(t,do=track)
    report = {}
    for k,wrist in grips.items():
        # The curl stops at the straight grip. Fit the soft pads to the bends of the real handle.
        pads = [np.flatnonzero(p.weights[:,list(b.joints).index(f+"_03"+k)]>.5) for f in ("thumb","index","middle","ring","pinky")]
        ids = np.concatenate(pads)
        if not len(ids): continue
        d,n = contact(obj,p.points[ids])
        p.points[ids] += n*np.clip(.0003-d,0,.008)[:,None]
        d,_ = contact(obj,p.points[ids])
        near = [round(float(v.min()*1000),2) for v in np.split(d,np.cumsum(list(map(len,pads)))[:-1]) if len(v)]
        error = float(np.linalg.norm(p.joints["hand"+k]-wrist))
        report["left" if k=="_l" else "right"] = dict(prop=name,phase="hold",held=error<.001,
            target_m=wrist.round(6).tolist(),error_m=round(error,6),pads_mm=near)
    if report:
        from .clay import normals
        p.normals = normals(p.points,p.triangles)
    from .head import speak
    skin = settings.get("skin","#b67953")
    out,face = Sculpt(),Sculpt()
    R = p.frames[list(b.joints).index("head")]
    eyes = p.joints["head"]+R@[0,.016*size,.04*size]
    blink = (t+.45*seed+.9)%3.67-1.64
    gaze = R.T@norm(eyes_at-eyes)
    opts = dict(head=dict(age=b.who["age"],male=b.who["sex"]))|settings
    speak(face,t,opts,seed,skin,opts.get("hair","#34201b"),opts.get("eyes","#57827a"),
          ease(min(1+blink/.065,1-(blink-.022)/.119)),np.clip(gaze[[0,2]]*2,-1,1))
    for v,n,a,ix in face.parts: out.parts.append((eyes+v@R.T*(size*.001),n@R.T,a,ix))
    # Roll the collar in toward the neck so the cut cannot show the sky.
    ring = p.points[p.ring]
    center = ring.mean(0)
    out.patch(np.stack([np.vstack((r,r[0])) for r in (ring,center+.78*(ring-center)+R[:,2]*.004,center+.45*(ring-center))]),pigment(color),FABRIC,loop=True)
    for _,m in p.parts(color,skin): out.parts.append((m.positions,m.normals,m.surface,m.corners))
    mesh = Figure(*out.shared())
    mesh.joints = p.joints|dict(eyes=eyes)
    for k,s in SIDE:
        sole = b.feet & (b.points[:,0]*s>0)
        for label,sign in (("heel",1),("toe",-1)):
            edge = np.flatnonzero(sole & ((b.points[:,1]-b.joints[("foot" if sign>0 else "ball")+k][1])*sign>0))
            if len(edge): mesh.joints[label+k] = p.points[edge[b.points[edge,2].argmin()]]
    mesh.deed = dict(start=round(start,4),end=round(end,4),planted=[k for k,s in SIDE if path.feet[s][-1] and not val("lift") and not row.get("rungs") and not ("flight" in row and 0<elapsed<air)])
    mesh.grasps = report
    return mesh
