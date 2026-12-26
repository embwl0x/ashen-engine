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
    "shake hands":dict(join_r=[0,0,0],beat=2.1,bob=.047,seconds=1.8),
    "dance in hold":dict(join_l=[.39,0,0],join_r=[-.39,0,0],beat=.65,sway=.86,bob=.04,seconds=4),
    "hug":dict(join_l=[.21,-.23,.09],join_r=[-.21,-.21,-.06],lean=11,seconds=2.3),
    "fight stance":dict(reach_l=[-.12,-.64,.25],reach_r=[.2,-.37,.26],grip_l="fist",grip_r="fist",drop=.06,lean=15),
    "scratch":dict(reach_r=[.25,-.18,.48],fingers_r=[.7,0,.8],grip_r="cup",lean=8),
    "talk":dict(reach_l=[.06,-.62,-.37],fingers_l=[-.35,-.7,.3],beat=1.2,sway=.21,seconds=2.4),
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
    "jump":dict(beats=[dict(at=0),dict(at=.32,drop=.13,lean=28),dict(at=.64,lift=.23,reach_l=[.45,-.32,.68],reach_r=[-.52,-.29,.65]),
                       dict(at=.94,drop=.14,lean=27),dict(at=1.44)]),
}
VERBS["taste"] = dict(VERBS["drink"],speed=1.5)
VERBS.update({k.replace("_"," "):v for k,v in GOALS.items() if k.replace("_"," ") not in VERBS})
PACE = {"slowly":dict(speed=.66),"in a hurry":dict(speed=1.45),"tired":dict(speed=.76,tired=1),
        "angry":dict(speed=1.25,lean=7,grip_l="fist",grip_r="fist")}


def read(word,verbs=VERBS):
    q = dict(like=word) if isinstance(word,str) else word.copy()
    name = q.pop("like","").strip().replace("_"," ")
    if by:=re.search(r" by ([.\d]+)$",name):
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
    for suffix,s in SIDE:
        end = (hi if s>0 else lo)[0]
        tip = p[s*(p[:,0]-end)>-.016]
        if s*(end-mid[0])>1.15*r and np.ptp(tip[:,1])<r and np.ptp(tip[:,2])>.32*np.ptp(p[:,2]):
            out["hold"+suffix] = [end-s*np.ptp(tip[:,1])*.5,mid[1],mid[2]]
            out["radius"] = np.ptp(tip[:,1])*.5
    return out


@lru_cache(maxsize=16)
def player(row):
    b = body(json.loads(row))
    for i,(mask,bone,*rest) in enumerate(b.bands):
        if bone.startswith("hand"):
            fingers = b.weights[:,23:].sum(1)>.1
            b.bands[i] = mask[~fingers[mask]],bone,*rest
            b.hems[fingers,0] = -.02
    return b


def perform(t,settings,seed,color,pos,heading,props):
    """Resolve named places on the original mesh, in its own units, before moving anything."""
    who = settings.get("physique",dict(like="athlete",height=100*settings.get("height",1.75)))
    b = player(json.dumps(dict(seed=seed)| (dict(like=who) if isinstance(who,str) else who)))
    h = b.who["height"]*.01
    size = h/1.75
    verbs = VERBS|{k:read(v) for k,v in settings.get("verbs",{}).items()}
    rows = [read(w,verbs) for w in settings["do"]]
    held = None
    place,seat,last,start = np.asarray(pos,float),None,None,0.
    for i,row in enumerate(rows):
        name = row.get("thing")
        if row.get("sitting"): name = name or last
        name = name or held
        if name:
            if name not in props: raise ValueError(f"Give {name} a name in the scene before the person")
            obj = props[name]
            given = getattr(obj,"sites",{})
            spec = sites(obj.mesh)|given
            if site:=row.get("site"):
                if site not in spec: raise ValueError(f"Give {name} a {site} point in sites, in local XYZ")
                spec["hold"] = spec[site]
            if "hold" in given or site:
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
        step = path.starts[-1] if path else 0
        span = beats[-1]["at"] if beats else step or 1.35
        approach = step if "sitting" in row else 0
        if approach: span = 1
        if beats and any(a["at"]>=b["at"] for a,b in zip(beats,beats[1:])): raise ValueError("Give beats increasing at times in seconds")
        speed = row.get("speed",1)*settings.get("tempo",1)
        end = row.get("by",start+(approach+row.get("seconds",span))*np.sqrt(size)/speed)
        if end<=start or span<=0: raise ValueError("Give a positive duration or a later by in seconds")
        u = np.clip((t-start)/(end-start),0,1)
        walked = step*u
        support = seat
        if "sitting" in row:
            if approach:
                f = approach/(approach+row.get("seconds",span))
                walked = min(step,walked/f)
                u = max(0,(u-f)/(1-f))
            seat = (P+M@spec["seat"] if name else place+facing@[0,.19*h,.25*h]) if row["sitting"] else None
        if t<=end or i==len(rows)-1: break
        if beats and name:
            tail = beats[-1]
            if "carry" in tail or any("grasp" in beat for beat in beats):
                held = name if tail.get("carry") else None
            if tail.get("swing"):
                pivot = M@spec["hinge"]
                D = rotate(z=tail["swing"])
                obj.position,obj.transform = P+pivot-D@pivot,D@M
        if path:
            path = path.moves[-1]
            place = place+facing@(path.origin*size*.001)
            heading += path.heading
        start = end

    path = (path or plan_route(dict(route=[dict(wait=1)],height=h))).pose(walked,1+.42*np.clip((b.who["bmi"]-22)/18,0,1))
    place = place+facing@(path.origin*size*.001)
    heading += path.heading
    facing = rotate(z=heading)
    if "sitting" in row: beats = [dict(at=0),dict(at=span)]
    if not beats:
        pose = {} if route else row
        beats = [dict(at=0),dict(pose,at=.32*span),dict(pose,at=.76*span),dict(at=span)]
    if held==name and held and not any("touch" in q for q in beats):
        beats = [dict(touch=1,grasp=1,carry=1)|q for q in beats]
    samples = goals(beats,u*span)
    def val(k): return sum(w*q.get(k,0) for w,q in samples)
    def seated(p): return {} if p is None else dict(seat=p,lap=.72,lean=7)
    look = place+facing@[0,-2,.91*h-.41*size*(seat is not None)]
    if "meet" in row: look = np.asarray(row["meet"])+facing@[0,-.35,.29]
    if name and not route and "sitting" not in row and not held:
        attention = ease(u*5)*ease((1-u)*5)*(1-val("sip"))
        look += attention*(P+M@spec["hold"]-look)
    phase = 1.68*t+seed
    look += facing@[.09*np.sin(phase*.64),0,.06*np.cos(phase)]
    if "sitting" in row: look[2] += .41*size*(1-u)*(1 if seat is not None else -1)
    look[2] += val("sip")*.53*size
    base = dict(to=place+[0,0,val("lift")],heading=heading,_path=path,gaze=look,
                breath=np.sin(phase),lean=.8*np.sin(phase)+row.get("lean",0)*np.sin(np.pi*u),
                tired=row.get("tired",0),limp=row.get("limp",0),run=row.get("run",0))
    eyes_at = look.copy()
    if i+1<len(rows) and (target:=rows[i+1].get("thing")) in props:
        aim = props[target].position-look
        eyes_at += ease(1+(t-end)/.35)*aim
        look += .32*ease(1+(t-end)/.20)*aim
    track = []
    for beat in beats:
        one = seated(support if beat["at"]==0 else seat)
        q = base|one|beat
        q.pop("route",None)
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
    if reach or val("swing"):
        if not name: raise ValueError("Give a thing to reach for, as in drink from the cup")
        def bind(eyes,R,chest,active):
            scale = np.linalg.norm(M,axis=0)
            pivot = M@spec["hinge"]
            D = rotate(z=val("swing"))@facing@rotate(val("tilt"))@facing.T
            at = P+pivot-D@pivot if val("swing") else P+M@spec["hold"]-D@M@spec["hold"]
            lip = eyes+R@[0,-.092*size,-.068*size]
            rim = M@spec["opening"]+facing[:,1]*spec["rim"]*scale[1]
            at += val("sip")*(lip-D@rim-at)
            at += val("carry")*(place+facing@[0,-.38*size,.64*h]-D@M@spec["hold"]-at)
            angle = val("turns")*2*np.pi
            at += facing@[.047*np.sin(angle),.047*(1-np.cos(angle)),0]
            obj.position,obj.transform = at,D@M
            handles = [spec["hold"+k] for k,_ in SIDE if "hold"+k in spec] or [spec["hold"]]
            side = row.get("hand","both" if spec.get("kg",0)>2*size or spec["rim"]*scale[1]>.11*size else
                           "left" if facing[:,0]@(P+M@spec.get("hold_l",spec["hold"])-place)>0 else "right")
            for suffix,s in SIDE:
                if side not in ("both","left" if s>0 else "right"): continue
                handle = max(handles,key=lambda v:s*facing[:,0]@M@v)
                center = at+D@M@handle
                radius = spec["radius"]*scale[1]
                orient = D@facing
                # Come round the side of the handle. A straight line from the lap cuts through the cup.
                wrist = center+orient@[s*(radius+(.021+.15*(1-reach))*size),.105*size,.09*size*(1-reach)]
                def surface(points,c=center,r=radius):
                    return np.linalg.norm((points-c)@orient[:,:2],axis=1)-r
                if grasp>.99: grips[suffix] = wrist,surface
                for _,q in active:
                    if q.get("touch"):
                        q["hand"+suffix] = wrist
                        q["fingers"+suffix] = -chest.T@orient[:,1]
                        q["edge"+suffix] = chest.T@orient[:,2]
                        q["hold"+suffix] = surface
                        q["grip"+suffix] = [.12+.88*grasp]*5
        for q in track: q["_bind"] = bind
    # The body reads its own clock for breathing and small gestures.
    for q in track: q["at"] = t+(q["at"]-u*span)
    p = b.pose(t,do=track)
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
        frame = p.frames[list(b.joints).index("foot"+k)]
        foot = b.soles[k]
        for label,point in (("heel",foot[foot[:,1].argmax()]),("toe",foot[foot[:,1].argmin()])):
            mesh.joints[label+k] = p.joints["foot"+k]+frame@(point-b.joints["foot"+k])
    mesh.deed = dict(start=round(start,4),end=round(end,4),planted=[k for k,s in SIDE if path.feet[s][-1] and not val("lift")])
    for k,(wrist,surface) in grips.items():
        pads = [p.points[p.weights[:,list(b.joints).index(f+"_03"+k)]>.5] for f in ("thumb","index","middle","ring","pinky")]
        near = [round(float(surface(v).min()*1000),2) for v in pads if len(v)]
        mesh.deed[k] = dict(prop=name,wrist_mm=round(float(np.linalg.norm(p.joints["hand"+k]-wrist)*1000),2),pads_mm=near)
    return mesh
