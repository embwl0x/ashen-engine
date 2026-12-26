"""Measured people in a continuous underlayer. Rest and posed meshes are in metres, Z up."""
from functools import cache, cached_property, lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .clay import normals, subdivide
from .sculpt import norm, rotate
from .schema import PHYSIQUE, validate
from .steps import WALK, RUN, between, spin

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
    if not z.any(): raise ValueError("Give a nonzero limb direction, for example [0,-1,0]")
    if not np.any(across) or abs(z@norm(np.asarray(across)))>.9999: across = np.eye(3)[np.argmin(abs(z))]
    y = norm(np.cross(z,across))
    return np.stack((np.cross(y,z),y,z),1)


GOALS = dict(
    walk=dict(travel=.72), run=dict(travel=1.1,run=1,lean=9), limp=dict(travel=.49,limp=.7),
    tired=dict(travel=.49,tired=.9), climb=dict(route=[dict(stairs=4)]),
    sit=dict(seat=[0,.36,.44],lean=7,lap=.72), squat=dict(drop=.32,lean=36,reach_l=[.1,-.9,.21],reach_r=[-.1,-.9,.21]),
    raise_arm=dict(reach_l=[.12,-.12,.98],fingers_l=[0,0,1],edge_l=[-1,0,0]),
    wave=dict(reach_l=[.62,-.36,.55],fingers_l=[0,0,1],edge_l=[-1,0,0],wave=1,grip_l="open"),
    hips=dict(reach_l=[.015,-.06,-.66],reach_r=[-.015,-.06,-.66],elbow_l=[1,.35,0],elbow_r=[-1,.35,0],
              fingers_l=[-.45,-.62,-.55],fingers_r=[.45,-.62,-.55]),
    folded=dict(reach_l=[-.55,-.36,-.29],reach_r=[.54,-.36,-.52],elbow_l=[.52,-.34,-1],elbow_r=[-.52,-.34,-1],
                fingers_l=[-1,.3,.32],fingers_r=[1,.3,.12],edge_l=[0,0,1],edge_r=[0,0,1]),
    carry=dict(reach_l=[.02,-.64,-.55],reach_r=[-.02,-.64,-.55],grip_l="handle",grip_r="handle",lean=-4),
    lean=dict(lean=16,reach_l=[.1,-.9,-.2],reach_r=[-.1,-.9,-.2],fingers_l=[0,0,1],fingers_r=[0,0,1]),
    dance=dict(sway=1,reach_l=[.8,-.27,.22],reach_r=[-.48,-.65,-.23]),
    point=dict(reach_l=[.14,-.94,.18],fingers_l=[0,-1,.1],edge_l=[0,0,1],grip_l=[.72,0,.88,.91,.94]),
    drink=dict(reach_l=[-.23,-.48,.13],elbow_l=[.6,-.3,-1],fingers_l=[-.5,-.62,.73],grip_l="cup"),
    pick_up=dict(beats=[dict(at=0),dict(at=.65,hand_l=[.3,-.44,1.1],lean=14,grip_l="open"),
                        dict(at=.87,hand_l=[.3,-.44,1.1],lean=14,grip_l="cup"),
                        dict(at=1.48,hand_l=[.26,-.3,1.32],grip_l="cup")]),
    take=dict(reach_l=[.06,-.89,-.32],fingers_l=[0,-1,0],edge_l=[0,0,1],grip_l="cup"))


def intention(row):
    if not isinstance(row,(str,dict)): raise ValueError("Give a goal name or a row like {lean:12}")
    q = dict(like=row) if isinstance(row,str) else row
    name = q.get("like")
    if name and name not in GOALS: raise ValueError("Try describe goal or write a goal such as {lean:12}")
    return GOALS.get(name,{}) | q


def goals(do,t):
    if not isinstance(do,list): return [(1,do)]
    if not all(isinstance(q,dict) and "at" in q for q in do): raise ValueError("Give each goal an at in seconds")
    keys = [q["at"] for q in do]
    if not keys or any(a>=b for a,b in zip(keys,keys[1:])): raise ValueError("Give increasing seconds in at, starting at 0")
    i = np.searchsorted(keys,t)
    if i==0 or i==len(keys): return [(1,do[-1 if i else 0])]
    f = (t-keys[i-1])/(keys[i]-keys[i-1])
    if f==1: return [(1,do[i])]
    f = f*f*(3-2*f)
    return [(1-f,do[i-1]),(f,do[i])]


def gap(hold,points):
    if callable(hold): return np.asarray(hold(points.reshape(-1,3))).reshape(points.shape[:-1])
    delta = np.abs(points-hold["center"])-hold.get("half",0)
    return np.linalg.norm(np.maximum(delta,0),axis=-1)+np.minimum(delta.max(-1),0)-hold.get("radius",0)


def clear(b,p,rows):
    # The closest surface must belong to another limb. Never push a hand away from its own wrist.
    n = None
    for suffix,s in SIDE:
        arm,fore,hand = b.arms[s]
        if not len(fore): continue
        if any("reach"+suffix in r or "hand"+suffix in r or "lap" in r for _,r in rows):
            if n is None: n = normals(p,b.triangles)
            other = Body(points=p[~arm],normals=n[~arm])
            d,i = other.tree.query(p[fore],distance_upper_bound=.045)
            near = np.isfinite(d)
            a,i = fore[near],i[near]
            push = .001-((p[a]-other.points[i])*other.normals[i]).sum(1)
            p[a] += other.normals[i]*np.clip(push,0,.018)[:,None]
        for w,row in rows:
            if "hold"+suffix not in row: continue
            if "touch" in row:
                # Settle the soft tips on the surface after skinning. Keep the knuckle fixed.
                w = sum(a*q.get("touch",0) for a,q in rows)
                curl = sum(a*q.get("grasp",0) for a,q in rows)
                obj = row["hold"+suffix]
                for f in ("thumb","index","middle","ring","pinky"):
                    weight = b.weights[hand,list(b.joints).index(f+"_03"+suffix)]
                    tip = hand[weight>.5]
                    if not len(tip): continue
                    d = gap(obj,p[tip])
                    x = p[tip[d.argmin()]]
                    grad = norm(gap(obj,x+np.eye(3)*.0001)-gap(obj,x-np.eye(3)*.0001))
                    p[hand] -= np.minimum(1,2*weight[:,None])*grad*curl*np.clip(d.min()-.0003,-.01,.01)
            obj = row["hold"+suffix]
            d = gap(obj,p[hand])-.0007
            inside = hand[d<0]
            if not len(inside):
                if "touch" in row: break
                continue
            v = np.stack([gap(obj,p[inside]+e)-gap(obj,p[inside]-e) for e in np.eye(3)*.0001],1)
            p[inside] -= norm(v)*np.maximum(d[d<0,None],-.012)*w
            if "touch" in row: break


def close(j,suffix,s,H,at,curls,hold,steps_per_curl):
    # Sweep the pads in hand space. Stop each finger at its first contact, even on a thin handle.
    wrist = j["hand"+suffix]
    palm = j["middle_01"+suffix]-wrist
    across = j["index_01"+suffix]-j["pinky_01"+suffix]
    along,side = norm(palm),frame(palm,across)[:,0]
    names = [f+"_0" for f in ("thumb","index","middle","ring","pinky")]
    joints = np.array([[j[f+str(i)+suffix] for i in (1,2,3)] for f in names])
    angles = np.tile([65.,91.,58.],(5,1))
    angles[0] = [72,22,34]
    axis = np.tile(-s*side,(5,1))
    axis[0] = along*s
    segments = np.diff(joints,axis=1)
    segments = np.concatenate((segments,segments[:,1:]*.90),1)
    pad = np.linalg.norm(palm)*np.array([.105,.082,.085,.079,.069])
    point = joints[:,0]-wrist
    parent = np.broadcast_to(np.eye(3),(5,3,3))
    out = {}
    steps = np.linspace(0,1,max(9,int(steps_per_curl))) if hold is not None else np.ones(1)
    for i in range(3):
        v = np.radians(angles[:,i]*curls)[:,None]*axis
        if i==0:
            v[1:] += np.array([.035,-.015,-.045,-.06] if hold else [.09,-.045,-.19,-.25])[:,None]*norm(np.cross(across,palm))
        rot = Rotation.from_rotvec((steps[:,None,None]*v).reshape(-1,3)).as_matrix().reshape(-1,5,3,3)
        if hold is not None:
            d = ((parent@rot)@segments[:,i,:,None])[...,0]
            points = (point[:,None]+d[:,:,None,:]*np.array([.5,1])[None,None,:,None])@H.T+at
            hit = gap(hold,points).min(2)<=pad
            stop = np.where(hit.any(0)&~hit[0],hit.argmax(0),len(steps)-1)
            if i==0: stop[0] = max(stop[0],round(.68*(len(steps)-1)))
            rot = rot[stop,np.arange(5)]
        else: rot = rot[0]
        parent = parent@rot
        point = point+(parent@segments[:,i,:,None])[...,0]
        out.update({f+str(i+1)+suffix:m for f,m in zip(names,rot)})
        axis[0] = norm(np.cross(across,palm))
    return out


def tread(v,scale,old,fast=0):
    mix = lambda a,b: a+(b-a)*fast
    duty = mix(WALK.duty,RUN.duty)
    f = np.maximum(0,(v-duty)/(1-duty))
    pitch = mix(WALK.roll(v),RUN.roll(v)) if np.ndim(v)==0 else np.array([WALK.roll(x) for x in v])
    lift = np.sin(np.pi*f)**2*scale*mix(.024,.116)*(1+.36*np.sin(2*np.pi*f))
    return pitch*(1-.28*old),lift,f**3*(10+f*(-15+6*f)),v-mix(WALK.over,RUN.over)


def skeleton(b,u,walk,turn,grip,aim,rows,ground,track,adjust=None):
    from .person import hinge, soft_min
    from .locomotion import plan_route
    j,q = b.joints,b.who
    def get(k,base=0): return sum(w*np.asarray(r.get(k,base)) for w,r in rows)
    old,child,wide = np.clip([(q["age"]-48)/40,(13-q["age"])/11,(q["bmi"]-22)/18],0,1)
    scale = q["height"]*.01
    tired,fast = get("tired"),get("run")
    stride = scale*get("travel",.72 if walk else 0)*(1-.27*old-.13*child-.12*wide-.19*tired)
    period = get("period",(1.05-.36*fast)*np.sqrt(scale/1.75)*(1+.18*old+.1*wide+.16*tired))
    if period<=0: raise ValueError("Give a positive period in seconds, such as 1.05")
    phase = u if walk else u/period
    step = 2*np.pi*phase
    pace = min(1,abs(stride)/(.5*scale))
    tilt,swing = np.sin(step),np.cos(step-.28)
    origin = get("to",[0.,0.,0.]).astype(float)
    heading = get("heading")
    route = next((r["route"] for _,r in rows if "route" in r),None)
    path = plan_route(dict(route=route,height=scale)).pose(u,1+.42*wide) if route else None
    if path:
        origin += path.origin*scale/1750
        heading += path.heading
        tilt,swing,pace = path.weight,path.swing,path.activity
    direct = rows[0][1].get("_step")
    if direct:
        path = direct
        tilt,swing,pace = path.weight,path.swing,path.activity
    deed = rows[0][1].get("_path")
    if deed:
        path = deed
        tilt,swing,pace = path.weight,path.swing,path.activity
    timed = not deed and isinstance(track,list) and any("to" in r or "heading" in r for r in track)
    rate = get("turn")
    def place(v,start=origin):
        if timed:
            key = goals(track,v*period)
            return sum(w*np.asarray(r.get("to",(0,0,0))) for w,r in key),rotate(z=sum(w*r.get("heading",0) for w,r in key))
        h = v*period*rate
        mid = rotate(z=heading+.5*h)
        return start-mid[:,1]*(stride*v*np.sinc(h/360)),rotate(z=heading+h)
    origin,world = place(phase if not walk else 0)
    if timed:
        before,after = place(phase-.5),place(phase+.5)
        pace = min(1,np.linalg.norm(after[0]-before[0])/(.5*scale)+np.linalg.norm(after[1]-before[1]))
    dance = np.sin(2*np.pi*u*get("beat",1))*get("sway")
    lean = 1+8*old+1.6*child+8*tired+get("lean")+1.6*(q["muscle"]-.55)
    rock = tilt*pace+.36*np.cos(q["seed"]+.25*np.sin(step))*(1-pace)+dance
    shift = np.array([(.024+.015*child)*rock+.035*dance+.023*get("limp"),.43*get("drop"),-get("drop")-.023*dance**2])*scale
    if direct: shift += get("_shift")
    seat = sum(w for w,r in rows if "seat" in r)
    if seat or path and path.seated:
        if seat:
            target = sum(w*np.asarray(r["seat"]) for w,r in rows if "seat" in r)/seat
            seat_at = world.T@(target-origin)
        else:
            seat = path.seated
            seat_at = np.array([0,.2*scale,path.move.seat*scale/1750])
        shift = (1-seat)*shift+seat*(seat_at-j["pelvis"]+[0,0,.041*scale])
        if not deed: lean += 25*4*seat*(1-seat)
    if deed:
        _,dx,dy,roll,pitch,twist,pendulum,follow = rows[0][1]["_motion"]
        shift[:2] += [dx,dy]
        lean -= pitch
    if adjust is not None: shift += world.T@adjust
    # Let an outlying wrist draw the torso forward before the elbow runs out of reach.
    for suffix,_ in SIDE:
        if any("hand"+suffix in r for _,r in rows) and not seat and not rows[0][1].get("_bind"):
            arm,elbow,wrist = (j[a+suffix] for a in ("upperarm","lowerarm","hand"))
            reach = np.linalg.norm(elbow-arm)+np.linalg.norm(wrist-elbow)
            d = world.T@(get("hand"+suffix,origin+world@wrist)-origin)-arm-shift
            strain = max(0,np.linalg.norm(d)-reach)
            lean += min(32.,140*strain/scale)*max(0,-norm(d)[1])
            shift[2] -= min(.18*scale,strain)*max(0,-norm(d)[2])
    yaw = 6*swing*pace+11*dance
    R = dict(pelvis=rotate(y=3*rock,z=-yaw),spine_01=rotate(.38*lean,-2*rock),
             spine_03=rotate(.62*lean,-3*rock,2*yaw),neck_01=rotate(-.84*lean,rock,-.7*yaw))
    if direct:
        twist = get("_twist")
        R["pelvis"] = rotate(y=3*rock,z=.34*twist-yaw)
        R["spine_03"] = rotate(.62*lean,-3*rock,2*yaw+.66*twist)
        R["neck_01"] = rotate(-.93*lean,rock,-yaw)
    if deed:
        breath = get("breath")
        yaw += 6*(twist-swing*pace)
        R["spine_01"] = rotate(.32*lean,-rock+.28*roll,.54*yaw)
        R["spine_02"] = rotate(.38*lean,-2*rock+.4*roll,.78*yaw)
        R["spine_03"] = rotate(.30*lean-breath,-2*rock+.32*roll,.68*yaw)
    if any("gaze" in r for _,r in rows):
        for bone,share,lag in (("neck_01",.74,0),("spine_03",.26,.14)):
            keys = goals(track,u-lag) if isinstance(track,list) else rows
            target = sum(w*np.asarray(r.get("gaze",origin+world@[0,-2,scale*.9])) for w,r in keys)
            d = world.T@(target-origin)-j["head"]-shift
            pitch,yaw = np.clip(np.degrees([np.arctan2(-d[2],np.linalg.norm(d[:2])),np.arctan2(d[0],-d[1])]),[-46,-105],[52,105])
            R[bone] = rotate(share*pitch,0,share*yaw)@R[bone]
    legs = []
    for suffix,(s,lag,home) in b.legs.items():
        hip,knee,heel,ball = (j[a+suffix] for a in ("thigh","calf","foot","ball"))
        v = (phase+lag)%1
        pitch,lift,f,passed = tread(v,scale,old,fast)
        pitch *= pace
        lift *= pace
        width = (.068-.028*pace+.023*wide+.021*child)*scale
        angle = s*(8-4*pace)
        if path:
            at,angle,pitch,_ = path.feet[s or 1]
            spot = origin+world@(home+at*scale/1750)
            lift = 0
        elif rate or timed:
            # Sample the path when the hips pass over each footprint, even mid-turn.
            def anchor(v):
                here,facing = place(v)
                return here+facing@(home+[s*(.04+.023*wide+.021*child)*scale,0,0]),facing[:,0]
            previous,next_ = anchor(phase-passed),anchor(phase-passed+1)
            spot = (1-f)*previous[0]+f*next_[0]
            way = world.T@((1-f)*previous[1]+f*next_[1])
            angle = 4*s+np.degrees(np.arctan2(way[1],way[0]))
        else: spot = origin+world@(home+[s*width,stride*(passed-f),0])
        if any("foot"+suffix in r for _,r in rows): pitch = lift = 0
        spot = get("foot"+suffix,spot)
        at = world.T@(spot-origin)
        yaw = rotate(z=angle)
        if ground:
            x,y = spot[:2]
            r = .035*scale
            if hasattr(ground,"heights"):
                a,c,d,e = ground.heights(spot[:2]+r*np.array([[1,0],[-1,0],[0,1],[0,-1]]))
                grade = [(a-c)/(2*r),(d-e)/(2*r)]
            else: grade = [(ground(x+r,y)-ground(x-r,y))/(2*r),(ground(x,y+r)-ground(x,y-r))/(2*r)]
            yaw = world.T@frame([-grade[0],-grade[1],1],world[:,0])@yaw
        toe = max(0,pitch)+min(0,pitch+34)
        F = yaw@rotate(-pitch)
        sole = b.soles[suffix]
        pivot = np.array([0,.021*scale if pitch>0 else ball[1]-heel[1],-heel[2]])
        tip = np.array([0,sole[:,1].min()-heel[1],-heel[2]])
        target = at+yaw@(tip+rotate(-min(0,toe))@(pivot-tip))-F@pivot
        if ground:
            # Seat the whole sole on the grade. A stair may rise under the toes.
            local = (sole-heel)@F.T
            ahead = sole[:,1]<ball[1]
            local[ahead] = (sole[ahead]-ball)@(yaw@rotate(-toe)).T+F@(ball-heel)
            xy = ((local+target)@world.T+origin)[:,:2]
            target[2] = spot[2]-origin[2]+lift+(np.max(ground.heights(xy)-local[:,2]) if hasattr(ground,"heights") else max(ground(x,y)-z for (x,y),z in zip(xy,local[:,2])))
        else:
            base = (sole-heel)@F[2]
            toes = (sole-ball)@(yaw@rotate(-toe))[2]+F[2]@(ball-heel)
            target[2] = at[2]+lift-np.where(sole[:,1]<ball[1],toes,base).min()
        a,c = np.linalg.norm(knee-hip),np.linalg.norm(heel-knee)
        delta = target-j["pelvis"]-R["pelvis"]@(hip-j["pelvis"])-shift
        room = delta[2]+np.sqrt(max(0,(a+c)**2-delta[:2]@delta[:2]))-.002
        legs.append((suffix,s,hip,knee,heel,F,pitch-toe,delta,a,c,room))
    dz = legs[0][-1]
    for leg in legs[1:]: dz = soft_min(dz,leg[-1],.025)
    if direct and not ground or seat or get("drop") or dance or get("_air") or deed and adjust is not None: dz = min(0,dz)
    shift[2] += dz
    R["Root"] = world
    lap = {}
    for suffix,s,hip,knee,heel,foot,bend,d,a,c,_ in legs:
        d[2] -= dz
        pole = [s*(.13+get("drop")),-1,0]
        if any("knee"+suffix in r for _,r in rows): pole = get("knee"+suffix,pole)
        upper = hinge(np.zeros(3),d,pole,a,c)
        lap[suffix] = j["pelvis"]+shift+R["pelvis"]@(hip-j["pelvis"])+get("lap")*upper+[0,0,.078*scale]
        if deed and seat:
            lap[suffix] += [s*.018*scale,0,.006*scale]
        thigh = frame(upper,[1,0,0])@frame(knee-hip,[1,0,0]).T
        calf = frame(d-upper,[1,0,0])@frame(heel-knee,[1,0,0]).T
        R["thigh"+suffix],R["calf"+suffix],R["foot"+suffix] = R["pelvis"].T@thigh,thigh.T@calf,calf.T@foot
        R["ball"+suffix] = rotate(bend)
    if set(turn)-j.keys(): raise ValueError("Use a bone from describe body such as upperarm_l")
    def local(bone): return rotate(*turn[bone])@R[bone] if bone in turn else R[bone]
    chest,base = local("pelvis"),j["pelvis"]+shift
    last = j["pelvis"]
    for name in ("spine_01","spine_02","spine_03"):
        R.setdefault(name,np.eye(3))
        base += chest@(j[name]-last)
        last,chest = j[name],chest@local(name)
    if bind:=rows[0][1].get("_bind"):
        head = base+chest@(j["neck_01"]-last)
        face = chest@R["neck_01"]
        head += face@(j["head"]-j["neck_01"]+rows[0][1]["_eyes"])
        bind(origin+world@head,world@face,world@chest,rows)
        if adjust is None and not seat:
            # A low grip needs both knees. Allow for the last few cm of shoulder travel.
            lower = 0.
            for suffix,_ in SIDE:
                if not any("hand"+suffix in r for _,r in rows): continue
                arm,elbow,wrist = (j[k+suffix] for k in ("upperarm","lowerarm","hand"))
                d = world.T@(get("hand"+suffix,origin+world@wrist)-origin)-base-chest@(arm-last)
                length = np.linalg.norm(arm-elbow)+np.linalg.norm(elbow-wrist)
                lower = max(lower,-d[2]-np.sqrt(max(0,(length+.004*scale)**2-d[:2]@d[:2])))
            if lower>.001:
                return skeleton(b,u,walk,turn,grip,aim,rows,ground,track,[0,0,-min(.16*scale,lower)*get("touch")])
    for suffix,s in SIDE:
        collar,arm,elbow,wrist = (j[a+suffix] for a in ("clavicle","upperarm","lowerarm","hand"))
        a,c = np.linalg.norm(elbow-arm),np.linalg.norm(wrist-elbow)
        swing_arm = s*pace*(22+19*fast-6*tired-5*old)*swing
        if direct: swing_arm = s*(20+22*fast)*swing+get("_breath")
        if deed: swing_arm = s*(22+19*fast-6*tired-5*old)*pendulum+.46*follow
        flex = 11+pace*(8+55*fast-7*s*np.sin(step)) + 6*child
        upper = rotate(swing_arm-lean+5,s*(-7-7*wide-8*child))@[0,0,-a]
        lower = rotate(swing_arm-lean+5-flex,s*(-4-5*wide))@[0,0,-c]
        palm = j["middle_01"+suffix]-wrist
        across = j["index_01"+suffix]-j["pinky_01"+suffix]
        hand,edge = lower,[0,-1,0]
        high = abs(turn.get("upperarm"+suffix,[0,0,0])[1])
        if suffix[1:] in aim:
            upper,lower,hand,edge = aim[suffix[1:]]
            upper,lower = norm(np.array(upper))*a,norm(np.array(lower))*c
        shoulder = base+chest@(collar-last)
        for _,row in rows:
            if (axes:=row.get("_align"+suffix)) is not None:
                way = chest.T@world.T@axes
                row["fingers"+suffix],row["edge"+suffix] = -way[:,1],way[:,2]
        weight = sum(w for w,r in rows if "hand"+suffix in r or "reach"+suffix in r or "lap" in r)
        C = np.eye(3)
        rest = upper+lower
        for iteration in range(3 if weight else 1):
            if weight:
                root = shoulder+chest@C@(arm-collar)
                goal = sum(w*(lap[suffix]-root if "lap" in r and "hand"+suffix not in r and not (deed and "reach"+suffix in r) else world.T@(np.asarray(r["hand"+suffix])-origin)-root if "hand"+suffix in r else
                              chest@((a+c)*np.asarray(r["reach"+suffix])) if "reach"+suffix in r else chest@rest) for w,r in rows)
                if np.linalg.norm(goal)<1e-6: goal = np.array([0.,0.,-.001])
                goal = norm(goal)*np.clip(np.linalg.norm(goal),max(abs(a-c),(.15 if deed else .25)*(a+c)),.998*(a+c))
                pole = get("elbow"+suffix,[s*.55,.32,-1])
                if deed and seat and not any("hand"+suffix in r for _,r in rows):
                    pole = [s*.88,.43,-.32]
                upper = chest.T@hinge(np.zeros(3),goal,pole,a,c)
                lower = chest.T@goal-upper
                hand = get("fingers"+suffix,norm(lower))
                edge = get("edge"+suffix,[0,0,1])
                if get("lap") and not any("hand"+suffix in r for _,r in rows):
                    hand = (1-seat)*hand+seat*np.array([0,-1,-.07])
                    edge = (1-seat)*np.asarray(edge)+seat*np.array([-s,0,0])
                if s>0: hand = rotate(y=24*np.sin(11*u)*get("wave"))@hand
            if direct:
                if "_palm"+suffix in row:
                    axis = norm(-lower)
                    start = np.array([0,.8,.6])
                    tangent = norm([1,0,0]-(start+axis)*axis[0]/max(.001,1+start@axis))
                    palm_turn = np.column_stack((tangent,np.cross(axis,tangent),axis))@rotate(*row["_palm"+suffix])
                    hand,edge = -palm_turn[:,2],-palm_turn[:,1]
                if (hold:=row.get("_hold"+suffix)) is not None:
                    way = chest.T@world.T@hold.basis
                    hand = (1-hold.reach)*norm(lower)-hold.reach*way[:,1]
                    edge = [0,0,1] if hold.reach<.01 else way[:,2]
            if (direct or deed) and iteration==2: break
            rise = high or np.degrees(np.arccos(np.clip(-upper[2]/a,-1,1)))
            C = rotate(y=-s*max(0,rise-45)*.24,z=-s*max(0,-upper[1]/a)*17)
        R["clavicle"+suffix] = C
        A = spin(between(elbow-arm,upper if high else C.T@upper))
        twist = np.eye(3) if high else C.T
        B = frame(twist@lower,twist@edge)@frame(wrist-elbow,across).T
        R["upperarm"+suffix],R["lowerarm"+suffix] = A,A.T@B
        R["hand"+suffix] = B.T@frame(twist@hand,twist@edge)@frame(palm,across).T
        curl = grip.get(suffix[1:],"relaxed") if isinstance(grip,dict) else grip
        def curls(key):
            if isinstance(key,str) and key in GRIP: return np.array(GRIP[key])
            if isinstance(key,str) or len(key)!=5: raise ValueError("Give five curls from thumb to little finger or try fist")
            return np.asarray(key)
        hold = next((r["hold"+suffix] for _,r in rows if "hold"+suffix in r),None)
        fingers = sum(w*curls(r.get("grip"+suffix,"fist" if "hold"+suffix in r else curl)) for w,r in rows)
        H = world@chest@C@B@R["hand"+suffix]
        at = origin+world@(shoulder+chest@(C@(arm-collar)+upper+lower))
        R.update(close(j,suffix,s,H,at,fingers,hold,b.pixels*.025))
    for bone,r in turn.items(): R[bone] = rotate(*r)@R.get(bone,np.eye(3))
    bones = j.keys()
    M = np.array([R.get(b,np.eye(3)) for b in bones])
    rest = np.array([j[b] for b in bones])
    T = rest-(M@rest[:,:,None])[:,:,0]
    T[0] = origin+world@shift
    for i,h in enumerate(b.parent):
        if h>=0: T[i],M[i] = M[h]@T[i]+T[h],M[h]@M[i]
    # For a held pose, bring the weighted centre back inside the supporting soles.
    if adjust is None and not (pace or seat or path or turn or walk or timed or ground) and any(rows[0][1]):
        at = dict(zip(bones,(M@rest[:,:,None])[:,:,0]+T))
        centre = .204*at["pelvis"]+.33*at["spine_03"]+.08*at["head"]
        for suffix,_ in SIDE:
            centre += sum(w*at[name+suffix] for name,w in (("thigh",.05),("calf",.064),("foot",.033),("lowerarm",.027),("hand",.019)))
        feet = np.array([world.T@at["foot"+suffix] for suffix in b.legs])
        support = feet[feet[:,2]<feet[:,2].min()+.02,:2]
        xy = (world.T@centre)[:2]
        offset = np.clip(xy,support.min(0)-scale*np.array([.016,.067]),support.max(0)+.012*scale)-xy
        if np.linalg.norm(offset)>.001:
            return skeleton(b,u,walk,turn,grip,aim,rows,ground,track,world@np.r_[offset,0.])
    return M,T


def skin(b,M,T):
    # Dual quaternions keep the diameter of a turning wrist.
    r = Rotation.from_matrix(M).as_quat(canonical=True)
    for i,h in enumerate(b.parent):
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

    def pose(self,u=0,*,walk=False,turn=None,grip="relaxed",aim=None,do=None,ground=None):
        """For do give a goal name, a row or rows with at in seconds. Ground takes x,y and returns height in metres.
        Give hold_l or hold_r a signed distance on rows of XYZ points, or a center with half sizes and radius.
        Without do, u is one turn of a walk or a quiet breath. Add local XYZ degrees by bone. Grip takes five curls from thumb to little finger, or l and r rows. For aim give l or r four directions along the upper arm, forearm, fingers and toward the index finger."""
        if isinstance(do,list): do = [intention(r) for r in do]
        elif do is not None:
            do = intention(do)
            if "beats" in do:
                beats = do.pop("beats")
                do.pop("like",None)
                do = [intention(r)|do for r in beats]
        rows = goals(do if do is not None else {},u)
        if len(rows)==2:
            (a,left),(b,right) = rows
            for suffix,_ in SIDE:
                key = "hold"+suffix
                if key in left and key in right and isinstance(left[key],dict) and isinstance(right[key],dict):
                    obj = {k:a*np.asarray(left[key].get(k,0))+b*np.asarray(right[key].get(k,0)) for k in left[key].keys()|right[key].keys()}
                    left[key] = right[key] = obj
        M,T = skeleton(self,u,walk,turn or {},grip,aim or {},rows,ground,do)
        p = skin(self,M,T)
        if do:
            clear(self,p,rows)
            for weight,row in rows:
                if "seat" not in row: continue
                h = row["seat"][2]
                contact = self.sitting
                p[contact,2] += np.maximum(0,h-p[contact,2])*weight
        if walk: p[:,2] += self.soft*np.sin(4*np.pi*u-.9)
        j = dict(zip(self.joints,(M@np.array(list(self.joints.values()))[:,:,None])[:,:,0]+T))
        floor = p[self.feet,2].min() if not do and not ground and self.feet.any() else 0
        p[:,2] -= floor
        for pos in j.values(): pos[2] -= floor
        n = normals(p,self.triangles)
        if self.neighbours is not None:
            # Accentuate the small changes in slope across a nail, knuckle or tendon.
            n = norm(n+self.fine*(n-self.neighbours@n))
        return Body(bands=self.bands,hems=self.hems,points=p,triangles=self.triangles,normals=n,joints=j,uv=self.uv,
                    weights=self.weights,ring=self.ring,cloth=self.cloth,who=self.who,frames=M,pixels=self.pixels)

    def mesh(self,color,skin):
        from .sculpt import Figure, Sculpt
        figure = Sculpt()
        for _,m in self.parts(color,skin): figure.parts.append((m.positions,m.normals,m.surface,m.corners))
        mesh = Figure(*figure.shared())
        mesh.joints = self.joints
        return mesh

    def parts(self,color,skin):
        from .sculpt import Figure, pigment, SKIN, FABRIC
        p,t = self.points,self.triangles
        hems = self.hems.copy()
        for mask,base,end,h,col in self.bands if hasattr(self,"frames") else ():
            a = self.joints[base]
            hems[mask,col] = (p[mask]-a)@norm(self.joints[end]-a)-h
        attr = np.column_stack((self.uv,self.normals,hems))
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
    Add extra legs by their foot offsets in XY metres, as in legs=[[0,.21]].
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
    parent = kit().parent.tolist()
    legs = {suffix:(s,i*.5,np.zeros(3)) for i,(suffix,s) in enumerate(SIDE)}
    soles = {b:p[(k.v[:,2]<-.69)&(k.v[:,0]*s>0)] for b,s in SIDE}
    ring = np.searchsorted(ids,k.ring)
    # An extra hip carries the same measured chain. Bury its top ring inside the pelvis.
    for i,offset in enumerate(q.get("legs",[])):
        suffix = "_"+str(i+2)
        home = np.array([*offset,0.])
        leg = [k.bones.index(a+"_l") for a in ("thigh","calf","foot","ball")]
        take = np.flatnonzero(w[:,leg].sum(1)>.48)
        if not len(take): raise ValueError("Keep thigh_l as the pattern for extra legs")
        use = np.full(len(v),-1)
        use[take] = np.arange(len(take))+len(v)
        faces = use[t]
        t = np.vstack((t,faces[faces.min(1)>=0]))
        move = .38*home-[j["thigh_l"][0],0,0]
        root = np.clip((k.v[ids[take],2]+.11)/.14,0,1)[:,None]
        v = np.vstack((v,v[take]+move-.38*root*home))
        ids = np.r_[ids,ids[take]]
        row = w[take].copy()
        row[:,leg] = 0
        w = np.vstack((np.pad(w,((0,0),(0,4))),np.c_[row,w[take][:,leg]]))
        for h,index in enumerate(leg):
            parent.append(len(parent)-1 if h else 1)
            bone = k.bones[index]
            j[bone[:-2]+suffix] = j[bone]+move
        legs[suffix] = 0,(i+1)/(len(q["legs"])+1)*.5,home
        soles[suffix] = soles["_l"]+move
    soft = np.exp(-((k.v[ids,2]-.09)/.14)**2)*np.clip((q["bmi"]-19)/20,0,1)*.009
    near = (~k.cloth[ids]&~k.head[ids])[:,None]*np.clip((pixels-650)/1800,0,.45)
    edge = t.ravel()
    neighbours = csr_matrix((1/np.bincount(edge)[edge],(edge,np.roll(t,-1,1).ravel()))) if near.any() else None
    x,y,z = k.v[ids].T
    # Only points near the cuts need a signed distance. Keep the plane square to the posed bone.
    hems = np.c_[np.where(k.cloth[ids],.02,-.02),np.where((z<.16)&(abs(x)<.32),.02,-.02)]
    h = q["height"]*.01
    bands = [(np.flatnonzero((z>.54)&(abs(x)<.125)),"neck_01","spine_03",-.018*h,0)]
    if q["age"]<18: bands.append((np.flatnonzero((abs(z-.16)<.1)&(abs(x)<.26)),"spine_02","pelvis",.016*h,1))
    for suffix in legs:
        band = w[:,list(j).index("foot"+suffix)]+w[:,list(j).index("calf"+suffix)]
        bands.append((np.flatnonzero((z<-.57)&(band>.15)),"foot"+suffix,"calf"+suffix,.034*h,0))
    fold = np.flatnonzero((w[:,[3,4,5,6,13,14,17,18,19,20]].sum(1)>.02)&(w.max(1)<.999))
    around = csr_matrix((1/np.bincount(edge)[edge],(edge,np.roll(t,-1,1).ravel())),shape=(len(v),len(v)))[fold]
    relax = np.minimum(.48,2*(1-w[fold].max(1)))[:,None]*min(1,pixels/650)
    arms = {}
    for suffix,s in SIDE:
        arm = w[:,17+(s<0):len(k.bones):2].sum(1)
        fore = arm-w[:,k.bones.index("upperarm"+suffix)]
        hand = fore-w[:,k.bones.index("lowerarm"+suffix)]
        bands.append((np.flatnonzero((abs(x)>.34)&(x*s>0)),"hand"+suffix,"lowerarm"+suffix,.012*h,0))
        arms[s] = arm>.15,np.flatnonzero(fore>.65),np.flatnonzero(hand>.3)
    return Body(bands=bands,parent=parent,legs=legs,arms=arms,sitting=(w[:,1]+w[:,3]+w[:,4]>.65)&(z>-.1),fold=fold,around=around,relax=relax,hems=hems,points=v,pixels=pixels,fine=near,neighbours=neighbours,triangles=t,normals=normals(v,t),joints=j,uv=k.uv[ids],weights=w,ring=ring,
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


def walkers(people):
    """Fresh flat-ground walks at crowd distance. Pass one phase per person. Matching two-legged meshes, in place."""
    from scipy.sparse import block_diag
    count = len(people)
    if len({len(b.points) for b in people})!=1 or any(len(b.legs)!=2 for b in people):
        raise ValueError("Give walkers matching pairs of legs and the same detail, or use pose for each")
    points,normal = (np.stack([getattr(b,k) for b in people]).astype("f4") for k in ("points","normals"))
    # Below a pixel the fingers ride with the hand. Blend transforms once for both points and normals.
    weights = []
    for b in people:
        w = b.weights[:,:23].copy()
        for i in (0,1): w[:,21+i] += b.weights[:,23+i::2].sum(1)
        weights.append(csr_matrix(w))
    bind = block_diag(weights,format="csr")
    j = np.array([list(b.joints.values())[:23] for b in people])
    scale,age,bmi = np.array([[b.who[k] for k in ("height","age","bmi")] for b in people],float).T
    scale *= .01
    old,child,wide = np.clip([(age-48)/40,(13-age)/11,(bmi-22)/18],0,1)
    stride = .72*scale*(1-.27*old-.13*child-.12*wide)
    def rot(x=0,y=0,z=0):
        return Rotation.from_euler("xyz",np.stack(np.broadcast_arrays(x,y,z),-1),degrees=True).as_matrix()
    def apply(M,v): return (M@v[...,None])[...,0]
    def down(d):
        z = norm(d)
        y = norm(np.cross(z,[1,0,0]))
        return np.stack([np.cross(y,z),y,z],-2)
    rest = {a:down(j[:,a+2]-j[:,a]) for a in (3,4,17,18,19,20)}
    for i in (0,1): rest[5+i] = down(j[:,8+i]-j[:,5+i])
    parent = kit().parent[:23]
    def at(phases):
        u = np.asarray(phases)
        if u.shape!=(count,): raise ValueError("Give walkers one phase for each person")
        t = 2*np.pi*u
        sway,swing = np.sin(t),np.cos(t-.28)
        M = np.broadcast_to(np.eye(3),(count,23,3,3)).copy()
        M[:,1] = rot(0,3*sway,-6*swing)
        M[:,2] = rot(1+8*old,-2*sway,12*swing)
        M[:,15] = rot(-7*old,0,-5*swing)
        shift = np.zeros_like(j[:,0])
        shift[:,0] = (.024+.015*child)*scale*sway
        legs = []
        for i,(_,s) in enumerate(SIDE):
            v = (u+.5*i)%1
            pitch,lift,f,passed = tread(v,scale,old)
            foot = rot(-pitch,0,4*s)
            ankle = j[:,8+i]
            pivot = np.stack((np.zeros(count),np.where(pitch>0,.021*scale,-.082*scale),-ankle[:,2]),1)
            goal = pivot-apply(foot,pivot)
            goal[:,0] += s*(.04+.023*wide+.021*child)*scale
            goal[:,1] += stride*(passed-f)
            goal[:,2] += ankle[:,2]+lift
            delta = goal-j[:,1]-shift-apply(M[:,1],j[:,3+i]-j[:,1])
            a,c = (np.linalg.norm(j[:,x+i]-j[:,y+i],axis=1) for x,y in ((3,5),(5,8)))
            room = delta[:,2]+np.sqrt(np.maximum(0,(a+c)**2-(delta[:,:2]**2).sum(1)))-.002
            shift[:,2] += np.minimum(room,0)
            legs.append((a,c,foot,goal))
            move = s*swing*(22-6*old)
            arm = rot(move,-s*(7+7*wide+8*child))@np.diag([1,-1,-1])@rest[17+i]
            fore = rot(move-19+7*s*sway,-s*(4+5*wide))@np.diag([1,-1,-1])@rest[19+i]
            M[:,17+i],M[:,19+i] = arm,arm.swapaxes(1,2)@fore
        for i,(a,c,foot,goal) in enumerate(legs):
            d = goal-j[:,1]-shift-apply(M[:,1],j[:,3+i]-j[:,1])
            m = (1+(a*a-c*c)/(d*d).sum(1))*.5
            front = norm(np.cross(d,np.cross([0,-1,0],d)))
            upper = d*m[:,None]+front*np.sqrt(np.maximum(0,a*a-m*m*(d*d).sum(1)))[:,None]
            thigh,calf = down(upper).swapaxes(1,2)@rest[3+i],down(d-upper).swapaxes(1,2)@rest[5+i]
            M[:,3+i],M[:,5+i],M[:,8+i] = M[:,1].swapaxes(1,2)@thigh,thigh.swapaxes(1,2)@calf,calf.swapaxes(1,2)@foot
        T = j-apply(M,j)
        T[:,0] = shift
        for i,h in enumerate(parent[1:],1): T[:,i],M[:,i] = apply(M[:,h],T[:,i])+T[:,h],M[:,h]@M[:,i]
        mat = (bind@np.concatenate((M,T[...,None]),3).reshape(-1,12).astype("f4")).reshape(count,-1,3,4)
        return apply(mat[...,:3],points)+mat[...,3],norm(apply(mat[...,:3],normal))
    return at


# A stroke is a chain of joint centres and radii. A foot ends in a planted pad.
RIGS = {"dog":dict(color="#9b4920",segments=dict(
    trunk=[[0,.3,.44,.01],[0,.2,.43,.128],[0,0,.45,.115],[0,-.18,.43,.152],[0,-.29,.45,.02]],
    neck=[[0,-.15,.42,.132],[0,-.255,.53,.104],[0,-.36,.6,.091]],
    head=[[0,-.265,.6,.015],[0,-.37,.624,.107],[0,-.46,.59,.072],[0,-.55,.57,.039]],
    bib=dict(color="#eac79d",path=[[0,-.278,.34,.023],[0,-.276,.424,.062],[0,-.322,.515,.042]]),
    blaze=dict(color="#efc790",path=[[0,-.439,.687,.018],[0,-.466,.646,.016],[0,-.51,.592,.043]]),
    muzzle=dict(color="#efc790",path=[[0,-.412,.55,.056],[0,-.51,.55,.049],[0,-.556,.555,.027]]),
    nose=dict(color="#211b19",path=[[0,-.53,.58,.031],[0,-.56,.58,.03]]),
    tail=dict(swing=[13,0,27],path=[[0,.21,.46,.04],[0,.38,.54,.037],[0,.45,.65,.026],[0,.43,.72,.004]])))}
for suffix,d in SIDE:
    RIGS["dog"]["segments"].update({
        "eye"+suffix:dict(color="#1a1511",path=[[d*.065,-.447,.636,.017],[d*.065,-.459,.638,.014]]),
        "brow"+suffix:dict(color="#e6a36c",path=[[d*.051,-.449,.662,.009],[d*.076,-.431,.656,.009]]),
        "ear"+suffix:dict(swing=[8,5,2],color="#4a261c",path=[[d*.057,-.335,.679,.038],[d*.094,-.32,.632,.06],[d*.114,-.293,.515,.014]]),
        "fore"+suffix:dict(foot=True,path=[[d*.082,-.175,.431,.071],[d*.09,-.094,.249,.039],[d*.09,-.218,.032,.032]]),
        "hind"+suffix:dict(foot=True,path=[[d*.078,.19,.435,.079],[d*.09,.063,.25,.055],[d*.09,.214,.033,.033]])})


@lru_cache(maxsize=32)
def jointed(text):
    """Give segments by name as [x,y,z,radius] rows in metres or a path with kg, color, swing or foot.
    A foot has a root, a knee and a pad. Phase is a share of one stride. See describe rig dog."""
    spec = json.loads(text)
    name = spec.get("like")
    if name and name not in RIGS: raise ValueError("Try describe rig dog or write segments")
    base = RIGS.get(name,{})
    parts = {}
    for key,value in (base.get("segments",{})|spec.get("segments",{})).items():
        row = dict(path=value) if isinstance(value,list) else value
        p = np.array(row["path"],float)
        if np.any(p[:,3]<=0): raise ValueError(f"Give {key} positive radii in metres, such as .03")
        if row.get("foot") and len(p)!=3: raise ValueError(f"Give {key} a hip, knee and foot for a hinged leg")
        length = np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1)
        if length.min()<=0: raise ValueError(f"Separate the joints of {key} along its path")
        mass = row.get("kg",np.pi*1000*(length*((p[1:,3]+p[:-1,3])*.5)**2).sum())
        parts[key] = dict(row,p=p[:,:3],r=p[:,3],kg=mass,length=length)
    if not parts: raise ValueError("Give segments with paths, as in describe rig dog")
    centre = np.average([r["p"].mean(0) for r in parts.values()],axis=0,weights=[r["kg"] for r in parts.values()])
    feet = {k:r for k,r in parts.items() if r.get("foot")}
    for i,r in enumerate(sorted(feet.values(),key=lambda r:r["p"][0,1])):
        r.setdefault("phase",(.5*((i+i//2)%2)+.08*(i//2))%1)
    height = max((r["length"].sum() for r in feet.values()),default=np.ptp(np.vstack([r["p"] for r in parts.values()])[:,2]))
    return parts,feet,centre,max(.001,height),spec.get("color",base.get("color"))


@lru_cache(maxsize=64)
def gait(text,travel,seconds,g):
    from .locomotion import balance
    from scipy.interpolate import CubicSpline
    parts,feet,centre,h,_ = jointed(text)
    cycles = max(1,round(1.3*abs(travel)/h)) if feet else 1
    n = 16*cycles+1
    t = np.linspace(0,1,n)
    stride = travel/(cycles+1)
    duty = np.clip(.8-.19*abs(travel)/seconds/np.sqrt(g*h),.44,.73)
    def steps(u):
        # Between swings the pad is stationary in world space, including the first and last half strides.
        for k,r in feet.items():
            a,v = np.divmod(u*(cycles+1)-duty*r["phase"],1)
            x = np.clip(v/(1-duty),0,1)
            lift = np.sin(np.pi*x)**2 if 0<=a<=cycles and travel else 0
            left = max(0,a+duty*r["phase"]-.5*duty) if a>0 else 0
            right = (a+1+duty*r["phase"]-.5*duty if a>=0 else 0) if a<cycles else cycles+1
            y = (left+x*x*(3-2*x)*(right-left))*stride
            yield k,r["p"][-1]+[0,u*travel-y,.18*abs(stride)*lift],lift
    support = np.zeros((n,2))
    for i,u in enumerate(t):
        soles = [p[:2] for _,p,lift in steps(u) if lift<.001]
        if soles:
            support[i] = np.clip(centre[:2],np.min(soles,0),np.max(soles,0))-centre[:2]
    xy,bend = balance(seconds/(n-1),g,[centre[2]],.32,0*support,support,0*support,1,np.ones(n))
    return steps,CubicSpline(t,np.column_stack((xy,bend))*np.sin(np.pi*np.clip(t*cycles,0,.5))[:,None]*
                             np.sin(np.pi*np.clip((1-t)*cycles,0,.5))[:,None]),cycles


def creature(text,rows,t,origin,heading,color,gravity):
    from .person import hinge
    from .sculpt import Sculpt, Figure, FABRIC, profile, pigment
    parts,feet,centre,h,dye = jointed(text)
    start = 0
    world = rotate(z=heading)
    for row in rows:
        g = row.get("gravity",gravity)
        if g<=0: raise ValueError("Give positive gravity in metres per second squared, as in 1.62")
        travel = row.get("travel",2*h if "approach" in row else 0)
        if row.get("speed",1)<=0: raise ValueError("Give a positive speed, for example 1.2")
        duration = row.get("seconds",row["beats"][-1]["at"] if row.get("beats") else max(1,abs(travel)/np.sqrt(g*h)*2.6))/row.get("speed",1)
        end = row.get("by",start+duration)
        if end<=start: raise ValueError("End each deed after the previous one")
        if t<=end or row is rows[-1]: break
        origin = origin-world[:,1]*travel
        start = end
    u = np.clip((t-start)/(end-start),0,1)
    steps,curve,count = gait(text,travel,end-start,g)
    x,y,a,b = curve(u)
    phase = 2*np.pi*u*count
    offset = np.array([x,y,.008*h*np.sin(2*t)+.035*abs(travel)/count*np.sin(2*phase)])
    A = rotate(*np.degrees(np.arctan(np.array([-b,a])/(2.7*h))))
    samples = goals(row.get("beats",row),u*row.get("beats",[dict(at=1)])[-1]["at"])
    pads = {k:p for k,p,_ in steps(u)}
    for k,pad in pads.items():
        leg = feet[k]
        d = A@(leg["p"][0]-centre)+centre+offset-pad
        offset[2] -= max(0,d[2]-np.sqrt(max(0,(.995*leg["length"].sum())**2-d[:2]@d[:2])))
    f,joints = Sculpt(),{}
    origin = np.asarray(origin)-world[:,1]*travel*u
    for k,r in parts.items():
        ink = pigment(r.get("color",dye or color))
        rest,radius = r["p"],r["r"]
        R = rotate(*(np.asarray(r.get("swing",[0,0,0]))*np.sin(phase+2*t)))
        p = (rest-rest[0])@R.T+rest[0]
        p = (p-centre)@A.T+centre+offset
        if k in feet or any(k in beat.get("contacts",{}) for _,beat in samples):
            target = pads.get(k,p[-1])
            p[-1] = sum(w*(world.T@(beat["contacts"][k]-origin) if k in beat.get("contacts",{}) else target) for w,beat in samples)
            if len(p)==3: p[1] = hinge(p[0],p[2],rest[1]-.5*(rest[0]+rest[2]),*r["length"])
        joints[k] = origin+world@p[-1]
        line = profile(np.column_stack((p,radius))).T
        f.tube(line[:,:3],line[:,3],ink,FABRIC,16,guide=(1,.14,.08))
        f.oval(p[0],radius[0],ink,FABRIC)
        toe = radius[-1]
        f.oval(p[-1]-[0,.62*toe if k in feet else 0,0],toe*np.array([1.13,1.72 if k in feet else 1,1]),ink,FABRIC)
    p,n,s,c = f.shared()
    mesh = Figure(origin+p@world.T,n@world.T,s,c)
    mesh.joints,mesh.grasps = joints,{}
    mesh.deed = dict(start=start,end=end,planted=[k for k,_,v in steps(u) if v<.001])
    return mesh
