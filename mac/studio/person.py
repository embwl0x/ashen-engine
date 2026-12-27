"""Put the shot's steps and targets on the same skeleton as the cast."""
from functools import partial
import json
from math import sin,cos,pi,sqrt

import numpy as np

from . import movement
from .act import ALONE, Shown, casting, costume, player
from .later import Later
from .once import once
from .body import SIDE, sample
from .locomotion import Pose, cycle_seconds, plan_route, travelled
from .portrait import mouth_at
from .sculpt import norm,rotate


def hinge(a, b, pole, upper, lower):
    """Analytic two-bone IK. A pole vector determines the bend plane."""
    d = b-a
    r = max(np.linalg.norm(d), .01)
    axis = d/r
    bend = norm(pole-axis*np.dot(pole, axis))
    if np.linalg.norm(bend) < .5:                # the pole lies along the limb
        bend = norm(np.cross(axis, [0,0,1] if abs(axis[0])>.9 else [1,0,0]))
    along = (upper**2-lower**2+r*r)/(2*r)
    return a + axis*along + bend*sqrt(max(0, upper**2-along**2))


def step(phase, motion, side, hips, stride):
    """Roll over the rendered sole with a fixed ground reference in stance."""
    idle = motion == "idle"
    running = motion == "run"
    stance = .365 if running else .6
    t = 0 if idle else max(0, (phase-stance)/(1-stance))
    # A quintic transition between fixed footprints with zero ground speed
    # at both contact boundaries, plus a toe roll and a heel-first landing.
    ease = t**3*(10+t*(-15+6*t))
    # At a run the foot lands closer to the centre of mass, leaving more
    # travel for push-off. Heel recovery keeps the toes clear in flight.
    forward = side*39 if idle else stride*(phase-stance*.5-ease+(.046 if running else 0))
    lift = (238 if running else 58)*sin(t*pi)**2*(1+.5*sin(2*pi*t))
    heel, toe = (5,38) if running else (12,28)
    def ramp(x):
        u = min(1., max(0., x))
        return u*u*(3-2*u)
    if idle:
        pitch = 0
    elif phase <= stance:
        pitch = heel*(1-ramp(phase/.1))-toe*ramp((phase-stance+.16)/.16)
    else:
        pitch = -toe + (toe+heel)*ramp((t-.18)/.75)
        pitch -= (23 if running else 9)*sin(pi*min(1,t/.59))**2
    foot = np.array([side*(121 if idle else 76)*hips,forward,lift])
    return foot,side*(10 if idle else 4),pitch,idle or phase<=stance


def soft_min(a, b, width):
    """Smoothly approach a reach limit without crossing it."""
    return min(a,b)-max(0.,width-abs(a-b))**2/(4*width)


def rides(joint):
    """The part of the body a joint turns with."""
    if joint in ("head","eyes"):
        return "head"
    if joint == "chest" or joint.endswith("_shoulder"):
        return "chest"
    if joint == "pelvis" or joint.endswith("_hip"):
        return "pelvis"
    side,_,part = joint.partition("_")
    if side in ("left","right") and (part in ("wrist","palm","grip_center") or part.endswith("_tip")):
        return side+"_hand"


def attach(instance, joint, offset=(0,0,0), rot=(0,0,0)):
    """Where to add a prop so that it moves and turns with a joint: `s.add(shape, color, **hero.at("head", (0,0,.15)))`.
    The offset is in metres and both follow the body part. +X is the character's left, -Y is ahead, +Z is up."""
    part = rides(joint) if joint in instance.joints else None
    if part is None:
        raise ValueError(f"Attach to one of {', '.join(sorted(k for k in instance.joints if rides(k)))}")
    frame = instance.frames[part]
    m = frame @ rotate(*rot)
    angles = np.degrees([np.arctan2(m[2,1],m[2,2]),-np.arcsin(np.clip(m[2,0],-1,1)),np.arctan2(m[1,0],m[0,0])])
    return dict(pos=instance.joints[joint]+frame@np.asarray(offset,float),rot=tuple(float(a) for a in angles))


def rig(instance):
    """Expose the posed world-space joints to Python shots and data inspection."""
    instance.joints = {key: instance.transform @ point + instance.position
                       for key, point in instance.mesh.joints.items()}
    turned = {key: instance.transform @ frame for key, frame in instance.mesh.frames.items()}
    instance.frames = {key: frame/np.linalg.norm(frame,axis=0) for key, frame in turned.items()}
    instance.at = partial(attach,instance)
    instance.contacts = instance.mesh.contacts
    instance.gait = instance.mesh.gait
    instance.balance = dict(instance.mesh.balance)
    if instance.balance:
        instance.balance["center_m"] = instance.joints["center_of_mass"].round(6).tolist()
    instance.grasps = {}
    for label,hold in instance.mesh.holds.items():
        anchor = instance.joints[label+"_grip_center"]
        error = float(np.linalg.norm(anchor-hold.world))
        instance.grasps[label] = dict(prop=hold.prop,phase=hold.phase,target_m=hold.world.round(6).tolist(),
                                      error_m=round(error,6),curl=round(hold.curl,4),
                                      held=bool(hold.phase=="hold" and error<.001))
    return instance


def acting(instance):
    """The joints of somebody who does something, in the world."""
    instance.joints,instance.grasps = instance.mesh.joints,instance.mesh.grasps


def later(past,call):
    """Write somebody down. call is a function, None for his past, the time and what else it takes."""
    if past is ALONE: past = Shown(call=call,duration=call[2]),None
    return Later((call[0],past,*call[2:]),person=True)


def tall(opts,seed):
    """The settings of a person with the height of the body that is walking, for whoever counts the steps without it."""
    if not opts.keys()&{"who","physique"}: return opts
    return dict(opts,height=sample(json.loads(casting(opts,seed)[0]))[0]["height"]*.01)


def built(past,t,*args,still=False,**fields):
    seed,color,opts,holds,*_ = args
    return Person(dict(seed=seed),color).build(past,t,opts,holds,still=still,**fields)


def measured(past,t,physique,goal,color,skin="#b67953",ground=None,*_,still=False):
    key,style = casting(dict(physique=physique,skin=skin),0)
    b,(dress,*_) = once(player,key),once(costume,key,style,color)
    bones = b.stand(t,do=goal,ground=ground)
    if still: return bones
    p = b.flesh(*bones)
    mesh,eyes = dress(p,t,dict(seed=b.who["seed"],feel={}),past)
    mesh.joints = p.joints|dict(eyes=eyes)
    return mesh


class Person:
    def __init__(self,item,color):
        self.seed,self.color = item.get("seed",0),color

    def build(self,past,time,opts,holds,*,still=False,wind,ground,position,rotation,scale=1):
        get = opts.get
        hips = get("hips",1)
        load,coat,locks = get("load_kg",0),get("coat",0),get("locks",0)
        key,style = casting(opts,self.seed)
        b,(dress,*_) = once(player,key),once(costume,key,style,self.color)
        h = b.who["height"]*.01
        opts = dict(opts,height=h)
        route = plan_route(opts)
        origin,facing,unit = travelled(opts,time)
        motion = get("motion","idle")
        run = motion=="run"
        period = cycle_seconds(motion,get("tempo",1))
        phase = time/period+get("phase",0)
        stride = (1820 if run else 1160)*get("stride",1)*get("leg_length",1)
        breath = sin(2.4*time+.71*self.seed)
        if route:
            path = route.pose(time,hips)
            gait = dict(route.summary,motion=path.move.kind,segment=path.index,heading_now=round(path.heading,4),seated=round(path.seated,4))
        else:
            moving = motion!="idle"
            feet = {s:step((phase+.5*(s<0))%1,motion,s,hips,stride) for k,s in SIDE}
            path = Pose(None,0,origin,0,feet,sin(2*pi*phase),cos(2*pi*phase-.45)*moving*get("stride",1),float(moving))
            gait = dict(motion=motion)
            if moving:
                first = get("phase",0)
                gait.update(cycle_seconds=period,travel_m=0 if get("in_place") else stride*unit,
                            first_left_s=(-first%1)*period,first_right_s=((.5-first)%1)*period)
        mass = b.who["weight"]
        push = movement.response(get("pushes",()),time,mass+load,rotation@facing)
        lean = (14 if run else 4)*path.activity+23*load/(mass+load)+.36*get("incline",0)
        if ground is not None:
            ground = movement.Footing(ground,position,rotation,scale,np.eye(3),np.zeros(3),1.)
        elif get("incline"):
            ground = lambda x,y:-y*np.tan(np.radians(get("incline")))
            origin[2] = 0
        row = dict(_step=path,to=origin*unit,heading=path.heading,run=int(run),lean=lean-.1*push[1]+.5*breath,
                   _twist=get("twist",0),_breath=1.5*breath,_shift=np.r_[.5*push,-load*.73]*unit)
        if path.seated: row["lap"] = .61*path.seated
        turn = dict(head=[-get("nod",0)-.85*breath+10*sin(pi*path.seated),.1*push[0],get("look",0)+path.lead+.9*sin(time*1.72)])
        for k,s in SIDE:
            label = "left" if s>0 else "right"
            row["grip"+k] = get(label+"_fingers",[get(label+"_grip",.64 if run else .21)]*5)
            if (target:=get(label+"_wrist")) is not None:
                row["reach"+k] = np.asarray(target)/.571
            if target is not None or label+"_palm" in opts: row["_palm"+k] = get(label+"_palm",[0,0,0])
            if hold:=holds.get(label):
                axes = hold.basis
                wrist = hold.center+axes@[s*(.028+.13*(1-hold.reach))*h/1.75,.087*h/1.75,.012*h/1.75+.07*(1-hold.reach)]
                rest = origin*unit+facing@[s*.15*h,0,.49*h]
                row["hand"+k] = rest+hold.reach*(wrist-rest)
                row["_hold"+k] = hold
                row["grip"+k] = [.12+hold.curl*.54]+[.12+.88*hold.curl]*4
                row["hold"+k] = lambda pts,c=hold.center,A=axes:np.linalg.norm((pts-c)@A[:,:2],axis=1)-.009
                row.update(touch=hold.reach,grasp=hold.curl)
        bones = b.stand(time,do=row,turn=turn|get("pose",{}),ground=ground)
        if still: return bones
        p = b.flesh(*bones)
        feel = dict(smile=get("smile",.16),brows=get("brow",0))
        dt = (time+.45*self.seed+.9)%3.67-1.64
        u = min(1.,max(0.,1+dt/.065),max(0.,1-(dt-.022)/.119))
        feel["eyeBlink"] = get("blink",u*u*(3-2*u))
        for suffix,label,s in (("L","left",1),("R","right",-1)):
            if "smirk" in opts: feel["mouthSmile_"+suffix] = max(0,.49*s*opts["smirk"])
            if "brow_"+label in opts: feel["browOuterUp_"+suffix] = get("brow",0)+opts["brow_"+label]
        gaze = get("gaze",(.045*sin(time*2+self.seed),.018*cos(time*3)))
        feel.update(right=24*gaze[0],up=24*gaze[1])
        speech = {k:opts[k] for k in ("speech","mouth") if k in opts}
        air,lag = movement.flow(time,wind,rotation@facing,route,path if route else None,stride*unit/period*path.activity,hips)
        mesh,eyes = dress(p,time,dict(seed=self.seed,feel=feel,**speech),past,air=facing[:2,:2]@(air+[lag*6,0]))
        def basis(bone): return p.frames[list(p.joints).index(bone)]
        frames = dict(head=basis("head"),chest=basis("spine_03"),pelvis=basis("pelvis"))
        j = p.joints|mesh.marks|dict(eyes=eyes,chest=p.joints["spine_03"])
        if load: j["pack"] = j["chest"]+frames["chest"]@[0,.17,-.05]
        mesh.contacts = {}
        for k,s in SIDE:
            side = "left" if s>0 else "right"
            name = side+"_"
            mesh.contacts[side] = path.feet[s][-1]
            for a,c in zip("hip knee ankle shoulder elbow wrist palm".split(),"thigh calf foot upperarm lowerarm hand middle_01".split()):
                j[name+a] = j[c+k]
            for f in ("thumb","index","middle","ring","pinky"):
                j[name+("little" if f=="pinky" else f)+"_tip"] = 1.9*j[f+"_03"+k]-.9*j[f+"_02"+k]
            ids = np.flatnonzero(b.feet&(s*b.points[:,0]>0))
            if len(ids):
                y = b.points[ids,1]
                for mark,edge in (("heel",y>y.max()-.04),("toe",y<y.min()+.04),("sole",y==y)):
                    v = p.points[ids[edge]]
                    j[name+mark] = v[v[:,2].argmin()]
            z = norm(j[name+"wrist"]-j[name+"palm"])
            x = norm(np.cross(z,j["index_01"+k]-j["pinky_01"+k]))
            frames[name+"hand"] = np.column_stack((x,np.cross(z,x),z))
            if hold:=holds.get(side):
                j[name+"grip_center"] = j[name+"wrist"]+hold.basis@[-s*.028,-.087,-.012]*(h/1.75)
        mesh.balance = {}
        if load or coat or locks or ground or get("pushes"):
            mm = {k:v/unit for k,v in j.items()}
            mesh.balance = movement.balance(mm,mass,load,push,mesh.contacts,scale,unit)
            mesh.balance.update(lag_degrees=round(float(np.degrees(lag)),3))
            j["center_of_mass"] = mm["center_of_mass"]*unit
        mesh.joints,mesh.frames,mesh.gait,mesh.holds = j,frames,gait,holds
        mesh.mouth = list(get("mouth") or mouth_at(get("speech"),time))
        return mesh
