"""Plan finite actions in rig space. Any shutter sample can seek directly to a pose."""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, pi, sin

import numpy as np

from .schema import Problem
from .sculpt import rotate


PLANT = .09  # Fraction of a transfer spent resting on both feet at each end.


def cycle_seconds(motion, tempo):
    return (.72 if motion=="run" else 1.04)/tempo


def travelled(opts, time):
    """How far a character has gone in rig millimetres, the way it faces and the size of a millimetre."""
    unit, route = opts.get("height",1.75)/1750, plan_route(opts)
    if route:
        pose = route.pose(time,opts.get("hips",1))
        return pose.origin,rotate(z=pose.heading),unit
    motion, incline = opts.get("motion","idle"), opts.get("incline",0)
    stride = 0 if motion=="idle" or opts.get("in_place") else (1820 if motion=="run" else 1160)*opts.get("stride",1)*opts.get("leg_length",1)
    origin = np.array([0.,-stride*time/cycle_seconds(motion,opts.get("tempo",1)),0.])
    return rotate(x=-incline)@origin if incline else origin,np.eye(3),unit


def footstep_cues(shot, seconds):
    """Pack repeated contacts by side so a long walk only needs two cues."""
    cues = []
    def add(at, period, side, gain, limit=None):
        count = ceil((seconds-at)/period-1e-9)
        if limit is not None:
            count = min(count,limit)
        while count>0:
            n = min(128,count)
            cues.append(dict(kind="footstep",at=at,count=n,every=period,
                             pitch=.55*side,pan=.08*side,gain=gain))
            count -= n
            at += n*period

    for name,item in shot.data["objects"].items():
        if item["shape"]!="person":
            continue
        opts = item.get("person",{})
        if name in shot.routes:
            for m in shot.routes[name].moves:
                if m.kind not in ("walk","stairs","turn"):
                    continue
                dt = m.seconds/m.count
                side = -1 if m.angle<0 else 1
                for offset in (0,1):
                    add(m.start+(offset+1-PLANT)*dt,2*dt,side*(-1)**offset,
                        .48 if m.angle else .82,(m.count+1-offset)//2)
        elif opts.get("motion") in ("walk","run"):
            period = cycle_seconds(opts["motion"],opts.get("tempo",1))
            for side,phase in ((1,0),(-1,.5)):
                add((phase-opts.get("phase",0))%1*period,period,side,
                    1 if opts["motion"]=="run" else .8)
    if not cues:
        raise Problem("footsteps","Include a walk, run, turn or stairs with a landing before the cut")
    return cues


def ease(t):
    u = min(1.,max(0.,t))
    return u*u*(3-2*u)


@dataclass(frozen=True)
class Move:
    kind: str
    start: float
    seconds: float
    origin: np.ndarray
    heading: float
    # One move consists of 'count' transfers, including a closing step.
    count: int = 1
    tread: float = 0.
    rise: float = 0.
    angle: float = 0.
    seat: float = 0.


def plan_route(settings, path="person"):
    moves = settings.get("route")
    if not moves:
        return None
    if (settings.get("motion")=="run" or settings.get("in_place") or
            settings.get("phase",0) or settings.get("incline",0)):
        raise Problem(path+".route","Use a route without run, phase, incline or in_place")
    commands = tuple(tuple(sorted(move.items())) for move in moves)
    return _plan(commands, settings.get("height",1.75), settings.get("tempo",1),
                 settings.get("leg_length",1), settings.get("stride",1), path)


@lru_cache(maxsize=64)
def _plan(commands, height, tempo, leg_length, stride, path):
    unit = height/1750
    step_length = 580*leg_length*stride
    moves = []
    origin = np.zeros(3)
    heading = start = seat = 0.
    for index, pairs in enumerate(commands):
        spec = dict(pairs)
        key = f"{path}.route[{index}]"
        if seat and not ("stand" in spec or "wait" in spec):
            raise Problem(key,"Stand before another move")
        if "wait" in spec:
            move = Move("wait",start,spec["wait"],origin,heading,seat=seat)
        elif "sit" in spec or "stand" in spec:
            if "sit" in spec:
                seat = spec["sit"]/unit
                if not 330 <= seat <= 600:
                    raise Problem(key,f"Choose a seat between {330*unit:.4g} and {600*unit:.4g} metres for this height")
                kind = "sit"
            else:
                if not seat or not spec["stand"]:
                    raise Problem(key,"Use stand=true after a sit")
                kind = "stand"
            move = Move(kind,start,1.14/tempo,origin,heading,seat=seat)
            if kind=="stand":
                seat = 0.
        elif "turn" in spec:
            angle = spec["turn"]
            if not angle:
                raise Problem(key,"Give a nonzero angle in degrees")
            count = 2*ceil(abs(angle)/60)
            move = Move("turn",start,count*.335/tempo,origin,heading,count,angle=angle)
            heading += angle
        else:
            if "walk" in spec:
                distance = spec["walk"]/unit
                n = max(1,ceil(distance/step_length-1e-9))
                kind,tread,rise = "walk",distance/n,0.
                seconds = .52/tempo
            else:
                n = abs(spec["stairs"])
                if not n:
                    raise Problem(key,"Use a positive stair count to climb or a negative one to descend")
                tread = spec.get("tread",.32)/unit
                rise = spec.get("rise",.16)/unit*(1 if spec["stairs"]>0 else -1)
                if not 280<=tread<=510*leg_length or abs(rise)>215*leg_length:
                    low = max(.22,280*unit)
                    high = min(.55,510*leg_length*unit)
                    limit = min(.23,215*leg_length*unit)
                    raise Problem(key,f"For this figure use tread {low:.5g} to {high:.5g} m and rise up to {limit:.5g} m")
                kind,seconds = "stairs",.62/tempo
            move = Move(kind,start,(n+1)*seconds,origin,heading,n+1,tread,rise)
            origin = origin + rotate(z=heading) @ [0,-n*tread,n*rise]
        moves.append(move)
        start += move.seconds
    return Route(moves,origin,heading,seat,start,unit)


class Route:
    def __init__(self,moves,origin,heading,seat,duration,unit):
        self.moves = moves + [Move("hold",duration,1.,origin,heading,seat=seat)]
        self.starts = tuple(m.start for m in self.moves)
        self.summary = dict(duration_s=round(duration,6),end_m=(origin*unit).round(6).tolist(),
                            heading=heading, ends_seated=bool(seat),
                            steps=sum(m.count for m in moves if m.kind in ("walk","turn","stairs")))

    def pose(self,time,hips):
        index = max(0,bisect_right(self.starts,time)-1)
        m = self.moves[index]
        t = min(1.,max(0.,(time-m.start)/m.seconds))
        width = 91*hips
        if m.kind in ("wait","hold","sit","stand"):
            seated = float(bool(m.seat))
            if m.kind in ("sit","stand"):
                seated = ease(t if m.kind=="sit" else 1-t)
            feet = {s:(np.array([s*width,0.,0.]),s*6,0.,True) for s in (-1,1)}
            return Pose(m,index,m.origin,m.heading,feet,seated=seated)

        # The first and last transfers cover half a step each. Position
        # and velocity match the constant-speed middle and both rest poses.
        k = min(m.count-1,int(t*m.count))
        u = t*m.count-k
        side = (-1 if m.angle<0 else 1)*(-1)**k
        progress = k-.5+u
        if k==0:
            progress = .5*u*u
        elif k==m.count-1:
            progress = m.count-1-.5*(1-u)**2
        step = np.array([0.,-m.tread,m.rise])
        origin = m.origin+rotate(z=m.heading) @ (step*progress)
        angle = m.angle*ease(t)
        heading = m.heading+angle
        up = min(1.,max(0.,(u-PLANT)/(1-2*PLANT)))
        loft = sin(pi*up)**2
        feet = {}
        for s in (-1,1):
            swinging = s==side
            phase = up if swinging else 0.
            pitch = 0.
            if m.kind=="turn":
                # The inside foot opens the turn, then the other closes.
                before = (k+int(not swinging))//2
                yaw = m.angle*2*(before+ease(phase))/m.count-angle
                point = rotate(z=yaw) @ [s*width,0.,0.]
                if swinging:
                    point[2] += 49*loft
            else:
                yaw = 0.
                a,b = (max(0,k-1),min(m.count-1,k+1)) if swinging else (k,k)
                x = z = ease(phase)
                if m.rise and swinging:
                    # The trailing foot crosses two risers. Stagger its lifts
                    # so the knee does not snap up through both at toe-off.
                    climb = phase if m.rise>0 else 1-phase
                    z = ease(climb/.37)
                    if b-a==2:
                        z = .5*(z+ease((climb-.33)/.36))
                    x = ease((climb-.28)/.72)
                    if m.rise<0:
                        x,z = 1-x,1-z
                point = np.array([s*width,0.,0.])+step*(a-progress)
                point[1] -= m.tread*(b-a)*x
                point[2] += m.rise*(b-a)*z
                if swinging:
                    point[2] += (72 if m.rise else 79)*loft
                    if not m.rise:
                        pitch = -22*sin(2*pi*phase)*sin(pi*phase)
            feet[s] = point,yaw+6*s,pitch,not swinging or u<=PLANT or u>=1-PLANT

        strength = ease(t*m.count)*ease((1-t)*m.count)
        weight = -side*sin(pi*u)**2
        swing = (feet[-1][0][1]-feet[1][0][1])/580
        return Pose(m,index,origin,heading,feet,weight=weight,swing=swing,
                    activity=strength,lift=loft,lead=max(-22,min(22,m.angle*.18))*sin(pi*t))


@dataclass
class Pose:
    move: Move
    index: int
    origin: np.ndarray
    heading: float
    feet: dict
    weight: float = 0.
    swing: float = 0.
    activity: float = 0.
    lift: float = 0.
    lead: float = 0.
    seated: float = 0.
