"""One continuous flight. Try preview --at .1,1.35,2.1,3.4167,5.9 --fps 60."""
from math import sin

import numpy as np

from studio.cinematic import arrival, follow, garden, jewel
from studio.events import Timeline

DURATION = 6
GARDENS = [
    ("west", 81, [-5.7, 4., -.46], 3.8, -24.),
    ("east", 126, [5.7, 4., -.34], 3.85, 24.),
    ("heart", 205, [0., 10.4, .23], 4.73, 0.),
]
EVENTS = Timeline(60, [dict(frame=frame,name=name,material="stone",strength=.9,position=seat)
                       for name,frame,seat,_,_ in GARDENS])
SOUNDTRACK = {"cues": EVENTS.cues()}
BOUNDARIES = {name+".spray": [EVENTS.time(name)-.25] for name,*_ in GARDENS}


def path(t):
    x = min(t/4.77,1.)
    u = x*x*(3.-2.*x)
    return np.array([.72*sin(t*1.46)*(1.-u),-3.+13.4*u,1.65+.45*u+.18*sin(t*2.)])


def build(s,t):
    s.light(sun=(56,21),clouds=.48,haze=.38,wind=(1.9,.41),
            layers=[dict(level=-11,height=6,density=.14)])
    pull = np.clip((t-3.28)/2.72,0.,1.)
    pull = pull*pull*(3.-2.*pull)
    eye = (5.*pull,-3.35-13.*pull,1.07+3.22*pull)
    center = follow(s,t,path,offset=eye,lead=.087,fov=47,roll=3*sin(1.2*t))
    jewel(s,t,"sapphire",center,size=.63)
    for i,(name,_,seat,radius,yaw) in enumerate(GARDENS):
        at = EVENTS.time(name)
        start = np.add(seat,[(-1 if i==0 else 1)*6.,3.,4.8])
        point = arrival(t,at,start,seat,duration=1.68,arc=.44,drop=.35)
        turn = yaw+47.*np.clip((at-t)/1.68,0.,1.)**2
        garden(s,t,name,point,radius=radius,heading=turn,seed=23+i,
               water=float(np.clip((t-at+.25)*1.4,0.,1.)))
