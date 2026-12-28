"""Reusable parts for Python flights. Metres, seconds, Z up, angles in degrees.

See examples/floating_garden.py. Keep a distinct name for each garden and jewel.
The cached meshes are local to the moving part, so a new pose changes no vertices.
"""
from functools import lru_cache
from math import pi, sin, tau

import numpy as np
from ashen_core import lathe, ring, triangles
from .swarm import turns


def arrival(t, at, start, end, *, duration=1., arc=.5, drop=.15):
    """Arc to a point over the seat and fall the final drop at speed. Hold at contact.

    The last quarter of the journey is vertical. Use the same at for the impact cue.
    """
    if duration <= 0 or drop < 0:
        raise ValueError("Give a positive journey time and a nonnegative drop")
    start, end = np.asarray(start, float), np.asarray(end, float)
    u = np.clip((t-at)/duration+1., 0., 1.)
    fly = min(1., u/.75)
    weight = fly*fly*(3.-2.*fly)
    z = arc*sin(pi*fly)**2 + drop*(weight-max(0., 4.*u-3.)**2)
    return start*(1.-weight)+end*weight+[0., 0., z]


def follow(s, t, path, *, offset=(0.,-5.,1.), lead=.12, fov=45., roll=0.):
    """Follow a callable world path. Aim ahead by lead seconds. Return the subject's XYZ."""
    subject = np.asarray(path(t), float)
    s.camera(subject+offset, path(min(t+lead, s.duration)), fov, roll=roll)
    return subject


# Facets run on alternating diagonals between the crown, girdle and pavilion.
def _bands(rows, *, base=False, cap=False, closed=True):
    points = np.array(rows)
    n = points.shape[1]
    i = np.arange((len(rows)-1)*n).reshape(-1,n)
    j = np.roll(i, -1, axis=1)
    if not closed:
        i, j = i[:,:-1], j[:,:-1]
    faces = [np.stack([i,j,i+n, i+n,j,j+n],-1).reshape(-1,3)]
    vertices = [points.reshape(-1,3)]
    for close, row, offset in [(base,0,0),(cap,-1,len(vertices[0])-n)]:
        if close:
            m = sum(map(len,vertices))
            vertices.append(points[row].mean(0,keepdims=True))
            rim = np.arange(n)+offset
            faces.append(np.stack([rim,np.roll(rim,-1 if row else 1),np.full(n,m)],1))
    return triangles(np.vstack(vertices), np.vstack(faces))


@lru_cache(maxsize=1)
def _jewellery():
    angles = np.arange(10)*tau/10
    stone = []
    for radius, z, shift in [(.012,-.86,0),(.52,-.125,.22),(.56,0,0),(.51,.21,.31),(.26,.596,0),(.012,.71,.26)]:
        a = angles+shift
        stone.append(np.stack([radius*np.cos(a),radius*np.sin(a),a*0+z],1))
    return _bands(stone,base=True,cap=True), ring(1.,.021), lathe([(.015,-.085),(.041,0),(.015,.085)], 7)


def jewel(s, t, name, center, *, size=1., color="#1685fc", gold="#f9b853"):
    """A cut stone in two independently turning hoops. Size is the inner radius."""
    stone, hoop, studs = _jewellery()
    c = np.asarray(center,float)
    s.add(stone, color, c, size, (9*sin(2*t),13*sin(t),64*t), name=name,
          metallic=.57, roughness=.084, emission=.38, reflection=.36)
    a = np.arange(24)*tau/24 + .46*t
    orbit = np.stack([np.cos(a),np.sin(a),np.zeros_like(a)],1)
    for i,sign in enumerate((-1,1)):
        radius = size*(1.+.126*i)
        tilt = turns((0,0,1),sign*.65*sin(t+.9*i)) @ turns((1,0,0),pi/2+.5*sin(1.73*t+2.1*i))
        finish = dict(metallic=.88,roughness=.18,emission=.16)
        s.swarm(hoop, c[None], tilt, radius, gold, name=f"{name}.ring{i}", **finish)
        s.swarm(studs, c+radius*orbit@tilt.T, tilt@turns((0,0,1),a)@turns((0,1,0),pi/2),
                radius, gold, name=f"{name}.studs{i}", **finish)


def _ground(x,y,seed):
    # Sink a winding streambed in the turf, opening to the south.
    channel = abs(x-.053*np.sin(6.*(y+1.)))
    profile = .054*(1.-x*x-y*y)+.021*np.sin(9.*x+seed)*np.cos(7.*y)+.012*np.sin(19.*y+11.*x)
    dry = np.clip((channel-.083)*17.,0.,1.)
    return profile*dry+(.028*(1.+y)-.034)*(1.-dry), channel


@lru_cache(maxsize=24)
def _island(seed, detail):
    rng = np.random.default_rng(seed)
    a = np.linspace(0.,tau,88 if detail else 44,endpoint=False)
    # Keep the lip at y = -1, where the falling water begins.
    coast = 1.+np.minimum(1.,abs(np.cos(a))*3.)*(.061*np.sin(a*7.+seed)+.034*np.sin(a*17.))
    r = np.linspace(1.,.005,36 if detail else 17)[:,None]*coast
    x, y = r*np.cos(a), r*np.sin(a)
    z,_ = _ground(x,y,seed)
    ground = np.stack([x,y,z],2)
    cliff = []
    flutes = rng.uniform(-.16,.095,len(a))
    for depth, width in [(1.14,.024),(.78,.35),(.49,.53),(.45,.69),(.26,.71),(.14,.91),(.08,.94)]:
        distance = width*(coast+flutes+rng.uniform(-.038,.038,len(a)))
        cliff.append(np.stack([distance*np.cos(a)+.16*depth,distance*np.sin(a),-depth+flutes*.16],1))
    cliff.append(ground[0])
    # The river ends under the northern bank and spills from the other end.
    v = np.linspace(.57,-1.012,53)
    width = .103*(.93+.07*np.sin(19*v))*np.clip((.57-v)*4+.02,0.,1.)
    stream = np.stack([np.stack([.053*np.sin(6.*(v+1.))+side*width,v,.028*(1.+v)+.006],1)
                       for side in (-1,1)])
    # Fixed sites and hue variation. Grass and rocks leave the channel open.
    xy = rng.uniform(-1.,1.,(1280 if detail else 220,2))
    zz, d = _ground(*xy.T,seed)
    valid = (np.linalg.norm(xy,axis=1)<.899)&(d>.13)
    sites = np.column_stack((xy,zz-.008))[valid]
    blade = triangles([[-.11,0.,0.],[.11,0.,0.],[.36,.11,1.],[.03,-.13,.0],[.03,.13,0.],[-.27,.26,.86]],
                      [[0,1,2],[3,4,5]])
    rock = lathe([(.56,-.49),(1.,.03),(.76,.64),(.37,.82)],7)
    patches = []
    for shape,points,scale,rgb in [(rock,sites[::9],(.024,.078),(.139,.161,.12)),
                                   (blade,sites,(.028,.081),(.28,.419,.074))]:
        n = len(points)
        patches.append((shape,points,turns((0,0,1),rng.uniform(0.,tau,n)),rng.uniform(*scale,n),
                        rng.uniform(.46,1.23,(n,1))*rgb))
    return _bands(ground,cap=True), _bands(cliff,base=True), _bands(stream,closed=False), patches


def garden(s, t, name, center, *, radius=4., heading=0., seed=0, detail="near", water=1.):
    """Move an island by its centre and yaw. Radius is in metres. Water controls flow from 0 to 1.

    Near uses one of the 16 volume slots for a waterfall. Far uses a light spray
    of droplets without a volume. Keep detail fixed across the shot.
    """
    if radius<=0 or detail not in ("near","far") or not 0<=water<=1:
        raise ValueError("Use positive radius, near or far detail and water in [0,1]")
    close = detail=="near"
    ground, cliff, stream, patches = _island(seed,close)
    turn = turns((0,0,1),np.deg2rad(heading))
    def place(point):
        return np.asarray(center)+np.asarray(point)@turn.T*radius
    pose = dict(pos=center, scale=radius, rot=(0.,0.,heading))
    s.add(cliff, name=name+".rock", made="basalt", **pose)
    s.add(ground, name=name+".lawn", made="moss", **pose)
    for i,(shape,points,rot,scale,rgb) in enumerate(patches):
        s.swarm(shape,place(points),turn@rot,radius*scale,rgb,name=f"{name}.cover{i}",shadow=i==0)
    trees = [(-.54,.31,.67,"fir","#2e664d"),(.56,.26,.73,"pine","#397559"),
             (-.45,-.38,.48,"birch","#ed9b45"),(.48,-.47,.43,"birch","#ed7971"),
             (-.31,.61,.49,"pine","#668045"),(.29,.65,.46,"fir","#466347")]
    for i,(x,y,h,kind,hue) in enumerate(trees if close else trees[:2]):
        z,_ = _ground(x,y,seed)
        s.plant(kind,place((x,y,z-.009)),height=radius*h,branching=19,leaf_size=.031,
                seed=seed+i,color=hue,rot=(0,0,heading+i*79),name=f"{name}.tree{i}")
    s.add(stream,"#399592",name=name+".stream",roughness=.132,reflection=.31,shadow=False,**pose)
    if water<=0:
        return
    lip = place((0.,-1.01,.006))
    height = 1.85*radius
    if close:
        flow = turn@[0.,-.86*np.sqrt(radius),-2.3*np.sqrt(height)]
        s.volume("falls",lip,flow=flow,radius=.021*radius,lip=5.,height=height,density=water,seed=seed)
    # Eddy spray leaves the same lip as the volume. Age is in seconds.
    i = np.arange(284 if close else 136)
    cycle, u = np.divmod(i*.61803398875+t/np.sqrt(height/4.905),1.)
    age = u*np.sqrt(height/4.905)
    x = (.108+.056*u)*radius*np.sin(14.738*i)
    y = -age*np.sqrt(radius)*(.77+.19*np.sin(i*9.11))
    z = age*(.31*np.cos(i*7.23)-4.905*age)
    drops = lip+np.stack([x,y,z],1)@turn.T
    width = radius*(.005 if close else .012)*(.01+np.sin(pi*u)**.55)*water
    s.swarm("box",drops,turn,width[:,None]*[1.,1.,5. if close else 14.],"#a6e6fa",
            name=name+".spray",ids=i+len(i)*cycle.astype(int),emission=.31,shadow=False,traced=False)
