"""Meridian House: an original tidal observatory, entirely procedural."""
from functools import lru_cache
import math
import random

from ashen_core import Camera, Material, Scene, Sun, box, cylinder, lathe, prism, ring, triangles

LIMESTONE = [Material(c,.84,0,.78) for c in ("#d9b990","#cba77d","#ddbf9e","#c09d78","#e5c7a0")]
SHADE = Material("#745e50",.89,0,.7)
PATINA = Material("#397f7c",.45,.49,.55)
GOLD = Material("#e4aa59",.26,.86,.28)
DARK = Material("#623e2c",.51,.48,.45)
WATER = Material("#235153",.20,.30,.18,.94)


@lru_cache(maxsize=1)
def _structure():
    rng = random.Random(32041)
    scene = Scene(sun=Sun((-.85,.05,.43),3.15,(1,.80,.58)),ambient=.37,
                  fog=.008,horizon=(.86,.75,.61),zenith=(.18,.37,.53))
    block = box()
    def slab(x,y,z,w,d,h,mat,angle=0,casts=True):
        scene.add(block,mat,(x,y,z),(0,0,angle),(w,d,h),casts)
    def moulding(x,y,z,w,d):
        slab(x,y,z,w,d,.22,SHADE)
        slab(x,y,z+.22,w+.22,d+.22,.23,LIMESTONE[2])
        slab(x,y,z+.45,w+.05,d+.05,.09,GOLD)
    # Waterline, long stepped causeway, stone quay and stairs.
    slab(0,0,-.68,240,235,.3,WATER,casts=False)
    for i in range(75):
        x,y = rng.uniform(-27,30),rng.uniform(-30,26)
        slab(x,y,-.372,rng.uniform(.10,1.55),rng.uniform(.009,.044),.008,
             Material(rng.choice(["#508784","#477f7e","#63908a"]),.25,.3),rng.uniform(-8,8),False)
    slab(0,4,-.45,13,11,1.92,SHADE)
    for row in range(3):
        for i in range(13):
            slab(i-6,.10-1.68, -.39+row*.60,.985,.36,.585,rng.choice(LIMESTONE))
    moulding(0,4,1.40,13.1,11.2)
    for i in range(15):
        slab(0,-11.55+i*.68,-.40,3.4+i*.09,.70,.17+i*.147,rng.choice(LIMESTONE))
    for x in (-2.13,2.13):
        slab(x,-8.3,-.42,.22,6.9,.59,SHADE)
        for y in (-11.5,-8.3,-5.2):
            slab(x,y,.02,.53,.54,.69,LIMESTONE[1])
            slab(x,y,.71,.55,.56,.09,PATINA)
    # A circular instrument aligned to the channel, with engraved divisions.
    centre_y = 1
    for r,z,h,mat in [(3.25,1.92,.22,LIMESTONE[1]),(2.93,2.14,.18,SHADE),(2.78,2.32,.2,GOLD),
                      (2.68,2.52,.43,LIMESTONE[3]),(2.48,2.95,.12,PATINA)]:
        scene.add(cylinder(r,h,80),mat,(0,centre_y,z))
    column = lathe([(.82,0),(.9,.18),(.66,.31),(.44,1.36),(.67,1.48),(.70,1.58)],40)
    scene.add(column,DARK,(0,centre_y,3.04))
    for r,tube,tilt,yaw,mat in [(2.34,.14,90,0,GOLD),(2.09,.085,59,38,PATINA),(1.73,.105,96,-36,GOLD),(1.35,.047,41,-20,DARK)]:
        scene.add(ring(r,tube,128,12),mat,(0,centre_y,5.85),(tilt,0,yaw))
    tooth=box(.035,.12,.18)
    for i in range(96):
        a=math.tau*i/96
        scene.add(tooth,DARK,(2.34*math.sin(a),centre_y-.13,5.85+2.34*math.cos(a)),(0,i*3.75,0))
    orb=lathe([(.07,-.64),(.35,-.54),(.53,-.34),(.63,0),(.53,.34),(.35,.54),(.07,.64)],48)
    scene.add(orb,PATINA,(0,centre_y,5.85))
    # Masonry arcades: radial voussoirs, courses, capitals, coping and inlay.
    r,outer=1.04,1.36
    wedges=[]
    for i in range(13):
        a,b=math.pi*i/13+.003,math.pi*(i+1)/13-.003
        wedges.append(prism([(r*math.cos(a),r*math.sin(a)),(outer*math.cos(a),outer*math.sin(a)),
                             (outer*math.cos(b),outer*math.sin(b)),(r*math.cos(b),r*math.sin(b))],.89))
    pier=lathe([(.44,0),(.46,.15),(.34,.27),(.29,.40),(.26,2.32),(.34,2.43),(.43,2.49),(.45,2.66)],16)
    for side in (-1,1):
        x=side*5.54
        for j in range(5):
            y=-.55+2.54*j
            scene.add(pier,LIMESTONE[(j+2)%5],(x,y,1.92))
            slab(x,y,4.58,1.02,1.0,.21,LIMESTONE[0])
            if j<4:
                for i,wedge in enumerate(wedges):
                    scene.add(wedge,LIMESTONE[(i+j)%5],(x,y+1.27,4.76),(0,0,90))
        moulding(x,4.55,6.08,1.21,11.18)
        for j in range(26):
            slab(x, -.7+j*.416,6.63,1.08,.36,.25,LIMESTONE[j%5])
    # Stepped rear towers in warm stone with oxidised metal fins.
    for x,y,h in [(-5.55,10.15,9.5),(5.55,10.15,9.5),(-9.7,13.7,6.5),(10.1,15.3,6)]:
        slab(x,y,-.42,3.7,3.85,2.45,SHADE)
        for level in range(7):
            size=3.25-level*.135
            slab(x,y,2+level*h/7,size,size,h/7-.034,LIMESTONE[(level+2)%5])
            if level in (1,4,6): moulding(x,y,2+(level+.82)*h/7,size+.17,size+.17)
        for k in range(5):
            slab(x-.88+k*.44,y-1.12,2+h*.62,.19,.30,h*.30,PATINA)
        slab(x,y,2+h+.12,2.93,2.93,.22,PATINA)
        scene.add(lathe([(1.40,0),(1.30,.24),(.22,1.32),(.10,1.73)],4),GOLD,(x,y,2+h+.32),(0,0,45))
    # Three ridgelines share the sea horizon but have independent folds and colour.
    for layer,(base_y,peak,colour) in enumerate([(65,14,"#9d9695"),(45,10,"#9a8577"),(31,7,"#8d7765")]):
        vertices, faces = [], []
        nx, ny = 181, 10
        for j in range(ny):
            v=j/(ny-1)
            for i in range(nx):
                x=-99+1.1*i
                flank=abs(x-1)*.05
                waves=math.sin(x*.123+layer*1.74)*.23+math.sin(x*.34-layer)*.11+math.cos(x*.86+layer)*.06
                envelope=min(1,.14+flank)*(.60+waves)
                ridge=math.sin(math.pi*v)**.72
                y=base_y+v*12+1.3*math.sin(.19*x+layer+v)
                z=-.62+peak*envelope*ridge+.18*math.sin(i*.8+j*.6)*ridge
                vertices.append((x,y,z))
                if i and j:
                    a=j*nx+i
                    faces.extend([(a-nx-1,a-nx,a),(a-nx-1,a,a-1)])
        scene.add(triangles(vertices,faces),Material(colour,grain=.75),casts_shadow=False)
    # Brass latitude wires and axle make the globe legible on a close pass.
    for lat in (-52,-28,0,28,52):
        a=math.radians(lat)
        scene.add(ring(.643*math.cos(a),.015,64,6),GOLD,(0,centre_y,5.85+.62*math.sin(a)))
    for angle in range(0,180,30):
        scene.add(ring(.645,.012,64,6),GOLD,(0,centre_y,5.85),(90,0,angle))
    scene.add(cylinder(.052,4.14,16),GOLD,(0,centre_y,3.82))
    # Pier-side wing walls and arcaded harbour foundations.
    for side in (-1,1):
        x=side*8.9
        slab(x,10.1,-.48,3.4,9.1,2.30,LIMESTONE[3])
        moulding(x,10.1,1.74,3.45,9.15)
        for bay in range(4):
            y=6.0+bay*2.25
            slab(x,y,2.26,1.0,.82,2.13,LIMESTONE[1])
            if bay<3:
                for k,wedge in enumerate(wedges):
                    scene.add(wedge,LIMESTONE[(k+bay)%5],(x,y+1.13,4.37),(0,0,90),(.9,.77,.82))
        moulding(x,9.37,5.39,1.34,7.58)
    # Narrow enamel standards and copper stripes animate the tower silhouettes visually.
    for side in (-1,1):
        x=side*5.55
        for dx in (-.68,.68):
            for k in range(11):
                z=4.15+k*.41
                sway=.10*math.sin(k*.55+side)
                slab(x+dx+sway,8.50,z,.55,.09,.42,PATINA)
                if k in (1,2,8): slab(x+dx+sway,8.44,z+.06,.52,.03,.065,GOLD)
    # Rows of slender ribs and marble inlay dress the raised processional walk.
    for side in (-1,1):
        for k in range(15):
            y=-1.36+k*.71
            slab(side*4.14,y,1.94,.12,.56,.08,GOLD)
        for j in range(7):
            x=side*(2.95+j*.45)
            slab(x,-1.82,.17,.13,.21,1.16,LIMESTONE[0])
    return tuple(scene.objects), scene.sun, scene.ambient, scene.fog, scene.horizon, scene.zenith


def meridian(time=0):
    objects,sun,ambient,fog,horizon,zenith = _structure()
    world = Scene(sun,ambient,fog,horizon,zenith)
    world.objects.extend(objects)
    world.reflection_z = -.38
    world.surface_time = time
    u = min(max(time/5,0),1)
    ease=u*u*(3-2*u)
    camera=Camera.look_at((10.8-13.7*ease,-21.5+8.1*ease,4.2-1.1*ease),
                          (.3*ease,2.9,4.72+.85*ease),44-3.5*ease)
    return world,camera
