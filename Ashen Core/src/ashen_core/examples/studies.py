"""Three complete small scenes. All angles are in degrees."""
import math
from ashen_core import Camera, Material, Scene, Sun, box, cylinder, lathe, ring

SAND = Material("#ddb083", grain=.65)
TERRA = Material("#be6846", grain=.42)
BRASS = Material("#ddb05f", roughness=.29, metallic=.82)


def colonnade(time=0):
    world = Scene(sun=Sun((-1,-.45,.7),2.1),fog=.006)
    world.add(box(22,23,.35),Material("#768d89"),position=(0,2,-.35),casts_shadow=False)
    shaft = lathe([(.67,0),(.67,.13),(.53,.18),(.5,.33),(.39,.42),(.33,3.5),(.44,3.6),(.56,3.72),(.57,3.92)],28)
    for x in (-2.65,2.65):
        for y in (-3,0,3,6,9):
            world.add(shaft,TERRA,(x,y,0))
            world.add(box(1.28,1.28,.2),SAND,(x,y,3.92))
        world.add(box(1.25,13.2,.42),SAND,(x,3,4.12))
        world.add(box(1.39,13.36,.12),BRASS,(x,3,4.54))
    return world, Camera.look_at((8.6,-12.5,6),(0,2.1,1.9),43)


def courtyard(time=0):
    world = Scene(sun=Sun((-.8,-.5,.75),2.4))
    world.add(box(16,14,.35),Material("#c8a78a",grain=.9),(0,1,-.35))
    world.add(box(15,.5,3.7),Material("#9c6954",grain=.7),(0,6,0))
    urn = lathe([(.54,0),(.72,.14),(.61,.3),(.85,.8),(.94,1.28),(.78,1.67),(.38,1.93),(.46,2.13)],48)
    for x,color,metal,rough in [(-3.25,"#248980",.1,.63),(0,"#be633d",.0,.85),(3.25,"#d6aa66",.86,.23)]:
        world.add(cylinder(1.24,.35),SAND,(x,1,0))
        world.add(urn,Material(color,rough,metal,.5),(x,1,.35))
    return world, Camera.look_at((6,-11,5),(0,1,.95),43)


def mobile(time=0):
    world = Scene(sun=Sun((-.7,-.9,.9)),horizon=(.70,.73,.72))
    world.add(box(18,18,.4),Material("#769088"),(0,0,-.4))
    world.add(cylinder(2.7,.45),SAND)
    world.add(cylinder(.22,2.4),BRASS,(0,0,.45))
    for index,(radius,color) in enumerate([(2.05,"#1b7574"),(1.62,"#d5994b"),(1.12,"#a95239")]):
        world.add(ring(radius,.10),Material(color,.35,.65),(0,0,3.0),(58,index*37+12,time*(18+index*8)+index*52))
    return world, Camera.orbit((0,0,2.4),10,-62+time*7,16,41)
