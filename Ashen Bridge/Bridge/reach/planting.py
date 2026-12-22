"""Foliage LODs. Each crown is three intersecting, folded alpha-tested surfaces."""
import math,random
from .mesh import TAU
from .dressing import raw_stone

def plant(m,x,y,z,h,type_id,rr):
    w=h*([.72,1.04,2.1,1.16][type_id-21]);yaw=rr.random()*TAU
    for j in range(3):
        a=yaw+j*math.pi/3;dx,dy=math.cos(a)*w*.5,math.sin(a)*w*.5
        # Offset the centreline to give each leaf cluster actual volume.
        ex,ey=-math.sin(a)*w*.12,math.cos(a)*w*.12
        p=[(x-dx,y-dy,z),(x+ex,y+ey,z),(x+dx,y+dy,z),(x-dx,y-dy,z+h),(x+ex,y+ey,z+h),(x+dx,y+dy,z+h)]
        m.triangles(p,[(0,1,4),(0,4,3),(1,2,5),(1,5,4)],type_id,(.92,.94,.91),[(0,0),(.5,0),(1,0),(0,1),(.5,1),(1,1)])
def planting(m,isles):
    rr=random.Random(914)
    for ii,isle in enumerate(isles):
        clusters=18 if ii<3 else 31
        for g in range(clusters):
            a=rr.uniform(-math.pi,math.pi);rad=rr.uniform(.91,1.02) if ii<3 else rr.uniform(.28,.98)
            x0,y0,_=isle.point(rad,a)
            for j in range(rr.randint(6,17)):
                x=x0+rr.gauss(0,2.5);y=y0+rr.gauss(0,2.7)
                if ii==3 and abs(x)<17:continue
                dx=(x-isle.x)/isle.rx;dy=(y-isle.y)/isle.ry
                rd=math.hypot(dx,dy)/isle.rim(math.atan2(dy,dx))
                if rd>1.0:continue
                k=rr.choices([21,22,23,24],[52,12,29,7])[0]
                h=rr.uniform(2.1,5.8) if k<23 else rr.uniform(.43,1.6)
                plant(m,x,y,isle.at(x,y)-.23,h,k,rr)
        for j in range(110):
            a=rr.uniform(-math.pi,math.pi);t=rr.uniform(.06,.66);r=1+.20*t
            x,y,crest=isle.point(r,a);z=crest*(1-t)-58*t
            if j%3==0:raw_stone(m,x,y,z-.9,1.66,1.38,2.1,rr)
            plant(m,x,y,z-.54,rr.uniform(.8,2.7),rr.choice([21,23,23]),rr)
    for i in range(27):
        a=rr.uniform(.13,math.pi);rad=rr.uniform(8.8,10.1);x=-3.75+rad*math.cos(a);y=-4.2+rad*math.sin(a)
        plant(m,x,y,36.11,rr.uniform(.19,.61),24 if i%5 else 23,rr)
    for s in [-1,1]:
        for i in range(39):
            plant(m,s*rr.uniform(4.72,5.42),rr.uniform(-48,-20),36.01,rr.uniform(.10,.50),rr.choice([23,24]),rr)
    # Faulted abutments below the thin southern approach support the street frontage.
    for j in range(145):
        y=rr.uniform(-90,-42);x=rr.choice([-1,1])*rr.uniform(7,15.3)
        foot=rr.uniform(-45,-17);roof=rr.uniform(23.5,29.0)
        raw_stone(m,x,y,foot,rr.uniform(3.7,6.1),rr.uniform(4.7,8.4),(roof-foot)*.90,rr)
