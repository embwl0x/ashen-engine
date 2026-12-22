"""Broken masonry, inhabited terrace fronts, cliff talus and a ruined lookout bay."""
import math,random
import numpy as np
from .mesh import ARCADE, GILT, HOUSE, LANCET, OCHRE, ROCK, SLATE, STONE, TAU, TRIM, WOOD
from .architecture import arch, cornice, finial, turret

def raw_stone(m,x,y,z,w,d,h,rr,mat=ROCK):
    count=rr.randrange(5,9);pts=[];faces=[]
    shapes=[(.68,-.12), (1,.16),(.89,.74),(.48,1)]
    phi=rr.random()*2;rad=[rr.uniform(.63,1.21) for _ in range(count)]
    lean=rr.uniform(-.4,.4)
    for k,(size,height) in enumerate(shapes):
        for j in range(count):
            a=j*TAU/count+phi+.09*k
            pts.append((x+w*(math.cos(a)*rad[j]*size+lean*height),y+d*(math.sin(a)*rad[j]*size+.12*height),z+h*(height+rr.uniform(-.12,.12))))
    for k in range(3):
        for j in range(count):
            a=k*count+j;b=k*count+(j+1)%count
            faces.extend([(a,b,b+count),(a,b+count,a+count)])
    for j in range(1,count-1):faces.append((count*3,count*3+j,count*3+j+1))
    m.triangles(pts,faces,mat,(rr.uniform(.72,1.05),rr.uniform(.81,1.02),rr.uniform(.84,1.03)))

def fabric(m,x,y,z,w,length,seed):
    rr=random.Random(seed);xs=20;ys=23;pts=[];faces=[];uv=[]
    fringe=[rr.uniform(.70,1.) for i in range(xs)]
    for j in range(ys):
        v=j/(ys-1)
        for i in range(xs):
            u=i/(xs-1);depth=length*(1-.11*abs(2*u-1))*fringe[i] if v>.85 else length
            pts.append((x+(u-.5)*w+v*v*.68,y-.19*math.cos(u*13)-v*.95+v*.22*math.sin(v*10+u*3),z-v*depth))
            uv.append((u,v))
            if j and i:
                q=j*xs+i;faces.extend([(q-xs-1,q-xs,q),(q-xs-1,q,q-1)])
    m.triangles(pts,faces,20,(1,1,1),uv)
    m.bar((x-w*.67,y,z+.07),(x+w*.67,y,z+.07),.07,GILT,7)

def arcade_house(m,w,stories,seed):
    rr=random.Random(seed);bay=3.0;d=4.9;n=max(2,int(w/bay));w=n*bay
    h=2.8*stories
    m.box(0,.2,-3.2,w,d,h+3.2,STONE)
    for i in range(n):
        x=(i+.5)*bay-w*.5
        for f in range(stories):
            m.rectfront(x,-2.27,f*2.8+.1,bay-.08,2.8, HOUSE if f==0 or i%3 else LANCET)
        m.box(x-bay*.49,-2.42,-2,.21,.44,h+2.2,TRIM)
        if i%2==0:
            m.box(x,-1.4,h+.70,1.2,1.8,1.26)
            m.rectfront(x,-2.32,h+.83,.77,1.04,LANCET)
            m.roof(x,-1.4,h+1.97,1.63,2.02,1.02,.04)
    cornice(m,0,0,h-.06,w,d,.71)
    m.roof(0,.2,h+.25,w+.35,d+.68,3.10,.035)
    for j in range(2):
        x=rr.uniform(-.38,.38)*w
        m.box(x,.82,h+2.4,.6,.67,1.94);m.box(x,.82,h+4.28,.77,.82,.19,TRIM)

def grass(m,x,y,z,rr):
    vertices=[];faces=[]
    for i in range(30):
        a=rr.uniform(0,TAU);r=rr.uniform(.01,.22);xx=x+r*math.cos(a);yy=y+r*math.sin(a)
        h=rr.uniform(.07,.38);w=rr.uniform(.004,.012)
        j=len(vertices);vertices.extend([(xx-w,yy,z),(xx+w,yy,z),(xx+.035*math.cos(a),yy+.045*math.sin(a),z+h*.71),(xx+h*.45*math.cos(a),yy+h*.44*math.sin(a),z+h)])
        faces.extend([(j,j+1,j+2),(j+1,j+3,j+2)])
    m.triangles(vertices,faces,OCHRE,(.84,.76,.65))

def dress(m,isles,trees,shrubs,fires):
    rr=random.Random(54422)
    # Spalls, weathered rock shelves, ochre coppices and conifers down the fault lines.
    for ii,isle in enumerate(isles):
        count=160 if ii<3 else 62
        for j in range(count):
            a=rr.uniform(-math.pi,math.pi);t=rr.uniform(.02,.92)
            x,y,zz=isle.point(1+.20*t,a);z=(1-t)*zz+t*(-58)
            w=rr.uniform(1.6,6.4);h=rr.uniform(4.3,17.5)
            raw_stone(m,x,y,z-h*.75,w,w*rr.uniform(.54,1.0),h,rr)
            if rr.random()<.45 and t<.81:
                with m.place(x,y,z+h*.17,rr.random()*TAU,rr.uniform(.36,.89)):
                    m.stamp(rr.choice(trees if rr.random()<.61 else shrubs))
        for j in range(45):
            a=rr.uniform(-math.pi,math.pi);r=rr.uniform(.82,1.03);x,y,z=isle.point(r,a)
            raw_stone(m,x,y,z-.68,rr.uniform(.5,1.9),rr.uniform(.6,1.85),rr.uniform(.68,2.7),rr)
    # Occupied lower retaining galleries across the most visible south-facing terraces.
    for i,isle in enumerate(isles[:3]):
        layout=[(.78,17),(.59,14),(.97,18)] if i==0 else [(.63,12),(.85,15)]
        for rad,steps in layout:
            for j in range(steps):
                a=-math.pi+.11+(math.pi-.2)*(j+.5)/steps
                if (j*7+int(rad*10))%9==0:continue
                x,y,z=isle.point(rad,a)
                if i==0 and abs(y-129)<22 and abs(x)<31:continue
                with m.place(x,y,z-.82,angle=a+math.pi/2,scale=rr.uniform(.69,.89)):
                    arcade_house(m,rr.uniform(6.1,12.3),rr.choice([1,2,2,3]),77+j)
    # Round chapels break the rectangular mass of the abbey's near terraces.
    cit=isles[0]
    for x,y,r in [(-20,103,3.3),(15,107,3.1),(30,120,3.8),(-31,122,3.4)]:
        z=cit.at(x,y)-.9
        with m.place(x,y,z):
            m.shaft(0,0,-2,r*1.09,r,11.2,8)
            for s in range(8):
                with m.place(angle=s*TAU/8+math.pi/8):
                    m.rectfront(0,-r*.924-.022,3.2,r*.68,5.35,LANCET)
            m.shaft(0,0,9.2,r*1.15,r*.46,4.8,8,SLATE)
            m.shaft(0,0,14,r*.46,0,4.5,8,TRIM)
    # The approach is a built street descending into the outer ward.
    for side in [-1,1]:
        for j in range(6):
            x=side*rr.uniform(10.8,15.6);y=-87+j*7.6+rr.uniform(-1,1)
            if abs(y+52)<5 and side<0:continue
            with m.place(x,y,rr.uniform(30.7,34.3),angle=side*math.pi/2+.11,scale=rr.uniform(.82,1.02)):
                m.box(0,0,-44,8.4,6,45,STONE)
                arcade_house(m,rr.uniform(6,10),rr.choice([1,2,2]),j+40)
    with m.place(0,-25.5,36):
        for s in [-1,1]:
            fabric(m,s*6.52,-3.60,11.5,1.13,5.5 if s<0 else 3.7,41+s)
            # Fractured wing and a burnt, leaning roof truss.
            with m.place(s*11.8,1.85,0,angle=s*.27):
                m.box(0,0,-.6,3.8,4.6,5.9)
                for j in range(8):raw_stone(m,rr.uniform(-1.5,1.5),rr.uniform(-1.5,1.5),4.8,1,1,rr.uniform(.5,2.3),rr,STONE)
                for j in range(5):
                    m.bar((rr.uniform(-2,2),-2.3,2.7),(rr.uniform(-1,1),1.2,rr.uniform(6.4,9.7)),.13,WOOD,4)
        for j in range(83):
            x=rr.choice([-1,1])*rr.uniform(3.45,5.46);y=rr.uniform(-8,9)
            raw_stone(m,x,y,.018,rr.uniform(.06,.42),rr.uniform(.07,.29),rr.uniform(.05,.35),rr,STONE)
    # A split buttress frames the standing ledge at camera left.
    with m.place(-7.75,1.4,36.1,angle=-.29):
        m.box(0,0,0,2.65,3.32,.58,TRIM);m.box(0,0,.58,2.29,2.92,.38)
        m.box(0,0,.96,1.85,2.46,6.5)
        for x in [-.82,.82]:
            for y in [-1.04,1.04]:
                m.shaft(x,y,.68,.49,.43,.77,8,TRIM);m.shaft(x,y,1.45,.29,.265,5.8,9,TRIM)
                m.shaft(x,y,7.24,.31,.49,.36,8,TRIM)
        m.rectfront(0,-1.243,1.64,1.38,3.9,LANCET)
        m.rectfront(0,-1.246,5.8,1.65,1.12,ARCADE)
        cornice(m,0,0,5.54,1.87,2.50,.65)
        for j in range(11):raw_stone(m,rr.uniform(-.82,.82),rr.uniform(-1.1,1.1),7.0,.63,.76,rr.uniform(.39,1.8),rr,STONE)
    for j in range(74):
        a=rr.uniform(.4,math.pi);rad=rr.uniform(8.4,10)
        x=-3.75+rad*math.cos(a);y=-4.2+rad*math.sin(a)
        raw_stone(m,x,y,36.14,.11,.13,rr.uniform(.03,.20),rr)
        if j%3==0:grass(m,x,y,36.11,rr)
