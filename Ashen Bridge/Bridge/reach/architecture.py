"""Limestone construction kit: solid voussoirs, compound piers, open lanterns and flying arches."""
import math, random
import numpy as np
from .mesh import ARCADE, GILT, HOUSE, LANCET, ROSE, SLATE, STONE, TAU, TRIM, VOID, Workshop
rng=random.Random(28731)

def archline(span, rise, t):
    # Two circular arcs meet at a cusp. Sampling by angle keeps the spring vertical.
    a=abs(t); th=(1-a)*math.pi/3
    return math.copysign(span*(math.cos(th)-.5),t), rise*math.sin(th)/math.sin(math.pi/3)

def arch(m,x,y,spring,span,rise,band,depth,mat=TRIM,n=16,blocks=False,cap=None):
    def xy(t,k):
        xx,zz=archline(span+2*k,rise+k,t)
        return (x+xx,spring+zz)
    pts=[]; faces=[]
    for j in range(n):
        step=2/n; t=-1+j*step
        gap=step*.019 if blocks else 0
        a,b=t+gap,t+step-gap
        lower=[xy(a,0),xy(b,0)];upper=[xy(a,band),xy(b,band)]
        if cap is not None: upper=[(lower[0][0],cap),(lower[1][0],cap)]
        loop=[lower[0],lower[1],upper[1],upper[0]]
        offset=len(pts)
        pts += [(u,vv,h) for vv in [y-depth/2,y+depth/2] for u,h in loop]
        faces.extend([[offset+i for i in tri] for tri in [(0,1,2),(0,2,3),(4,6,5),(4,7,6),(0,4,5),(0,5,1),(3,2,6),(3,6,7),(0,3,7),(0,7,4),(1,5,6),(1,6,2)]])
    m.triangles(pts,faces,mat)
def finial(m,x,y,z,h,fancy=False):
    r=h*.105
    m.shaft(x,y,z,r*1.18,r*1.18,h*.10,4,TRIM,phase=math.pi/4)
    m.shaft(x,y,z+h*.10,r,r*.56,h*.41,4,STONE,phase=math.pi/4)
    m.shaft(x,y,z+h*.51,r*.8,r*.04,h*.47,4,TRIM,phase=math.pi/4)
    if fancy:
        for k in (.28,.46,.61,.74,.86):
            m.shaft(x,y,z+h*k,r*(1.2-k),r*(.85-k*.7),h*.04,4,GILT)
def cornice(m,x,y,z,w,d,scale=1):
    for dz,ex,ht,mat in [(0,.12,.22,TRIM),(.22,.28,.22,TRIM),(.44,.38,.13,STONE)]:
        m.box(x,y,z+dz*scale,w+ex*2*scale,d+ex*2*scale,ht*scale,mat)
def turret(m,x,y,z,r,h,openwork=False):
    n=8
    m.shaft(x,y,z,r*1.1,r,h*.12,n)
    m.shaft(x,y,z+h*.12,r,r*.91,h*.35,n)
    m.shaft(x,y,z+h*.46,r*.96,r*1.06,h*.035,n,TRIM)
    if openwork:
        for i in range(n):
            a=i*TAU/n; px=x+r*.77*math.cos(a);py=y+r*.77*math.sin(a)
            m.shaft(px,py,z+h*.49,r*.14,r*.11,h*.19,5,TRIM)
        m.shaft(x,y,z+h*.677,r*.95,r*1.05,h*.025,n,TRIM)
    else: m.shaft(x,y,z+h*.495,r*.88,r*.82,h*.20,n)
    m.shaft(x,y,z+h*.70,r*1.08,r*.55,h*.09,n,SLATE)
    m.shaft(x,y,z+h*.79,r*.56,r*.038,h*.19,n,SLATE)
    m.shaft(x,y,z+h*.97,r*.08,0,h*.075,5,GILT)

def lantern(m,r=6,h=46):
    """Octagonal tower with a genuine open bell stage and eight gabled faces."""
    n=8; a0=math.pi/8; mid=h*.40
    for z,rr1,rr2,ht,mt in [(0,r*1.13,r*1.04,h*.13,STONE),(h*.13,r,r,mid-h*.13,STONE),(mid,r*1.12,r*1.19,h*.023,TRIM)]:
        m.shaft(0,0,z,rr1,rr2,ht,n,mt,phase=a0)
    ap=r*math.cos(math.pi/n); side=2*r*math.sin(math.pi/n)
    for i in range(n):
        ang=i*TAU/n
        with m.place(angle=ang):
            m.rectfront(0,-ap-.015,h*.09,side*.86,h*.285,LANCET)
            for s in [-1,1]:
                xx=s*side*.49
                m.shaft(xx,-ap,h*.03,r*.09,r*.058,h*.60,5,TRIM)
            m.box(-side*.45,-ap,mid,side*.16,r*.19,h*.198,TRIM)
            arch(m,0,-ap,mid+h*.135,side*.79,h*.068,r*.11,r*.28,n=8)
            m.triangles([(-side*.58,-ap-.07,mid+h*.19),(side*.58,-ap-.07,mid+h*.19),(0,-ap-.07,mid+h*.29)],[(0,1,2)],TRIM)
            finial(m,-side*.48,-ap,mid+h*.19,h*.18)
    b=h*.61
    for dz,f1,f2,ht,mt in [(0,1.04,1.1,.024,TRIM),(.024,1.15,.78,.07,SLATE),(.094,.78,.24,.265,SLATE),(.359,.24,.12,.049,TRIM),(.408,.12,.013,.094,SLATE)]:
        m.shaft(0,0,b+h*dz,r*f1,r*f2,h*ht,n,mt,phase=a0)
    for i in range(n):
        a=a0+i*TAU/n
        pts=[(r*f*math.cos(a),r*f*math.sin(a),b+h*dz) for f,dz in [(1.12,.023),(.78,.094),(.24,.359),(.03,.496)]]
        for p,q in zip(pts,pts[1:]):m.bar(p,q,r*.018,GILT,4)
    m.bar((0,0,h*1.09),(0,0,h*1.145),r*.026,GILT)
    for i in range(n):
        a=a0+i*TAU/n
        x,y=math.cos(a)*r*1.02,math.sin(a)*r*1.02
        finial(m,x,y,h*.585,h*.205,True)
        m.bar((x,y,h*.67),(x*.54,y*.54,h*.84),r*.047,TRIM,6)

def house(seed):
    rr=random.Random(seed); m=Workshop()
    w=rr.uniform(4.2,7.8); d=rr.uniform(3.8,6.4); h=rr.uniform(4,8.4)
    m.box(0,0,-1,w,d,h+1)
    for a,W,D in [(0,w,d),(math.pi/2,d,w),(math.pi,w,d),(math.pi*1.5,d,w)]:
        with m.place(angle=a):
            for j in range(max(1,round(W/4))):
                count=max(1,round(W/4)); x=W*((j+.5)/count-.5)
                m.rectfront(x,-D/2-.012,h*.05,W/count,h*.88,HOUSE)
            m.box(0,-D/2-.03,h*.48,W,.15,.14,TRIM)
    cornice(m,0,0,h-.22,w,d,.65)
    roofH=d*rr.uniform(.54,.86)
    m.roof(0,0,h+.11,w+.62,d+.56,roofH,rr.choice([.04,.13,.23]),(rr.uniform(.7,1.22),1,rr.uniform(.82,1.23)))
    m.box(w*.27,d*.10,h+roofH*.62,.68,.77,roofH*.57,STONE)
    m.box(w*.27,d*.10,h+roofH*1.18,.82,.91,.17,TRIM)
    for j in range(rr.choice([1,2])):
        xx=(-.20+j*.4)*w
        m.box(xx,-d*.34,h+.25,1.24,.85,1.24,STONE)
        m.rectfront(xx,-d*.34-.435,h+.41,.64,.85,VOID)
        m.roof(xx,-d*.34,h+1.48,1.55,1.18,.93,.05)
    return m.region()

def abbey(m):
    # Longitudinal nave, two aisles, transept, octagonal choir and westwerk.
    m.box(0,0,0,50,14,18)
    m.roof(0,0,18.12,51,14.8,9,.033)
    m.box(0,0,0,14,32,17)
    with m.place(angle=math.pi/2):m.roof(0,0,17,32.9,14.5,8,.035)
    m.shaft(24,0,0,9.1,9.1,15,10)
    m.shaft(24,0,15,9.4,2.8,7.7,10,SLATE)
    for side in [-1,1]:
        with m.place(angle=0 if side==-1 else math.pi):
            m.box(0,-9.45,0,49,5.1,8)
            m.quad((-24.8,-12.4,8),(24.8,-12.4,8),(24.8,-6.8,13),(-24.8,-6.8,13),SLATE)
            for i in range(9):
                x=-22+i*5.5
                m.rectfront(x,-7.025,12.2,4.75,5.64,LANCET)
                m.rectfront(x,-12.02,.8,4.8,6.8,LANCET)
                xx=x-2.5
                m.box(xx,-13,0,.96,2.0,10.3,TRIM)
                m.box(xx,-12.95,9.9,1.22,2.3,.55,TRIM)
                finial(m,xx,-13,10.45,4.6,True)
                for z in [7.5,11.5]:
                    p=(xx,-13,z); q=(xx,-10.5,z+.4); t=(xx,-7,z+4.0)
                    m.bar(p,q,.37,TRIM,6);m.bar(q,t,.37,TRIM,6)
                finial(m,xx,-7,18,3.3)
            m.rectfront(0,-16.02,5.8,11.25,10.7,ROSE)
            arch(m,0,-16.25,4.1,3.8,3.4,.45,.75,n=12)
            for s in [-1,1]:turret(m,s*6.8,-15.5,0,1.03,25,True)
    for s in [-1,1]:
        with m.place(-23,s*6.85,11,scale=.78):lantern(m,4,38 if s<0 else 41)
    with m.place(3,0,18):lantern(m,6.55,54)
    # High west-facing gables and ridge cresting stand clear of the sky.
    for x in np.linspace(-22,21,14):
        m.bar((x,0,26.9),(x,0,28.25),.082,GILT,5)
        m.bar((x-.34,0,27.54),(x+.34,0,27.54),.049,GILT,4)
    for s in [-1,1]:
        with m.place(0,-16.30,0):
            m.bar((0,-.5,24.9),(s*7.32,-.5,17.25),.27,TRIM,6)
            for j in range(1,9):
                u=j/10
                finial(m,s*7.3*u,-.5,24.6-u*7.6,.91)
    for x in [-18.7,-13.3,-7.7,9.3,15.0,20.4]:
        for side in [-1,1]:
            with m.place(x,side*13.3,0,angle=math.pi/2 if side<0 else -math.pi/2):
                # Upper fliers rise across the aisle in two independent ribs.
                m.box(-1.6,0,0,1.17,1.12,11.1)
                m.bar((-1.6,0,11.1),(1.55,0,12.9),.41,TRIM,6)
                m.bar((1.55,0,12.9),(6.8,0,17.7),.43,TRIM,6)
                m.bar((-1.6,0,8.85),(1.55,0,10.4),.29,TRIM,6)
                m.bar((1.55,0,10.4),(6.8,0,14.2),.34,TRIM,6)
                finial(m,-1.6,0,11.1,5.35,True)
                for j in [0,1,2]:
                    m.bar((-.8+j*1.1,0,9.95+j*.48),(-.8+j*1.1,0,11.5+j*.63),.11,TRIM,5)
    for j in range(5):
        a=j*math.pi/4-math.pi/2;turret(m,24+8.5*math.cos(a),8.5*math.sin(a),4,1.2,18,True)

def viaduct(m,length,bays,deck,width,depth=68,ornate=True):
    span=length/bays; pw=span*.15; spr=deck-span*.95
    m.box(0,0,deck-1.2,length,width,1.2)
    for i in range(bays):
        x=-length/2+span*(i+.5)
        arch(m,x,0,spr,span-pw,span*.73,.6,width*.86,STONE,n=16,cap=deck-.75)
        for s in [-1,1]:
            arch(m,x,s*width*.445,spr,span-pw,span*.73,span*.065,.39,TRIM,n=16,blocks=True)
    for i in range(bays+1):
        x=-length/2+span*i
        m.box(x,0,deck-depth,pw,width*.89,depth-1.0)
        for s in [-1,1]:
            m.box(x,s*width*.43,deck-depth,pw*.58,width*.24,depth-.3,TRIM)
            if ornate:finial(m,x,s*width*.49,deck,span*.20)
    for s in [-1,1]:
        m.box(0,s*width*.49,deck,length,.36,.75);m.box(0,s*width*.49,deck+.75,length,.52,.18,TRIM)
        if ornate:
            for i in range(int(length/2.6)):
                m.box(-length/2+i*2.6,s*width*.49,deck+.90,1,.46,.60)

def gate(m):
    span=9.8; spring=4.7; rise=6.6; depth=5.4; width=22
    for s in [-1,1]:
        x=s*(span/2+(width-span)/4)
        m.box(x,0,-.25,(width-span)/2,depth,15.65)
        for v in [-1,1]:
            with m.place(x,v*(depth/2+.03),0,angle=0 if v==-1 else math.pi):
                m.rectfront(0,-.02,6.1,4.7,7.2,LANCET)
                m.rectfront(0,-.02,1.0,4.1,3.2,ARCADE)
                cornice(m,0,0,5.4,5.9,.44,.9)
        for v in [-1,1]:
            turret(m,s*(width/2-.25),v*(depth/2-.2),0,1.19,18+(2 if s<0 else -3.4),True)
    arch(m,0,0,spring,span,rise,.8,depth,STONE,28,cap=15.4)
    for v in [-1,1]:
        for layer in range(4):
            sp=span+.49*layer
            yy=v*(depth/2+.16*layer-.64)
            arch(m,0,yy,spring,sp,rise+.27*layer,.34,.58,TRIM,28,True)
            for s in [-1,1]:
                px=s*sp/2
                m.shaft(px,yy,.0,.31,.31,.47,8,TRIM)
                m.shaft(px,yy,.47,.21,.23,spring-.84,10,TRIM)
                m.shaft(px,yy,spring-.37,.26,.39,.37,8,TRIM)
        m.rectfront(0,-depth/2-.022,12.6,2.85,2.6,ROSE)
        cornice(m,0,v*depth*.505,15.3,width,.65,1.0)
    for j in range(23):
        x=-10.5+j*.94
        n=max(0,round(2.4+math.sin(j*.96)*1.48+.66*math.cos(j*.43)))
        if j in [13,14,15,18]:n=0
        for k in range(n):
            m.box(x+.1*(k%2),0,15.9+k*.44,.9,2.1,.42,STONE,(.89+.08*(j%3),.92,.93))
    for s in [-1,1]:
        for y in [-3.05,3.05]:
            m.box(s*7.65,y,0,1.25,1.4,12.6,TRIM)
            m.box(s*7.65,y,12.6,1.45,1.57,.45)
            finial(m,s*7.65,y,13.05,7.8 if s<0 else 4.4,True)
    # An incomplete triangular gable rises over the arch; the eastern rake has fallen.
    for row in range(8):
        count=15-row*2
        for j in range(count):
            x=(j-(count-1)*.5)*.58
            if x>.48 and row>=3 or (j==count-1 and row in [2,4,6]):continue
            m.box(x,-1.86,15.81+row*.44,.56,1.44,.44,STONE)
        x=-4.55+row*.58
        m.bar((x,-2.68,16.05+row*.44),(x+.64,-2.68,16.53+row*.44),.21,TRIM,6)
        if row%2==0:finial(m,x,-2.71,16.08+row*.44,.86)
    for y in [-1.65,0,1.65]:
        arch(m,0,y,spring,span-.12,rise-.10,.29,.29,TRIM,22,True)
