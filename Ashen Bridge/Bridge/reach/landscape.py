"""Geography, planted terraces, constructed bridge approach and waterfall ribbons."""
import math, random
import numpy as np
from .mesh import ALPINE, ARCADE, EARTH, FALL, LANCET, OCHRE, PAVING, PINE, ROCK, STONE, TAU, TRIM, V, WATER, WOOD, Workshop, norm
from .architecture import abbey, cornice, finial, gate, house, lantern, viaduct

def noise(x,y,seed=1):
    ix=np.floor(x); iy=np.floor(y); a=x-ix;b=y-iy
    a=a*a*(3-2*a);b=b*b*(3-2*b)
    def hash(dx,dy):
        v=np.sin((ix+dx)*127.1+(iy+dy)*311.7+seed*71.31)*43758.5453
        return v-np.floor(v)
    return (1-b)*((1-a)*hash(0,0)+a*hash(1,0))+b*((1-a)*hash(0,1)+a*hash(1,1))

def terrain_grid(m,X,Y,Z,material,tint=(1,1,1)):
    H,W=X.shape
    vertices=np.stack([X,Y,Z],-1)
    a=np.arange(H*W).reshape(H,W)[:-1,:-1].ravel()
    faces=np.vstack([np.stack([a,a+1,a+W],1),np.stack([a+1,a+W+1,a+W],1)])
    dx=np.gradient(vertices,axis=1);dy=np.gradient(vertices,axis=0)
    normals=norm(np.cross(dx,dy))
    m.triangles(vertices.reshape(-1,3),faces,material,tint,normals=normals.reshape(-1,3))

def mountains(m):
    # Several kilometres of separate three-dimensional folded ridges.
    for k,(Ybase,base,amp,step) in enumerate([(322,-62,84,3.4),(560,-47,128,5.2),(879,-54,181,7.0),(1330,-67,280,11.5)]):
        xx=np.arange(-1300,1300+step,step); yy=np.linspace(-96-45*k,110+38*k,50)
        X,Q=np.meshgrid(xx,yy)
        crest=(noise(X*.013,np.zeros_like(X),k+2)-.5)*(65+18*k)+(noise(X*.037,0*X,4+k)-.5)*17
        rng=np.random.default_rng(410+k)
        profile=.52+noise(X/(140+k*30),0*X,23+k)*.76
        for pk in np.arange(-1380,1460,80+34*k):
            at=pk+rng.uniform(-35,35); peak=np.maximum(0,1-np.abs((X-at)/(rng.uniform(74,144)*(1+.22*k))))
            profile+=rng.uniform(.18,.53)*peak**1.45
        delta=Q-crest
        spur=(noise(X*(.018/(1+.19*k)),Q*.009,13+k)-.5)*(51+k*13)
        ridge=np.exp(-(np.abs(delta)/(66+15*k+spur))**1.08)
        profile+=(noise(X*.031+Q*.012,Q*.014,33+k)-.5)*.21
        rough=np.zeros_like(X)
        for j,weight in enumerate([.24,.16,.09,.04,.018]):
            f=2**j/(59+k*11)
            rough+=weight*(.45-np.abs(noise(X*f+(Q*f)*.36,Q*f*.85,46+j+k)*2-1))
        Z=base+amp*(profile*ridge+rough*np.sqrt(ridge)) 
        terrain_grid(m,X,Q+Ybase,Z,ALPINE,(.83+.045*k,.92+.012*k,1))
class Mesa:
    def __init__(self,x,y,rx,ry,top,seed):
        self.x,self.y,self.rx,self.ry,self.top,self.seed=x,y,rx,ry,top,seed
    def rim(self,a):
        k=self.seed
        return 1+.055*np.sin(a*3+k)+.039*np.sin(a*7+k*.73)+.031*np.cos(a*11+k)+.017*np.sin(a*23+k*.77)
    def surface(self,r,a):
        return self.top-19*r**2.2+1.55*r*np.sin(a*4.0+self.seed)+1.05*np.sin(8*r+a*2)*r
    def at(self,x,y):
        dx=(x-self.x)/self.rx; dy=(y-self.y)/self.ry; a=math.atan2(dy,dx);r=math.hypot(dx,dy)/self.rim(a)
        return self.surface(r,a)
    def point(self,r,a):
        return self.x+self.rx*self.rim(a)*r*np.cos(a),self.y+self.ry*self.rim(a)*r*np.sin(a),self.surface(r,a)
    def build(self,m):
        n=190; a=np.arange(n+1)*TAU/n
        rings=[]; sides=[]
        for r in np.linspace(.001,1,24):
            x,y,z=self.point(r,a); rings.append(np.stack([x,y,z],-1))
        pts=np.asarray(rings)
        def faces_for(rows):
            idx=np.arange(rows*(n+1)).reshape(rows,n+1)[:-1,:-1].ravel();L=n+1
            return np.vstack([np.stack([idx,idx+L,idx+1],1),np.stack([idx+L,idx+L+1,idx+1],1)])
        m.triangles(pts.reshape(-1,3),faces_for(len(rings)),EARTH)
        crest=self.surface(1,a)
        for j in range(42):
            t=j/41
            # Persistent faults run vertically, smaller ledges shear across them.
            corr=noise(np.cos(a)*24+1.6*t,np.sin(a)*24+t,self.seed)-.5
            r=1+t*.20+np.sin(t*37+np.sin(a*8)*1.4)*.017+corr*.09*min(1,t*9)
            r+=.022*np.sin(a*29+1.3*t)*min(1,t*6)
            x,y,_=self.point(r,a)
            z=crest+(-68-crest)*t+np.sin(a*13+3*t)*2.4*math.sin(t*math.pi)
            sides.append(np.stack([x,y,z],-1))
        pts=V(sides); faces=faces_for(len(sides))
        m.triangles(pts.reshape(-1,3),faces,ROCK)

def fir(seed):
    rr=random.Random(seed);m=Workshop()
    m.shaft(0,0,0,.15,.055,4.7,5,WOOD)
    p=[];f=[]
    for i in range(12):
        z=.54+i*.33; radius=(1-i/13)**.79*1.32
        for j in range(7):
            a=j*TAU/7+i*1.41+rr.uniform(-.21,.21); e=radius*rr.uniform(.75,1.18);u=len(p)
            p.extend([(0,0,z+1.2),(math.cos(a-.42)*e*.76,math.sin(a-.42)*e*.76,z+.17),(math.cos(a)*e,math.sin(a)*e,z-.11),(math.cos(a+.42)*e*.8,math.sin(a+.42)*e*.8,z+.08),(math.cos(a)*e*.59,math.sin(a)*e*.59,z+.48)])
            f.extend([(u,u+1,u+4),(u+1,u+2,u+4),(u+2,u+3,u+4),(u+3,u,u+4)])
    m.triangles(p,f,PINE,(rr.uniform(.8,1.1),rr.uniform(.9,1.18),.92));return m.region()

def shrub(seed):
    rr=random.Random(seed);m=Workshop()
    for i in range(4):
        x,y=rr.uniform(-.55,.55),rr.uniform(-.52,.52);h=rr.uniform(.65,1.35)
        m.shaft(x,y,.2,.18,.63,h*.60,6,OCHRE)
        m.shaft(x,y,.2+h*.60,.63,.14,h*.38,6,OCHRE)
    return m.region()

def terrace_wall(m,mesa,r,start,stop,drop):
    for a,b in zip(np.linspace(start,stop,50)[:-1],np.linspace(start,stop,50)[1:]):
        p=V(mesa.point(r,a));q=V(mesa.point(r,b));mid=(p+q)/2;angle=math.atan2(q[1]-p[1],q[0]-p[0]);w=np.linalg.norm((q-p)[:2])
        with m.place(*mid,angle=angle):
            m.box(0,0,-drop,w+.12,1.55,drop+.65)
            m.box(0,0,.32,w+.17,1.80,.28,TRIM)
            m.box(w*.28,0,.65,w*.40,1.4,.82)

def waterfall(m,mesa,a,width,seed):
    x,y,z=mesa.point(.991,a);rr=random.Random(seed)
    drift=np.array([math.cos(a),math.sin(a)]); side=np.array([-drift[1],drift[0]])
    pts=[];uv=[];faces=[];cols=21;rows=41
    for j in range(rows):
        t=j/(rows-1)
        for i in range(cols):
            u=i/(cols-1);q=np.array([x,y])+drift*(1.1+7.9*(1-math.exp(-t*6.4)))+side*((u-.5)*width*(1+1.54*t)+.52*math.sin(t*6+seed))
            q+=drift*(.7*math.sin(u*15.6+t*4)+.13*math.sin(t*25+u*9))
            pts.append((*q,z-1-(z+55)*t**1.55));uv.append((u,t))
        if j:
            for i in range(cols-1):
                k=j*cols+i;faces.extend([(k-cols,k,k+1),(k-cols,k+1,k+1-cols)])
    m.triangles(pts,faces,FALL,(1,1,1),uv)
    return [float(x+drift[0]*9),float(y+drift[1]*9),-51,width]

def build(dem):
    m=Workshop(); rr=random.Random(1890);fires=[];spray=[]
    from .relief import build_ranges
    build_ranges(m,terrain_grid,dem)
    cit= Mesa(0,128,57,57,63,15);east=Mesa(74,110,36,52,44,8)
    west=Mesa(-141,125,40,71,55,22);south=Mesa(-14,-63,25,30,34,83)
    anchors=[cit,east,west,south,Mesa(-115,-14,26,58,39,66),Mesa(141,35,47,64,56,41),Mesa(-87,204,43,48,64,19),Mesa(88,212,66,59,68,23),Mesa(-156,-124,77,85,64,63),Mesa(120,-108,54,74,62,52),Mesa(-92,-204,65,48,67,53)]
    for a in anchors:a.build(m)
    trees=[fir(17+i) for i in range(6)];brush=[shrub(19+i) for i in range(4)];houses=[house(i+87) for i in range(15)]
    for idx,isle in enumerate(anchors):
        for j in range(100 if idx!=3 else 24):
            rad=math.sqrt(rr.random()); ang=rr.uniform(0,TAU)
            if idx<=1 and rad<.87:continue
            x,y,z=isle.point(rad,ang)
            if idx==3 and abs(x)<9:continue
            sc=rr.uniform(.47,1.52)
            with m.place(x,y,z-.35,rr.uniform(0,6),sc):m.stamp(rr.choice(trees if rr.random()<.64 else brush))
    for r,st,en,drop in [(1.0,3.13,6.13,8),(.77,3.23,6.14,8),(.50,3.35,6.1,6)]:
        terrace_wall(m,cit,r,st,en,drop)
    terrace_wall(m,east,.97,2.8,6.4,8)
    with m.place(-1.8,134,cit.at(0,129)-1.6,angle=-.36,scale=.93):
        m.box(0,0,-8,57,35,9,STONE);cornice(m,0,0,.4,57,35,1.7)
        m.box(0,0,.8,54,33,4.25)
        for j in range(15):
            x=-25.2+j*3.6
            m.rectfront(x,-16.52,1.6,3.4,3.25,ARCADE)
            m.box(x-1.7,-16.85,.3,.44,1.15,5.15,TRIM)
            finial(m,x-1.7,-16.9,5.1,2.90)
        cornice(m,0,0,4.86,54,33,1.3)
        with m.place(z=5.38):abbey(m)
    for idx,isle in [(0,cit),(1,east),(2,west),(6,anchors[6]),(7,anchors[7])]:
        for ring,(rad,num) in enumerate([(.9,28),(.69,23),(.45,13),(.23,6)]):
            if idx==0 and rad<.6:continue
            for j in range(num):
                a=(j+ring*.45+rr.uniform(-.15,.15))*TAU/num;x,y,z=isle.point(rad+rr.uniform(-.018,.018),a)
                if idx==0 and (abs(x)<28 and abs(y-129)<21):continue
                if idx>1 and rr.random()<.33:continue
                sc=rr.uniform(.67,1.15)
                with m.place(x,y,z-.55,angle=a+math.pi/2+rr.uniform(-.16,.16),scale=sc):
                    m.stamp(rr.choice(houses),(rr.uniform(.86,1.04),rr.uniform(.89,1.01),rr.uniform(.85,.99)))
                if idx==1 and (j+ring*7)%5==0 and y<125:
                    fires.append([float(x),float(y),float(z+4.0*sc),rr.uniform(.8,1.42)])
        if idx in [1,2,6,7]:
            x,y=isle.x,isle.y;z=isle.at(x,y)-1
            with m.place(x,y,z,angle=.2*idx,scale=.68 if idx>1 else .76):
                m.box(0,0,0,15,8,7);m.roof(0,0,7,16,9,5.7,.04)
                with m.place(-4,0,5):lantern(m,3.1,24+2*idx)
    for x,y,scale in [(-34,108,.75),(27,99,.66),(-17,90,.55),(42,142,.81),(-32,154,.70)]:
        with m.place(x,y,cit.at(x,y)-.4,scale=scale):
            m.box(0,0,0,9,7,8);m.roof(0,0,8,9.8,7.8,4.7,.03)
            with m.place(-2.7,0,6):lantern(m,2.9,25)
    with m.place(-84,119,0,angle=.055):viaduct(m,111,5,46.8,6.3,108)
    with m.place(42.5,112,0,angle=-.29):viaduct(m,45,3,40,4.8,84,False)
    for ang,width in [(-2.42,3.6),(-2.54,1.45),(-1.78,2.8),(-.86,2.8),(-.81,1.2)]:
        spray.append(waterfall(m,cit,ang,width,round(width*10)))
    spray.append(waterfall(m,west,-.68,3.7,31))
    # Approach follows a separate narrow tongue of stone, open air to either side.
    with m.place(0,-41.8,0,angle=math.pi/2):viaduct(m,79.8,6,36,11.8,99,False)
    with m.place(0,-25.5,36):
        gate(m)
        # Cantilevered gatehouse wings bear on two full-height battered piers.
        for side in [-1,1]:
            x=side*7.45
            m.shaft(x,0,-93,5.0,3.5,78,8,STONE,phase=math.pi/8)
            m.shaft(x,0,-15,3.5,4.6,13.1,8,STONE,phase=math.pi/8)
            m.box(x,0,-2.0,7.5,6.75,2.08,STONE)
            cornice(m,x,0,-.9,7.45,6.73,.96)
            for v in [-1,1]:
                m.box(x,v*2.8,-64,1.19,.73,62,TRIM)
            m.rectfront(x,-3.46,-8.2,3.4,5.7,LANCET)
    for x,y,sc in [(-11.5,-52,1.04),(12.8,-39,.76),(-18,-74,.78),(17.5,-76,.83)]:
        base=25 if y<-45 else 20
        with m.place(x,y,base,scale=sc):
            m.shaft(0,0,-58,6.7,5.3,60,8,STONE)
            lantern(m,4.3,35 if x<0 else 32)
    # Terrace cants left beyond the bridge; the standing surface is clear.
    with m.place(-3.75,-4.2,0):
        m.shaft(0,0,-44,2.7,8.1,74,10,STONE)
        m.shaft(0,0,30,8.1,10.25,5.7,10,TRIM)
        m.shaft(0,0,35.7,10.43,10.43,.43,10,PAVING)
        for j in range(11):
            a=.02+j*math.pi/10
            p=(10.14*math.cos(a),10.14*math.sin(a),36.14)
            if j not in [3,4,5]:m.shaft(*p,.52,.48,1.1,6,TRIM)
            if j in [7,8,9]:
                b=a+math.pi/10;m.bar((p[0],p[1],37.17),(10.14*math.cos(b),10.14*math.sin(b),37.17),.23,TRIM,5)
    for j in range(68):
        y=rr.uniform(-81,-8);x=rr.choice([-1,1])*rr.uniform(3.8,5.3)
        with m.place(x,y,36.01,angle=rr.uniform(-.8,.8)):
            m.box(0,0,0,rr.uniform(.13,.9),rr.uniform(.12,.43),rr.uniform(.07,.38),ROCK)
    fires.extend([[-7.8,-26.8,36.9,.57],[6.1,-23.2,36.3,.47],[-11.4,-57.9,35.6,.91],[14.6,-41.0,32,.68]])
    from .dressing import dress
    dress(m,anchors,trees,brush,fires)
    from .planting import planting
    planting(m,anchors)
    m.quad((-900,-510,-52),(900,-510,-52),(900,1000,-52),(-900,1000,-52),WATER)
    b=m.region();f=np.array(fires,np.float32);s=np.array(spray,np.float32)
    # The southern watch lies on a higher spur. Build the transition in the bare gorge.
    def geography(vertices):
        y=vertices[:,1].copy();q=np.clip((y-18.)/40.,0.,1.);q=q*q*(3.-2.*q)
        lift=np.clip((vertices[:,2]+52.)/33.,0.,1.)
        vertices[:,2]+=18.*(1.-q)*lift
        vertices[:,1]+=28.*q
    geography(b);geography(f);geography(s)
    return b,f,s
