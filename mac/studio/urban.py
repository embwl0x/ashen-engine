"""One still mesh for the streets and buildings. Only the traffic changes from pose to pose."""
from functools import lru_cache
import numpy as np
from ashen_core import Mesh

from .sculpt import Figure, pigment, triangle_count
from .swarm import Swarm, turns
from .world import settle

ROAD, WALK, SHOP, BRICK, STONE, GLASS, TRIM, ROOF, LAMP, SIGN, AWNING, SIGNAL, TREE = range(13)
SLATE, IRON, LIGHT = "#424750", "#34343a", "#ffdfae"


def ring(n, radius, angle=0, square=0):
    a = np.arange(n)*2*np.pi/n
    r = radius/np.maximum(abs(np.cos(a)),abs(np.sin(a)))**square
    return np.column_stack((np.cos(a+angle)*r,np.sin(a+angle)*r))


def rect(w,d):
    return np.array([[w,-d],[w,d],[-w,d],[-w,-d]])*.5


class Blocks:
    def __init__(self):
        self.boxes, self.faces, self.dice = [], [], .5

    def box(self, kind, paint, x,y,w,d,lo,hi):
        self.boxes.append((x,y,w,d,lo,hi,*pigment(paint),self.dice,kind))

    def loft(self, kind, paint, x,y,a,b,lo,hi):
        # The same outline, turned or cut back at the next floor. Close the roof.
        bottom, top = (np.column_stack((p+[x,y], np.broadcast_to(z,len(p)))) for p,z in ((a,lo),(b,hi)))
        self.faces.append((np.stack((bottom,np.roll(bottom,-1,0),np.roll(top,-1,0),top),1),kind,paint,self.dice))
        mid = np.broadcast_to(top.mean(0),top.shape)
        lid = (TREE,paint) if kind==TREE else (ROOF,SLATE)
        self.faces.append((np.stack((top,np.roll(top,-1,0),mid,mid),1),*lid,self.dice))

    def mesh(self, weather):
        # Each face shares four corners. Finish carries the building's seed, the part and the weather.
        x,y,w,d,lo,hi,*look = np.array(self.boxes,"f4").T
        xy = rect(2,2)[None]*np.stack((w,d),1)[:,None]*.5+np.stack((x,y),1)[:,None]
        v = np.concatenate([np.concatenate((xy,np.broadcast_to(z[:,None,None],(*xy.shape[:2],1))),2) for z in (lo,hi)],1)
        q = [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]]
        faces = [v[:,q].reshape(-1,4,3)]
        looks = [np.repeat(np.stack(look,1),6,0)]
        for p,kind,paint,dice in self.faces:
            faces.append(p)
            looks.append(np.broadcast_to([*pigment(paint),dice,kind],(len(p),5)))
        p, look = np.concatenate(faces).astype("f4"), np.concatenate(looks).astype("f4")
        normal = np.cross(p[:,1]-p[:,0],p[:,3]-p[:,0])
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
        finish = np.column_stack((look[:,:4],look[:,4]*0,(look[:,4]+16*weather)/128))
        ids = np.arange(len(p),dtype="u4")[:,None]*4+[0,1,2,0,2,3]
        ids = ids.reshape(-1,3)[np.column_stack((np.ones(len(p),bool),np.any(p[:,2]!=p[:,3],1))).ravel()]
        # Give every wall a whole number of bays, even as its outline twists between floors.
        finish = np.repeat(finish[:,None,:],4,1)
        walls = (look[:,4]>=SHOP)&(look[:,4]<=GLASS)&(abs(normal[:,2])<.6)
        width = np.linalg.norm(p[walls,1]-p[walls,0],axis=1)
        bays = np.maximum(1,np.round(width/np.choose(look[walls,4].astype(int)-SHOP,[3,2.75,2.2,2.15])))
        finish[walls,:,4] = bays[:,None]*np.array([0,1,1,0])/1024
        mesh = settle(Figure(p.reshape(-1,3),np.repeat(normal,4,0),finish.reshape(-1,6),ids.astype("u4").ravel()))
        mesh.surface.flags.writeable = mesh.corners.flags.writeable = False
        mesh.alive = 20
        return mesh


def building(b,r,x,y,w,d,h):
    """Row houses, courtyard blocks and offices below the skyline. Only tall, slender towers get a crown."""
    box, loft = b.box, b.loft
    b.dice = r.uniform(.31,.91)
    stone = r.choice(["#d4bfa1","#ab9481","#c2bcb1","#917765","#dfd1b9"])
    brick = r.choice(["#965846","#77453a","#a47857","#684643","#965c45","#b69b7a"])
    glass = r.choice(["#435966","#283745","#364955","#62574f","#33414a"])
    metal = r.choice(["#a39c92","#525c63","#776e64","#b6bdbe"])
    def band(z,a=w,c=d,thick=.56):
        box(TRIM,stone,x,y,a+.64,c+.64,z-thick,z)
    def plant(z,a,c,offset=0):
        for e in (-1,1):
            box(ROOF,IRON,x+e*(a/2-.15),y+offset,.26,c,z,z+.55)
            box(ROOF,IRON,x,y+offset+e*(c/2-.15),a,.26,z,z+.55)
        for _ in range(3):
            u,v = x+r.uniform(-.32,.32)*a,y+offset+r.uniform(-.31,.31)*c
            w,d,top = a*r.uniform(.13,.29),c*r.uniform(.15,.31),z+r.uniform(.8,3.4)
            box(ROOF,SLATE,u,v,w,d,z,top)
            box(TRIM,metal,u,v,w+.2,d+.2,top-.21,top+.05)
            box(ROOF,IRON,u,v,w*.7,d*.7,top,top+.16)
    def piers(a,c,lo,hi,pitch):
        for e in (-1,1):
            for t in np.linspace(-.48,.48,max(3,round(a/pitch)+1)):
                box(TRIM,stone,x+t*a,y+e*c/2,.72,.88,lo,hi)
            for t in np.linspace(-.48,.48,max(3,round(c/pitch)+1)):
                box(TRIM,stone,x+e*a/2,y+t*c,.88,.72,lo,hi)
    if h<21:
        # Terraces have separate party walls, cornices, chimneys and mansards.
        n = max(1,round(w/9))
        for i in range(n):
            a, u, z = w/n-.08, x+(i+.5-n/2)*w/n, h*r.uniform(.68,.87)
            b.dice = r.uniform(.31,.91)
            box(BRICK,r.choice([brick,stone,"#834e3c"]),u,y,a,d,5,z)
            box(TRIM,stone,u,y,a,d+.62,z-.53,z)
            loft(ROOF,SLATE,u,y,rect(a,d),rect(a*.94,d*r.uniform(.4,.88)),z,z+2.4)
            box(TRIM,brick,u+a*.4,y+2,1,1.8,z,z+3.6)
        return
    slim = h/max(w,d)
    if h<43 or slim<1.12:
        if r.random()<.5:
            top = h-5
            box(STONE,stone,x,y,w,d,5,top)
            piers(w,d,5,top,8)
            band(top-3,thick=.32)
            band(top,thick=.9)
            loft(ROOF,SLATE,x,y,rect(w,d),rect(w-4,d-4),top,h)
            for e in (-1,1):
                for t in (-.31,0,.31):
                    box(TRIM,stone,x+w*t,y+e*(d/2-.8),2.5,2,top,top+2.8)
                    box(SIGN,LIGHT,x+w*t,y+e*(d/2+.22),1.55,.12,top+.3,top+2.35)
        else:
            for e in (-1,1):
                z = h if e<0 else h*r.uniform(.68,.97)
                box(BRICK,brick,x,y+e*d*.3,w,d*.4,5,z)
                box(TRIM,stone,x,y+e*d*.3,w+.6,d*.4+.6,z-.65,z)
                plant(z,w,d*.4,e*d*.3)
                for zz in np.arange(9,z-1,3.7):
                    box(ROOF,IRON,x+e*w*.21,y+e*d*.51,5,1.4,zz,zz+.23)
            box(BRICK,brick,x,y,w*.72,d*.21,5,h*.88)
            if r.random()<.48:
                tank = ring(10,1.9)
                u,v = x-w*.28,y-d*.29
                box(ROOF,IRON,u,v,2,2,h,h+2)
                loft(TRIM,"#81583c",u,v,tank,tank,h+2,h+6)
                loft(ROOF,SLATE,u,v,tank,tank*.05,h+6,h+7)
        return
    style = r.choice(["slab","stack","round","wedge"] if h<72 or slim<1.9 else
                     ["deco","deco","gothic","slab","stack","round","twist","wedge","braced","taper"])
    if style in ("deco","gothic"):
        top = h*(.89 if style=="deco" else .79)
        lo = 5
        for z,f in ((.3*top,1),(.71*top,.81),(top,.62)):
            a,c = w*f,d*f
            box(STONE,stone,x,y,a,c,lo,z)
            piers(a,c,lo,z+.9,4.5)
            band(z,a,c,1)
            lo = z
        if style=="deco":
            for f in (.49,.36,.21):
                box(TRIM,stone,x,y,w*f,d*f,lo,lo+h*.018)
                lo += h*.018
                box(SIGN,LIGHT,x,y,w*f*.93,d*f*.93,lo,lo+h*.006)
                lo += h*.006
            box(TRIM,metal,x,y,.72,.72,lo,h)
            box(LAMP,"#ff3822",x,y,.55,.55,h,h+.7)
        else:
            loft(ROOF,"#44716a",x,y,rect(a,c),rect(.7,.7),lo,h)
            for i in (-1,1):
                for j in (-1,1):
                    loft(TRIM,stone,x+i*a*.44,y+j*c*.44,rect(3,3),rect(.3,.3),lo,lo+h*.085)
    elif style in ("twist","round","taper"):
        def outline(t):
            if style=="taper":
                return ring(8,.48-.21*t,0,1-t)*[w,d]
            return ring(16,.46-.06*t,t*1.5,.54)*[w,d] if style=="twist" else ring(20,.47)*[w,d*.92]
        steps = 12 if style=="twist" else 4
        for i in range(steps):
            a,c = outline(i/steps),outline((i+1)/steps)
            z = 5+(.95*h-5)*(i+1)/steps
            loft(GLASS,glass,x,y,a,c,5+(.95*h-5)*i/steps,z)
            loft(TRIM,metal,x,y,c*1.025,c*1.025,z-.58,z+.05)
        loft(SIGN,LIGHT,x,y,c*.89,c*.89,z,z+.8)
        loft(ROOF,metal,x,y,c*.8,c*.74,z+.8,h)
    elif style=="stack":
        lo = 5
        for z in np.linspace(5,h,max(4,round(h/16)))[1:]:
            u,v = x+w*r.uniform(-.09,.09),y+d*r.uniform(-.09,.09)
            box(GLASS,glass,u,v,w*.8,d*.8,lo,z)
            for zz in np.arange(lo,z,4):
                box(TRIM,stone,u,v,w*.8+1.6,d*.8+1.6,zz,zz+.44)
            lo = z
        plant(h,w,d)
    elif style=="braced":
        loft(GLASS,glass,x,y,rect(w,d),rect(.68*w,.68*d),5,h)
        for a,c,flip in ((w,d,False),(d,w,True)):
            for e in (-1,1):
                for i in range(3):
                    for sign in (-1,1):
                        def end(t,s):
                            f = 1-.32*t
                            u,v = s*a*.48*f,e*(c*.5*f+.24)
                            return rect(.95,.95)+([v,u] if flip else [u,v])
                        loft(TRIM,metal,x,y,end(i/3,sign),end((i+1)/3,-sign),5+(h-5)*i/3,5+(h-5)*(i+1)/3)
    elif style=="wedge":
        loft(GLASS,glass,x,y,rect(w,d),rect(w,d),5,h*np.array([.81,.81,1,1]))
        for z in np.arange(9,h*.8,4):
            box(TRIM,metal,x,y,w+.52,d+.52,z,z+.55)
    else:
        d *= .73
        box(GLASS,glass,x,y,w,d,5,h-4)
        for e in (-1,1):
            for t in np.linspace(-.49,.49,round(w/2)):
                box(TRIM,metal,x+w*t,y+e*d/2,.25,.68,5,h-3.4)
        for z in (.46*h,h-5):
            box(ROOF,IRON,x,y,w+.6,d+.6,z-1.4,z)
        box(TRIM,metal,x,y,w*.62,d*.63,h-4,h)
        plant(h,w*.62,d*.63)


def block(b,r,x,y,pitch,h,empty):
    box = b.box
    side = pitch-16
    b.dice = pitch/128
    box(WALK,"#888481",x,y,side,side,-.1,.16)
    # Lamps at thirds of each block, with a signal just beyond each crossing.
    for e in (-1,1):
        for flip in (False,True):
            def put(kind,color,u,v,w,d,lo,hi):
                u,v,w,d = (v,u,d,w) if flip else (u,v,w,d)
                box(kind,color,x+u,y+v,w,d,lo,hi)
            for u in (-pitch/6,pitch/6):
                v = e*(side/2-.69)
                put(TRIM,IRON,u,v,.17,.17,.16,6.6)
                put(TRIM,IRON,u,v,.37,.37,.16,.98)
                put(TRIM,IRON,u,v+e, .15,2.22,6.5,6.68)
                put(LAMP,LIGHT,u,v+2*e,.58,1.14,6.26,6.54)
            # Irregular crowns between lamp posts. Keep the walking strip clear.
            if r.random()<.85:
                u,v = r.uniform(-3,3),e*(side/2-1.35)
                put(TRIM,IRON,u,v,1.4,1.4,.16,.32)
                put(TRIM,"#543b31",u,v,.29,.29,.32,4.7)
                tx,ty = (x+v,y+u) if flip else (x+u,y+v)
                for k in range(5):
                    a = ring(6,r.uniform(1.18,1.74),k)*r.uniform(.7,1.23,(6,1))
                    u0,v0 = tx+r.uniform(-1,1),ty+r.uniform(-1,1)
                    z = r.uniform(4.24,6.18)
                    green = r.choice(["#475431","#65743a","#394929"])
                    rim = z+.55*np.sin(7*a[:,0])
                    b.loft(TREE,green,u0,v0,a*.22,a,z-1.39,rim)
                    b.loft(TREE,green,u0,v0,a,a*.24,rim,z+1.63)
                    b.loft(TRIM,"#493931",tx,ty,rect(.14,.14),rect(.08,.08)+[u0-tx,v0-ty],2.4,z-.92)
            u,v = e*(side/2-1),e*(side/2-1.6) if not flip else -e*(side/2-1.6)
            put(TRIM,IRON,u,v,.16,.16,.16,5.8)
            b.dice = pitch/128
            arm = -13*e if flip else 13*e
            put(SIGNAL,"#24232a",u,v+arm,.29,.49,4.26,5.85)
            put(TRIM,IRON,u,v+arm/2,.15,13.3,5.7,5.83)
    if empty:
        return
    width = side-9
    n = 1 if h>78 and width<55 else 2
    for i in range(n):
        for j in range(n):
            u,v = x+width*((i+.5)/n-.5),y+width*((j+.5)/n-.5)
            a = width/n
            b.dice = r.uniform(.35,.92)
            box(SHOP,r.choice(["#795a45","#a19787","#665751","#555660"]),u,v,a-.12,a-.12,.16,4.84)
            box(TRIM,IRON,u,v,a+.08,a+.08,4.84,5)
            z = max(11,h*(1 if i==j==0 else r.uniform(.38,1.04)))
            building(b,r,u,v,a-r.uniform(.6,2),a-r.uniform(.6,2),z)
    for e in (-1,1):
        for flip in (False,True):
            for u in np.arange(-width/2+3,width/2-2,6):
                if r.random()<.56:
                    v = e*(width/2+.8)
                    paint = r.choice(["#7b2022","#175450","#292f42","#dfa349","#e9d7b6"])
                    for off,d,z in ((0,1.85,3.42),(.86,.12,3.04)):
                        a,c = (v+e*off,u) if flip else (u,v+e*off)
                        box(AWNING,paint,x+a,y+c,*((d,5.72) if flip else (5.72,d)),z,3.56)


def vehicle(stations,radius,axles):
    # Slices from the boot to the bonnet, then four tyres.
    rings = []
    for y,w,belt,top in stations:
        rings.append([(x*w,y,z) for x,z in ((-.91,.23),(-1,.39),(-1,belt-.12),(-.92,belt),(-.71,top),
                                             (.71,top),(.92,belt),(1,belt-.12),(1,.39),(.91,.23))])
    faces = []
    def join(a,b):
        for i in range(len(a)):
            faces.extend((a[i-1],a[i],b[i],a[i-1],b[i],b[i-1]))
    for a,b in zip(rings,rings[1:]):
        join(a,b)
    for a in (rings[0][::-1],rings[-1]):
        for i in range(2,len(a)):
            faces.extend((a[0],a[i-1],a[i]))
    for e in (-1,1):
        for y in axles:
            a = [(e*(max(s[1] for s in stations)+.016),y+u,z+radius) for u,z in ring(8,radius)]
            if e<0:
                a.reverse()
            join(np.asarray(a)-[.21*e,0,0],a)
            for i in range(2,len(a)):
                faces.extend((a[0],a[i-1],a[i]))
    p = np.asarray(faces,"f4")
    normal = np.cross(p[1::3]-p[::3],p[2::3]-p[::3])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
    return settle(Mesh(p,np.repeat(normal,3,0)))


CARS = (vehicle([(-2.35,.78,.71,.74),(-2.19,.88,.85,.88),(-1.56,.95,.93,.96),(-.85,.91,.94,1.40),(.15,.91,.93,1.44),
                 (1.05,.91,.9,.93),(1.92,.89,.78,.82),(2.32,.78,.67,.7)],.34,(-1.42,1.42)),
        vehicle([(-2.4,.88,.95,1.48),(-1,.99,1.02,1.74),(.45,.96,1,1.70),(1.15,.96,.99,1.04),
                 (2.42,.84,.74,.78)],.38,(-1.48,1.48)),
        vehicle([(-6,1.19,1.2,2.95),(-5.75,1.3,1.2,3.1),(5.75,1.26,1.2,3.1),(6,1.19,1.1,2.9)],.5,(-3.7,3.6)))


_quad = np.float32([[-2,-10,0],[2,-10,0],[2,16,0],[-2,-10,0],[2,16,0],[-2,16,0]])
POOL = settle(Mesh(_quad,np.tile(np.float32([0,0,1]),(6,1))))


def lanes(r,roads,pitch,density):
    # All crossings are a block apart. A car has cleared the last lane (5.7 m)
    # plus half a bus width and its own nose before the other stream arrives.
    rows = []
    span = pitch/4-10
    for east in (False,True):
        for road in roads:
            for way in (-1,1):
                for lane in (1.9,5.7):
                    for cell in roads[:-1]:
                        if r.random()>=min(.98,.69*density):
                            continue
                        bus = lane>4 and r.random()<.12
                        count = 1 if bus else min(int(2*span/7)+1,1+int(r.random()<.6*density)+int(r.random()<.17*density))
                        offsets = (0,) if bus else np.arange(count)*7+r.uniform(-span,span-7*(count-1))
                        for offset in offsets:
                            kind = 2 if bus else int(r.random()<.32)
                            rows.append((kind,east,way,road+lane*way*(-1 if east else 1),cell+offset+east*pitch/2))
    if not rows:
        return ()
    kind, east, way, fixed, start = np.array(rows).T
    colors = np.array([pigment(c) for c in ("#171820","#f7f5ed","#a2abb6","#575864","#14264d","#a41e19","#ffb52e","#1c4743")])
    paint = colors[r.choice(len(colors),len(rows),p=[.17,.23,.17,.12,.08,.09,.11,.03])]
    turn = turns([0,0,1],(1-way-east)*np.pi/2)
    return [(car,east[i],way[i],fixed[i],start[i],paint[i],turn[i]) for car in range(3) if len(i:=np.flatnonzero(kind==car))]


@lru_cache(maxsize=3)
def city(size=720,height=190,seed=0,traffic=1,wet=False,snow=False,square=False):
    if not (144<=size<=1000 and 12<=height<=500 and 0<=traffic<=2):
        raise ValueError("Use city size 144 to 1000, height 12 to 500 and traffic 0 to 2")
    r = np.random.default_rng(seed)
    if square and size<196:
        raise ValueError("Use size 196 or more to leave the middle block free")
    n = min(range(2+int(square),min(12,int((size-16)/60))+1,2),key=lambda k:abs((size-16)/k-72))
    pitch = (size-16)/n
    roads = (np.arange(n+1)-n*.5)*pitch
    b = Blocks()
    b.dice = pitch/128
    b.box(ROAD,"#36383d",0,0,size,size,-.3,0)
    blocks = roads[:-1]+pitch/2
    for x in blocks:
        for y in blocks:
            radius = np.hypot(x,y)/size
            h = height*r.uniform(.24,1.12)*np.exp(-6.1*radius**2)
            block(b,r,x,y,pitch,max(12,min(height,h)),square and abs(x)+abs(y)<1)
    mesh = b.mesh(int(wet or snow)+2*int(snow)+4*int(square))
    mesh.lanes = lanes(r,roads,pitch,traffic) if traffic else ()
    mesh.size, mesh.wet = size, wet or snow
    # Studio counts a swarm once against its geometry budget. The receipt counts every copy.
    mesh.cost = triangle_count(mesh)+sum(triangle_count(CARS[row[0]])+2 for row in mesh.lanes)
    return mesh


def drive(scene,host,t,name):
    mesh = host.mesh
    if scene.fog==.009:
        scene.fog = .0017
    if mesh.wet and scene.reflection_z is None:
        scene.reflection_z = float(host.position[2])
    loop = mesh.size-16
    for car,east,way,fixed,start,paint,turn in mesh.lanes:
        travel = start+way*t*10.5
        along = (travel+loop/2)%loop-loop/2
        at = np.column_stack((np.where(east,along,fixed),np.where(east,fixed,along),np.full(len(east),.015)))
        ids = np.arange(len(at))+len(at)*np.floor((travel+loop/2)/loop).astype(int)
        at, turn = at @ host.transform.T+host.position, host.transform @ turn
        cars = Swarm(CARS[car],at,turn,color=paint,
                     shadow=host.casts_shadow,traced=False,ids=ids,tag=host.material.tag,data=car)
        cars.records[:,30] = -20
        cars.owner, cars.known_as = name, f"{name}.cars{car}"
        scene.objects.append(cars)
        # Pools are light only. The reflected view already sees the headlamps.
        beam = Swarm(POOL,at,turn,light=True,ids=ids,
                     data=car,tag=host.material.tag)
        beam.records[:,30] = -20
        beam.owner, beam.known_as = name, f"{name}.lights{car}"
        scene.objects.append(beam)
