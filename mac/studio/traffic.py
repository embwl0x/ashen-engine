"""Moving vehicles and walkers on the same centre lines as the paving."""
from functools import lru_cache
import numpy as np
from ashen_core import Mesh
from .sculpt import norm, pigment
from .swarm import Swarm, turns
from .world import settle


def ring(n, radius, angle=0, square=0):
    a = np.arange(n)*2*np.pi/n
    r = radius/np.maximum(abs(np.cos(a)),abs(np.sin(a)))**square
    return np.column_stack((np.cos(a+angle)*r,np.sin(a+angle)*r))


def vehicle(stations,radius,axles,taxi=False,close=False):
    # Smooth around the shoulders and along the bonnet. Keep the ends and wheel faces sharp.
    rings = []
    for y,w,belt,top in stations:
        roof = .87 if radius>.4 else .74
        left = [(.86,.15),(.99,.265),(1,belt-.14),(.93,belt),
                (roof,top-.052),(.44,top+.028)]
        rings.append([(x*w,y,z) for x,z in left]+[(-x*w,y,z) for x,z in reversed(left)])
    points, normals, ids = [],[],[]
    def shell(p,tyre=False):
        p = np.asarray(p)
        n = norm(np.cross(np.gradient(p,axis=0),np.roll(p,-1,1)-np.roll(p,1,1)))
        width = len(p[0])
        for j,(a,side) in enumerate(zip(p,n)):
            k = len(points)
            points.extend(a)
            normals.extend(side)
            if j:
                for i in range(width):
                    u,v = k+i,k+(i+1)%width
                    ids.extend((u-width,u,v,u-width,v,v-width))
        for a in ((p[-1][::-1],) if tyre else (p[0],p[-1][::-1])):
            k = len(points)
            points.extend(a)
            normals.extend([norm(np.cross(a[1]-a[0],a[-1]-a[0]))]*len(a))
            for i in range(2,len(a)):
                ids.extend((k,k+i-1,k+i))
    if close:
        # Round the shoulders and bonnet while keeping the crease under the windows.
        for axis in (0,1):
            for _ in range(2):
                a = np.asarray(rings)
                b = np.roll(a,-1,axis)
                rings = np.stack((.82*a+.18*b,.18*a+.82*b),axis+1)
                rings = rings.reshape(-1,a.shape[1],3)[:-2] if not axis else rings.reshape(len(a),-1,3)
                if not axis:
                    rings = np.concatenate(([a[0]],rings,[a[-1]]))
    shell(rings)
    if taxi:
        shell([[(.32,y,1.42),(.26,y,1.63),(-.26,y,1.63),(-.32,y,1.42)] for y in (-.52,-.28)])
    body = len(ids)//3
    width = max(s[1] for s in stations)
    tyre = [(-.19,1),(.025,1)] if not close else [(-.2,.93),(-.17,1),(.016,1),(.04,.92),(.04,.655),(.048,.62),(.041,.58)]
    for e in (-1,1):
        for y in axles:
            shell([[(e*(width+x),y+u,z+radius) for u,z in ring(36 if close else 12,radius*f)[::-e]]
                   for x,f in tyre],True)
    if radius<.4:
        for e in (-1,1):
            shell([[(e*x,y,z) for x,z in ((.83,.92),(1.09,.96),(1.065,1.055),(.88,1.08))][::e]
                   for y in (.63,.80)])
    # Mesh takes triples even when the corners set the draw order.
    pad = -len(points)%3
    points.extend(points[:pad])
    normals.extend(normals[:pad])
    mesh = Mesh(points,normals)
    mesh.corners = np.asarray(ids,"u4")
    mesh.body,mesh.profile = body,(stations,radius,axles)
    return settle(mesh)


SEDAN = [(-2.35,.74,.73,.79),(-2.24,.88,.84,.9),(-1.68,.93,.94,1),(-1.03,.94,.95,1.36),
                 (-.68,.94,.95,1.45),(.26,.94,.92,1.43),(1.14,.94,.88,.95),
                 (2.04,.90,.78,.86),(2.23,.863,.71,.79),(2.31,.789,.68,.76),(2.34,.714,.67,.744)]
CARS = (vehicle(SEDAN,.34,(-1.45,1.45)),
        vehicle([(-2.4,.84,.95,1.24),(-2.23,.96,1.02,1.61),(-1.92,.98,1.04,1.73),
                 (.16,.98,1.01,1.74),(.45,.98,1,1.65),(1.19,.97,.95,1.04),
                 (2.12,.94,.88,.96),(2.37,.82,.75,.82)],.38,(-1.45,1.45)),
        vehicle([(-6,1.19,1.2,2.95),(-5.75,1.3,1.2,3.1),(5.75,1.29,1.2,3.1),(6,1.19,1.1,2.9)],.5,(-3.65,3.65)))
KINDS = {"car":0,"taxi":-1,"van":1,"bus":2}


@lru_cache(maxsize=4)
def motor(kind):
    if kind not in KINDS:
        raise ValueError("Choose car, taxi, van or bus")
    mesh = vehicle(*CARS[max(0,KINDS[kind])].profile,taxi=KINDS[kind]<0,close=True)
    mesh.alive = 20
    return mesh


def wheel(scene,i,kind,metres,path):
    # Traffic meshes point up the avenue (+Y). Tracks turn -Y towards the next point.
    one = scene.objects[i]
    car = one if hasattr(one,"records") else Swarm.of(one,np.eye(3)[None],np.zeros((1,3)))
    car.records[:,:24].reshape(-1,6,4)[:,:,:2] *= -1
    car.records[:,32:35] = KINDS[kind],metres,1
    car.traced = bool(getattr(scene,"daylight",0))
    car.known_as = getattr(one,"known_as",None)
    scene.objects[i] = car
    if not hasattr(scene,"drivers"):
        scene.drivers = []
    scene.drivers.append((car,path))
    return car


def beams(scene,kinds,at,turn):
    """The two bars of light of each car, white ahead and red behind. They are lamps of the street, so a dry road shows
    them, water does not, and whoever walks in front of a car is lit by it."""
    from .urban import dusk
    if not len(at) or not (night:=dusk(scene)): return
    long = np.where(np.asarray(kinds)==2,6.02,2.37)
    rows = np.zeros((len(at),2,4,4))
    for k,(sign,high,wide,color,aim,cone) in enumerate(((1,.64,.62,(26,22,16),(0,1,-.07),46),(-1,.8,.66,(1.5,.03,.01),(0,-1,-.6),150))):
        for j,e in enumerate((-1,1)):
            rows[:,k,j,:3] = at+(turn@np.stack((np.full(len(at),e*wide),sign*(long+.1),np.full(len(at),high)),1)[:,:,None])[:,:,0]
        rows[:,k,0,3] = .07
        rows[:,k,2] = [*(night*np.array(color)),0]
        rows[:,k,3,:3] = turn@norm(np.array(aim,float))
        rows[:,k,3,3] = np.cos(np.radians(cone)/2)
    scene.glows = [*getattr(scene,"glows",()),*rows.reshape(-1,4,4)]


def reserve(scene):
    if getattr(scene,"world",{}).get("years",0)<0: return
    solar = getattr(scene,"daylight",0)
    for car,_ in scene.drivers:
        rows = car.records[:,:12].reshape(-1,3,4)
        at = rows[:,:,3].copy()
        if solar:
            beams(scene,car.records[:,32],at,rows[:,:,:3])
            continue
        at[:,2] += .01
        beam = Swarm(POOL,at,rows[:,:,:3],light=True,data=car.records[:,32],tag=car.material.tag)
        beam.records[:,30] = -20
        beam.owner = "headlights"
        scene.objects.append(beam)
    # Keep the lane clear for the whole shot, including the approach to a turn.
    dark = set()
    for town in getattr(scene,"towns",{}).values():
        roads = [[],[]]
        for _,path in scene.drivers:
            p = (np.asarray(path)-town.origin) @ town.turn
            for axis in (0,1):
                a = p[:,axis]
                if len(a)>1:
                    a = a[:-1][abs(np.diff(a))<=abs(np.diff(p[:,1-axis]))]
                roads[axis].extend(a)
        for i,fixed,east,lit in town.traffic:
            keep = np.ones(len(fixed),bool)
            for axis,a in enumerate(roads):
                if a:
                    values = np.unique(fixed[east==axis])
                    held = values[(abs(values[:,None]-a)<2.45).any(1)]
                    keep &= (east!=axis)|~np.isin(fixed,held)
            if not keep.all():
                for j in (i,i+1)[:1 if solar else 2]:
                    scene.objects[j] = scene.objects[j].subset(keep)
                dark.update(lit+2*k+j for k in np.flatnonzero(~keep) for j in (0,1))
    if solar and dark: scene.glows = [row for k,row in enumerate(scene.glows) if k not in dark]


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


# Traffic rows describe both the vehicle and how it uses a street. Forward is +Y.
FLOW = dict(
    tram=dict(speed=7,gap=180,boxes=[["#34343a",0,0,2.16,11,.04,.57],["#a5251b",0,0,2.54,11.9,.54,1.42],
              ["#ffe9b5",0,0,2.49,11.8,1.42,3],["#424750",0,0,2.6,12,3,3.21],
              *[["pane",e*1.25,y,.06,1.1,1.48,2.77] for e in (-1,1) for y in np.arange(-5,6,1.24)],
              *[["pane",0,e*5.93,2.24,.05,1.48,2.61] for e in (-1,1)],
              *[["lamp",0,e*5.98,.28,.08,.73,.99] for e in (-1,1)]]),
    boat=dict(speed=2,gap=43,seats=[[0,-1,0,180]],hull=[[-.46,-2],[.46,-2],[.69,-1],[.56,1.4],[0,2.6],[-.56,1.4],[-.69,-1]],
              boxes=[["#855135",0,y,1.08,.29,.41,.48] for y in (-1,.1,.95)]),
    cart=dict(speed=1.5,gap=51,wheels=[[x,-.19,.59] for x in (-.79,.79)],
              boxes=[["#845634",0,0,1.39,2.1,.57,.69],["#31291e",0,-.19,1.82,.12,.53,.65],
                     *[["#865535",x,.95,.078,3.42,.52,.61] for x in (-.44,.44)],
                     *[[c,e*.65,0,.08,2.14,z,z+.131] for e in (-1,1) for z,c in zip([.69,.84,.99],["#90582c","#a56935","#a46a40"])],
                     *[["#623d21",e*.69,y,.076,.1,.55,1.22] for e in (-1,1) for y in (-.93,.91)],
                     *[["#976039",0,e*1.02,1.28,.08,z,z+.131] for e in (-1,1) for z in (.69,.84,.99)],
                     *[["#3c3630",x,-1.08,.061,.04,.56,1.13] for x in (-.51,.51)]]),
    bicycle=dict(speed=4,gap=38,seats=[[0,-.24,.065,180]],pedals=[0,.33,.16,4],who=dict(like="jacket",height=1.69,carry=[]),wheels=[[0,y,.35] for y in (-.57,.57)],
              tubes=[[[0,-.57,.35],[0,-.24,.82],[0,.39,.84],[0,0,.33],[0,-.57,.35]],
                     [[0,-.24,.82],[0,0,.33]],[[0,.57,.35],[0,.31,1.02],[0,.16,1.04]], [[-.22,.16,1.04],[.22,.16,1.04]]],
              boxes=[["#513121",0,-.24,.18,.26,.82,.88]]))


def routes(b,s,density):
    from .urban import Blocks, row, TRIM, PANE, LAMP, LIGHT, IRON
    if not density: return
    from .crowd import Crowd
    from scipy.spatial import cKDTree
    priority = []
    streams = s.get("flow",["tram"] if s.get("trams") else [])
    for value in streams if isinstance(streams,list) else [streams]:
        rule = row(FLOW,value)
        body = Blocks()
        for color,*box in rule.get("boxes",[]):
            body.box(*{"pane":(PANE,"#354249"),"lamp":(LAMP,LIGHT)}.get(color,(TRIM,color)),*box)
        for path in rule.get("tubes",[]): body.tube(TRIM,IRON,[(*p,.026) for p in path])
        if "hull" in rule:
            hull = np.array(rule["hull"])
            body.loft(TRIM,"#82412b",0,0,hull*.81,hull,-.22,.39)
            body.loft(TRIM,"#c69966",0,0,hull*1.04,hull*1.04,.39,.43)
        pieces = [(body.mesh(0),None)] if body.boxes or body.faces else []
        for x,y,r in rule.get("wheels",[]):
            if r<=0: raise ValueError("Give a wheel as [x,y,positive radius] in metres")
            hub,q = Blocks(),ring(32,r*.953)
            hub.tube(TRIM,IRON,[(0,*v,.047*r) for v in [*q,q[0]]])
            hub.tube(TRIM,IRON,[(-.12*r,0,0,.11*r),(.12*r,0,0,.11*r)])
            for a,c in zip(q[:16:2],q[16::2]): hub.tube(TRIM,IRON,[(0,*a,.026*r),(0,*c,.026*r)],4)
            pieces.append((hub.mesh(0),[x,y,r]))
        who = rule.get("who","street")
        if crank:=rule.get("pedals"):
            y,z,r,travel = crank
            if not rule.get("seats") or min(r,travel)<=0: raise ValueError("Give seats and pedals=[y,z,radius,metres per turn], with positive radius and travel")
            _,seat,h,*_ = rule["seats"][0]
            hub,keys = Blocks(),[]
            for e in (-1,1):
                hub.tube(TRIM,IRON,[(0,0,0,.022),(e*.08,0,0,.022),(e*.08,0,-e*r,.019),(e*.16,0,-e*r,.019)])
            pieces.append((hub.mesh(0),[0,y,z,travel/(2*np.pi)]))
            for a in np.linspace(0,2*np.pi,13):
                pose = {"body.1":[21,0,0],"head":[-16,0,0]}
                for side,e in (("left",1),("right",-1)):
                    pose[side+"_leg"] = dict(at=[e*12,100*(seat-y-e*r*np.sin(a))+9,100*(z-h+e*r*np.cos(a))+2])
                    pose[side+"_arm"] = dict(at=[e*18,-40,98],fingers=[0,-1,0])
                keys.append(dict(at=a*travel/(2*np.pi*max(.001,abs(rule.get("speed",3)))),pose=pose))
            who = dict(mix=[who],pose=keys)
        if not pieces: raise ValueError("Give flow boxes, tubes, wheels or a hull, or try cart")
        if rule.get("gap",50)<=0: raise ValueError("Use a positive gap between vehicles, such as 25 metres")
        paths = []
        for label,length,p,left in b.tracks:
            if rule.get("street",label)!=label: continue
            q = p.copy()
            q[:,:2] += left*rule.get("across",0)
            n = max(1,round(density*length[-1]/rule.get("gap",50)))
            speed = rule.get("speed",3)
            gap = length[-1]/n
            # In order of right of way. Predict when the next nose will reach each crossing.
            waits = []
            for road,tree,d,pace,space in priority:
                if road==label or not speed: continue
                distance,index = tree.query(q)
                near = np.flatnonzero(distance<1)
                for group in np.split(near,np.flatnonzero(np.diff(near)>1)+1):
                    if not len(group): continue
                    k = group[distance[group].argmin()]
                    waits.append((length[k],d[index[k]],pace,space))
            if speed: priority.append((label,cKDTree(q),length,speed,gap))
            paths.append((length,q,(np.arange(n)+.26)*gap,waits))
        if paths:
            riders = Crowd(dict(places=rule["seats"],who=who,do="sit")) if rule.get("seats") else None
            yield pieces,speed,paths,riders


@lru_cache(maxsize=6)
def walkers(mesh,density,seed,cold,wind):
    from .crowd import Crowd,road
    rng = np.random.default_rng(seed)
    long = [np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p in mesh.walks]
    paths = [(p,min(round(density*d/17),int(d/.9))) for p,d in zip(mesh.walks,long)]        # no more than have room to walk
    n = sum(c for p,c in paths)
    if not n: return
    item = dict(**mesh.walkers,count=n,seed=seed,path=[[0,0],[n*2,0]])
    if cold and "cast" not in item: item.setdefault("who","winter")
    people = Crowd(item,wind=wind)
    people.lanes = []
    first = 0
    for p,count in paths:
        if count:
            for ids,*lane in road(p,.7,count,rng): people.lanes.append((first+ids,*lane))
            first += count
    return people


def pavement(scene,host,t,name,seed,eye,fov):
    from .crowd import streets
    state = getattr(scene,"world",{})
    density = state.get("people",1)
    if getattr(scene,"still",False) or not density or not host.mesh.lines and not any(k=="posts" for k,_ in host.mesh.street): return
    make = walkers if host.mesh.lines else streets
    full = np.ceil(density)
    if people:=make(host.mesh,full,seed,state.get("temperature",20)<9,tuple(state.get("wind",(0,0)))):
        scene.objects.extend(people.draw(t,name,eye,host.transform[None],np.asarray(host.position)[None],None,
                                        host.casts_shadow,host.material.tag,True,fov,density=density/full))


def ride(scene,host,t,name,town,daylight):
    mesh = host.mesh
    for i,(pieces,speed,paths,riders) in enumerate(mesh.tracks):
        at,angle,pitch,ids = [],[],[],[]
        travel = []
        for length,q,start,waits in paths:
            along = (start+t*speed)%length[-1]
            for crossing,other,pace,gap in waits:
                to = (crossing-along)/speed
                period = gap/abs(pace)
                after = ((t+to)-(other-.26*gap)/pace+period/2)%period-period/2
                clear = min(period*.45,2.4/abs(speed)+2.4/abs(pace))
                delay = np.where(abs(after)<clear,clear-after,0)
                # Hold short of the crossing, then take up the lost time before the loop ends.
                room = (length[-1]-crossing if speed>0 else crossing)/abs(speed)
                wait = np.clip(min(4/abs(speed),room*.6)-to,0,delay)*np.clip((room+to)/max(.01,room*.65),0,1)
                along -= speed*wait
            travel.extend((along-start+length[-1]*np.floor((start+t*speed)/length[-1]))*np.sign(speed))
            a,p,c = np.array([np.interp([along-.4,along,along+.4],length,x) for x in q.T]).transpose(1,2,0)
            delta = (c-a)*(1 if speed>=0 else -1)
            at.extend(p)
            angle.extend(np.arctan2(-delta[:,0],delta[:,1]))
            pitch.extend(np.arctan2(delta[:,2],np.linalg.norm(delta[:,:2],axis=1)))
            ids.extend(np.floor((start+t*speed)/length[-1]))
        turn = turns([0,0,1],angle)@turns([1,0,0],pitch)
        at = np.array(at)@host.transform.T+host.position
        turn = host.transform@turn
        ids = np.arange(len(at))+len(at)*np.array(ids,int)
        if riders:
            for part in riders.draw(t,name,host.position,turn,at,None,host.casts_shadow,host.material.tag,True):
                part.known_as += f".riders{i}"
                scene.objects.append(part)
        for j,(body,axle) in enumerate(pieces):
            pos,rot = at,turn
            if axle:
                pos = at+turn@axle[:3]
                rot = turn@turns([1,0,0],-np.array(travel)/axle[-1])
            cars = Swarm(body,pos,rot,ids=ids,tag=host.material.tag,shadow=host.casts_shadow)
            cars.owner,cars.known_as = name,f"{name}.flow{i}.{j}"
            cars.records[:,30] = -20
            scene.objects.append(cars)
    loop = mesh.size-16
    lost = max(0,-getattr(scene,"world",{}).get("years",0))
    if lost and mesh.lanes:
        # The parked cars settle into the verge as the tyres go down.
        x,y = np.meshgrid(mesh.roads,mesh.roads[:-1]+mesh.pitch*.41)
        p = np.column_stack((x.ravel()+6.55,y.ravel(),np.full(x.size,-.14*min(1,lost/9))))
        wrecks = Swarm(CARS[0],p@host.transform.T+host.position,host.transform@turns([0,0,1],.13*np.sin(p[:,1])),
                       color="#6d6652",traced=daylight)
        wrecks.records[:,30] = -20
        wrecks.owner,wrecks.known_as = name,f"{name}.parked"
        scene.objects.append(wrecks)
    for car,east,way,fixed,start,paint,turn in mesh.lanes:
        density = getattr(scene,"world",{}).get("traffic",1)
        if not lost and density<1:
            keep = (np.arange(len(start))*.618034+.37)%1<density
            if not keep.any(): continue
            east,way,fixed,start,paint,turn = (a[keep] for a in (east,way,fixed,start,paint,turn))
        travel = start if lost else start+way*t*10.5
        along = (travel+loop/2)%loop-loop/2
        at = np.column_stack((np.where(east,along,fixed),np.where(east,fixed,along),np.full(len(east),.015)))
        ids = np.arange(len(at))+len(at)*np.floor((travel+loop/2)/loop).astype(int)
        if lost:
            at[:,2] -= .14*min(1,lost/9)
            turn = turn@turns([0,0,1],.17*np.sin(start))
        at, turn = at @ host.transform.T+host.position, host.transform @ turn
        cars = Swarm(CARS[car],at,turn,color=paint,
                     shadow=host.casts_shadow,traced=daylight,ids=ids,tag=host.material.tag,data=car)
        cars.records[:,30] = -20
        cars.records[:,35] = CARS[car].body
        cars.owner, cars.known_as = name, f"{name}.cars{car}"
        scene.objects.append(cars)
        if lost: continue
        town.traffic.append((len(scene.objects)-1,fixed,east,len(getattr(scene,"glows",()))))
        if daylight:
            beams(scene,np.full(len(at),car),at,turn)
            continue
        # Without the sky's own light there are no lamps in the street either. Lay their pools on the road.
        beam = Swarm(POOL,at,turn,light=True,ids=ids,
                     data=car,tag=host.material.tag)
        beam.records[:,30] = -20
        beam.owner, beam.known_as = name, f"{name}.lights{car}"
        scene.objects.append(beam)
