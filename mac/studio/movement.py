"""Seekable terrain contact, carried weight and secondary character motion."""
from functools import lru_cache
from math import cos, exp, pi, sin
import numpy as np

from .schema import Problem
from .sculpt import FABRIC, HAIR, LEATHER, Sculpt, norm, rotate, xyz


class Footing:
    """Sample the same two triangles per cell as world.grid, in rig millimetres."""
    def __init__(self, ground, position, rotation, scale, facing, origin, unit):
        mesh,offset,matrix = ground
        if (np.linalg.norm(matrix[:2,2])>1e-6 or matrix[2,2]<=0 or
                np.linalg.norm(rotation[:2,2])>1e-6 or rotation[2,2]<=0):
            raise Problem("person.ground","Keep terrain and character upright. Rotate about Z only")
        side = int(round((len(mesh.positions)/6)**.5))
        self.cells = mesh.positions.reshape(side,side,6,3)[:,:,:,2]
        model = rotation*np.asarray(scale)*unit
        self.offset = np.asarray(position)+model@origin-offset
        self.xy = np.linalg.solve(matrix[:2,:2],np.column_stack(((model@facing)[:2,:2],self.offset[:2])))
        self.size = side
        self.z = matrix[2,2],model[2,2]

    def heights(self, points):
        uv = (points[...,:2]@self.xy[:,:2].T+self.xy[:,2]+1)*(.5*self.size)
        if uv.min() < -1e-6 or uv.max() > self.size+1e-6:
            raise Problem("person.ground","Enlarge the terrain to support the whole path including toes")
        i,j = np.moveaxis(np.clip(uv.astype(int),0,self.size-1),-1,0)
        x,y = np.moveaxis(uv,-1,0)-[i,j]
        cell = self.cells[j,i]
        first = (1-x-y)*cell[...,0]+x*cell[...,1]+y*cell[...,2]
        second = (x+y-1)*cell[...,5]+(1-y)*cell[...,1]+(1-x)*cell[...,2]
        return (np.where(x+y<=1,first,second)*self.z[0]-self.offset[2])/self.z[1]

    def root_height(self):
        # Average the immediate support area rather than bobbing with each pebble.
        return self.heights(np.array([[0,0],[-68,0],[68,0],[0,68],[0,-68]])).mean()

    def plant(self, ankle, basis, marks, root_z, underside):
        pivot = marks["sole"]
        # Estimate a stable local grade across the shoe then seat the actual
        # curved outsole against the highest contact. The horizontal pivot is
        # invariant in stance, including mid-turn.
        side = basis[:,0].astype(float)
        forward = np.cross([0.,0.,1.],side)
        heading = np.column_stack([side,forward,[0.,0.,1.]])
        points = pivot+np.array([[48,0,0],[-48,0,0],[0,87,0],[0,-87,0]])@heading.T
        a,b,c,d = self.heights(points)
        slope = np.clip([(a-b)/96,(c-d)/174],-.55,.55)
        tilt = heading@rotate(*np.degrees(np.arctan([slope[1],-slope[0]])))@heading.T
        basis = tilt@basis
        ankle = pivot+tilt@(ankle-pivot)
        sole = (underside-[0,0,80])@basis.T+ankle
        gap = self.heights(sole)-root_z-sole[:,2]
        contact = np.argmax(gap)
        shift = np.array([0,0,gap[contact]+pivot[2]])
        marks = {k:pivot+tilt@(v-pivot)+shift for k,v in marks.items()}
        marks["sole"] = sole[contact]+shift
        return ankle+shift,basis,marks


@lru_cache(maxsize=1)
def sole_grid(profile):
    y,w,_,z,_ = profile()
    # Same bottom half of the radial rings as the rendered boot.
    angle = np.linspace(pi,2*pi,15)
    base = z[:,None]+15*((np.sin(angle)+1)*.5)**1.7
    return xyz(w[:,None]*np.cos(angle),-y[:,None],base).reshape(-1,3)


def response(events, t, mass, rotation):
    """Closed form impulse response of a damped upper body at any shutter time."""
    offset = np.zeros(2)
    for event in events:
        dt = t-event["at"]
        if 0<dt<2.5:
            offset += np.array(event["impulse"])*1000/mass*exp(-4.4*dt)*sin(8*dt)/8
    return np.clip(rotation[:2,:2].T@offset,-76,76)


def pack(shape, chest, orientation, cloth, build, mass):
    piece = Sculpt()
    depth = 51+mass*.9
    center = np.array([0,105*build+depth-10,-143])
    trim = cloth*.31
    piece.oval(center,(135,depth,183),trim,FABRIC,steps=28)
    piece.oval(center+[0,depth*.75,-41],(112,depth*.46,96),cloth*.5,FABRIC,steps=20)
    piece.oval(center+[0,depth*.64,68],(129,depth*.53,76),cloth*.53,LEATHER,steps=20)
    for side in (-1,1):
        piece.tube([(side*87,108*build,-37),(side*91,55*build,10),(side*93,0,31),
                    (side*99,-76*build,9),(side*104,-122*build,-85),
                    (side*122,-107*build,-169),(side*147,0,-236),(side*115,103*build,-257)],
                   [(16,7)]*8,trim,LEATHER,12)
    shape.place(piece,chest,orientation)
    return chest+orientation@center


def balance(joints, mass, load, displacement, contacts, scale, unit):
    # Segment weights sum to one before adding the pack. A support margin is a
    # static diagnostic only. A moving body can deliberately cross this boundary.
    com = .20*joints["pelvis"]+.33*joints["chest"]+.08*joints["head"]
    stance = []
    support = []
    for label in ("left","right"):
        def at(part):
            return joints[label+"_"+part]
        com += (.05*at("hip")+.064*at("knee")+.033*at("ankle")+.027*at("elbow")+.021*at("wrist"))
        if contacts[label]:
            stance.append(label)
            support.append(at("sole")[:2])
    if load:
        com = (com*mass+joints["pack"]*load)/(mass+load)
    joints["center_of_mass"] = com
    margin = None
    if support:
        a,b = support[0],support[-1]
        ab = b-a
        fraction = np.clip((com[:2]-a)@ab/max(1,ab@ab),0,1)
        delta = com[:2]-a-ab*fraction
        margin = round(float((50-np.linalg.norm(delta))*unit*np.min(scale)),5)
    return dict(load_kg=load,stance=stance,support_margin_m=margin,
                response_m=round(float(np.linalg.norm(displacement)*unit),5))


def flow(t, wind, frame, route, pose, speed, hips):
    # Lag is analytic, so nonsequential camera samples give the same result.
    air = frame[:2,:2].T@wind
    lag = 0.
    if pose:
        past = route.pose(max(0,t-.22),hips)
        lag = np.clip(np.radians(pose.heading-past.heading),-.85,.85)
        speed = np.linalg.norm(pose.origin-past.origin)/220
    return np.clip(air+[0,speed],-12,12),lag


def skirt(shape, edge, knees, cloth, length, seated, t, air, lag, build, hips, muscle):
    # Attach the top ring to the moving jacket hem. The lower rings flare,
    # twist and trail, with radial clearance for the animated thighs.
    u = np.linspace(0,1,19)[:,None]
    a = np.linspace(-pi,pi,len(edge))
    span = (78+236*length)*(1-.86*seated)
    angle = a-lag*u**1.45*.68
    normal = xyz(np.sin(angle),-np.cos(angle),0)
    flap = np.sin(9*a+3*u+3.1*t)*3.8+np.cos(14*a-4*u+4*t)*2.1
    drift = np.r_[air,0]*7.2
    grid = edge[None,:,:]+normal*((24+flap)*u)[...,None]+u[...,None]**2*drift
    grid[...,2] -= u*span
    grid[...,2] += u**2*(6*np.sin(6*a-4*t)+np.linalg.norm(air)*1.3)
    grid[...,0] += 117*lag*u**2*np.cos(a)
    # Use a projected capsule around each thigh. Maintain ring order by
    # pushing along the outward direction instead of flipping front panels.
    count = 0
    for hip,knee in knees:
        f = np.clip((hip[2]-grid[...,2])/max(1.,hip[2]-knee[2]),0,1)
        center = hip+f[...,None]*(knee-hip)
        # Project an elliptical trouser section into the horizontal
        # plane. A bent or advancing leg needs extra room along its slope.
        slope = (knee[:2]-hip[:2])/max(240.,hip[2]-knee[2])
        volume = 1+.24*muscle*np.exp(-((f-.37)/.35)**2)
        radii = np.stack(((98-28*f)*hips**.55,(125-49*f)*build**.6),axis=2)
        radii *= volume[...,None]*np.sqrt(1+slope**2)
        delta = (grid[...,:2]-center[...,:2])/radii
        v = normal[...,:2]/radii
        speed = np.linalg.norm(v,axis=2)
        v = v/speed[...,None]
        along = np.sum(delta*v,axis=2)
        perp2 = np.maximum(0,np.sum(delta**2,axis=2)-along**2)
        depth = np.sqrt(np.maximum(0,1-perp2))-along
        push = np.where((perp2<1)&(along>-.85),np.maximum(depth,0)/speed,0)
        push *= np.minimum(u*12,1)
        count += int((push>0).sum())
        grid += push[...,None]*normal
    # Orient the strip from hem to waist for outward normals.
    shape.patch(grid[::-1],cloth,FABRIC,loop=True,uv=(a*175,u[::-1]*span))
    shape.tube(grid[-1],np.full(len(edge),3),cloth*.6,LEATHER,8,(0,0,1))
    return grid[-1,0],count


def locks(shape, head, rot, chest, color, length, t, air, lag, build, pack_center):
    # Separate tied bundles, each anchored in the hair cap. Push the lengths
    # behind head, shoulders and pack before sweeping the tapered sections.
    u = np.linspace(0,1,21)
    count = 0
    tips = []
    for i in range(11):
        f = i/10-.5
        base = head+rot@[f*86,87-24*f*f,50+9*cos(i*1.9)]
        phase = t*3.7+i*.47-u*3
        span = (115+length*231)*(.91+.09*cos(7*f))
        sway = (13*air[0]+162*lag+9*np.sin(phase))*u**1.65
        trail = (13*air[1]+7*np.cos(phase))*u**1.55
        path = base+xyz(f*39*u+sway,57*np.sin(pi*u*.81)+trail,
                        -u*span+u**2*(abs(lag)*37+np.linalg.norm(air)*3))
        barriers = [(head,[93,116,132]),(chest-[0,0,45],[236,136*build,121])]
        if pack_center is not None:
            barriers.append((pack_center,[152,120,214]))
        for center,radii in barriers:
            d = (path-center)/radii
            q = 1-d[:,0]**2-d[:,2]**2
            lift = np.where(q>0,np.maximum(0,np.sqrt(np.maximum(q,0))-d[:,1]),0)
            lift *= np.minimum(u*8,1)*radii[1]
            count += int((lift>0).sum())
            path[:,1] += lift
        tips.append(path[-1])
        shape.tube(path,(11+2*cos(i))*(1-.97*u**2),color*(.78+.23*cos(i*1.9)),HAIR,9)
    return np.mean(tips,axis=0),count
