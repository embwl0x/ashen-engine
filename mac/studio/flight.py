"""Plan once in metres and seconds. A shutter sample only has to read one spline."""
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline, CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import ways
from .focus import point
from .schema import Problem


def through(shot, name, view):
    from ashen_core import Scene
    from .scene import pose, dynamics
    data = shot.data
    key = "camera" if name == "camera" else "views."+name
    path = "$."+key+".fly"
    tracks = data.get("tracks", {})
    if key+".eye" in tracks:
        raise Problem(path, "Give the flight places in via or remove the eye track")
    cuts = [{"at":0, "view":"camera"}, *data.get("cuts", [])]
    spans = [(a["at"], b["at"]) for a, b in zip(cuts, [*cuts[1:], {"at":data["duration"]}]) if a["view"] == name and a["at"] < b["at"]]
    lo, hi = (spans[0][0], spans[-1][1]) if spans else (0, data["duration"])

    def sample(t):
        p, scene = pose(data, t), Scene()
        dynamics.apply_drops(shot.drops, p, t)
        shot.stand(scene, p, t, p["light"].get("wind", [0.,0.]))
        return scene, shot.meshes, (p["camera"] if name == "camera" else p["views"][name])["target"]

    keys = {t for k, v in tracks.items() if k.startswith(("objects.", "groups.", key+".")) for t, _ in v if lo < t < hi}
    still = shot.static and key+".target" not in tracks
    return plan(sample, lo, hi, path, items=data["objects"], still=still, keys=keys, eye=view["eye"], **view["fly"])


def length(v):
    return np.linalg.norm(v, axis=-1)


def boxes(one, shape):
    """Keep the holes in arches, gaps between buildings and valleys in the ground."""
    from .notice import points
    from .world import TILE
    if getattr(one.mesh,"alive",0) == 20:                                # a city is streets: every wall counts, a lamp post does not
        q = one.mesh.positions.reshape(-1,4,3)
        q = q[np.ptp(q,1).max(1) > 2.5]
        low, high = q.min(1), q.max(1)
    else:
        p, corners, _ = points(one.mesh)
    if getattr(one.mesh,"alive",0) == 20:
        pass
    elif shape == "terrain":
        p = p[:TILE*TILE*6].reshape(TILE//4,4,TILE//4,4,6,3).swapaxes(1,2).reshape(-1,96,3)
        low, high = p.min(1), p.max(1)
        low[:,2] = min(-.01, low[:,2].min()-.01)
    elif shape == "ring" or shape == "city":
        p = p.reshape(36 if shape == "ring" else len(p)//36,-1,3)
        low, high = p.min(1), p.max(1)
    elif shape in (None,"model","place") and corners is not None and np.ptp(p,0).max() > 3 and not hasattr(one,"records"):
        # Neighbouring triangles usually belong to the same wall. Bound small patches separately.
        faces = p[np.asarray(corners).reshape(-1,3)]
        order = np.arange(0,len(faces),max(2,len(faces)//512))
        low, high = np.minimum.reduceat(faces.min(1),order), np.maximum.reduceat(faces.max(1),order)
    else:
        low, high = p.min(0)[None], p.max(0)[None]
    if hasattr(one, "records"):
        rows = one.records[:, :12].reshape(-1,3,4)
        turn, at = rows[:,:,:3], rows[:,:,3]
    else:
        turn, at = one.transform[None], one.position[None]
    mid = (turn @ ((low+high)*.5).T).transpose(0,2,1)+at[:,None]
    # Use the object's own axes. A non-uniformly scaled group can shear them.
    axes = turn/np.maximum(np.linalg.norm(turn,axis=1)[:,None],1e-12)
    axes[np.abs(axes.transpose(0,2,1) @ axes-np.eye(3)).max((1,2)) > 1e-5] = np.eye(3)
    half = (.5*(high-low)) @ np.abs(turn.transpose(0,2,1) @ axes)
    return np.column_stack((mid.reshape(-1,3), half.reshape(-1,3), np.repeat(axes.reshape(-1,9),len(low),0)))


def snapshot(scene, names, target, items, subject, path):
    """One row per solid or copy, in the same order from one look to the next."""
    names = list(names)
    who, detail = ways.under(subject, [*names, *(k.split(".")[0] for k in names)]) if isinstance(subject,str) else ("","")
    aim, out, radius = [], {}, 0.
    for i, one in enumerate(scene.objects):
        name = getattr(one,"owner",None) or (names[i] if i < len(names) else str(i))
        shape = items.get(name,{}).get("shape",getattr(one,"studio_primitive",(None,))[0])
        if shape in ("dust","smoke","spray","sparks") or not getattr(one,"count",1) or getattr(one,"light",False):
            continue
        b = boxes(one,shape)
        own = bool(who and (name == who or name.startswith(who+".")))
        if own:
            if detail:
                q = point(getattr(one,"joints",None) or {},detail)
                if q is not None:
                    aim.append(q)
            else:
                reach = np.einsum("nij,nj->ni",abs(b[:,6:].reshape(-1,3,3)),b[:,3:6])
                radius = max(radius,b[:,3:6].min())
                aim.extend([(b[:,:3]-reach).min(0),(b[:,:3]+reach).max(0)])
        elif not isinstance(subject,str):
            # A point inside a solid is a look at its surface. A thin rim in front can cross its centre.
            local = np.einsum("ni,nij->nj",target-b[:,:3],b[:,6:].reshape(-1,3,3))
            radius = max(radius,(b[:,3:6]-abs(local)).min(1).max())
        clear = own or getattr(one.material,"transmission",0) > .3
        key = (name,getattr(one,"known_as",None),i if i >= len(names) else 0)      # the traffic of a city belongs to the city and is not it
        out[key] = np.column_stack((b,np.full(len(b),clear))), getattr(one,"ids",None)
    if isinstance(subject,str):
        if not aim:
            raise Problem(path+".subject", f"Cannot find {subject}. Choose a name or part in the shot")
        target = (np.min(aim,0)+np.max(aim,0))*.5
    return out, np.asarray(target,float), radius


class Airspace:
    """Intersect the camera's travel and its line of sight with the same moving boxes."""

    def __init__(self, times, frames, room):
        rows = []
        for key in dict.fromkeys(k for f in frames for k in f):
            poses = [f.get(key,(None,None)) for f in frames]
            fixed = all(np.array_equal(x,poses[0][0]) and np.array_equal(ids,poses[0][1]) for x,ids in poses[1:])
            spans = [(times[0],times[-1],poses[0],poses[0])] if fixed else zip(times,times[1:],poses,poses[1:])
            for a,b,(x,i),(y,j) in spans:
                if x is None and y is None:
                    continue
                if i is not None and j is not None and not np.array_equal(i,j):
                    # Follow surviving copies by number. Hold arrivals and departures where they appeared.
                    _, left, right = np.intersect1d(i,j,assume_unique=True,return_indices=True)
                    u,v = x.reshape(len(i),-1,16),y.reshape(len(j),-1,16)
                    still = np.vstack((np.delete(u,left,0),np.delete(v,right,0))).reshape(-1,16)
                    x,y = np.vstack((u[left].reshape(-1,16),still)),np.vstack((v[right].reshape(-1,16),still))
                elif x is None or y is None or len(x) != len(y):
                    x = y = np.vstack([p for p in (x,y) if p is not None])
                mid, end, axes = x[:,:3], y[:,:3], x[:,6:15].reshape(-1,3,3)
                extent = abs(axes.transpose(0,2,1) @ y[:,6:15].reshape(-1,3,3))
                half = np.maximum(x[:,3:6], np.einsum("nij,nj->ni",extent,y[:,3:6]))
                rows.append(np.column_stack((mid,half,x[:,6:],(end-mid)/(b-a),np.tile([a,b],(len(x),1)))))
        r = np.vstack(rows) if rows else np.empty((0,21))
        self.mid, self.half, self.axes = r[:,:3], r[:,3:6], r[:,6:15].reshape(-1,3,3)
        self.clear, self.velocity, self.begin, self.end = r[:,15], r[:,16:19], r[:,19], r[:,20]
        self.groups = []
        duration = self.end-self.begin
        travel = self.velocity*(duration*.5)[:,None]
        radius = length(self.half)+length(travel)
        # Index moving copies by time as well, so only their nearby poses are candidates.
        # A sea the size of the world mustn't make us visit every tree in the forest.
        moving = duration < times[-1]-times[0]
        bands = 2*np.floor(np.log2(radius+room))+moving if len(r)>80 else np.zeros(len(r))
        for band in np.unique(bands):
            j = np.flatnonzero(bands == band)
            size = max(room,radius[j].max())
            clock = 2*size/duration[j].max() if moving[j].all() else 0
            tree = cKDTree(np.column_stack((self.mid[j]+travel[j],clock*(self.begin[j]+self.end[j])*.5))) if len(j)>40 else None
            self.groups.append((j,tree,radius[j].max(),size,clock))

    def hit(self, start, end, time, until, pad, sight=False):
        shape = start.shape[:-1]
        start, end = start.reshape(-1,3), np.broadcast_to(end,start.shape).reshape(-1,3)
        time, until, pad = (np.broadcast_to(v,shape).ravel() for v in (time,until,pad))
        blocked = np.zeros(len(start),bool)
        for indices, tree, radius, size, clock in self.groups:
            if tree is None:
                i,j = np.repeat(np.arange(len(start)),len(indices)), np.tile(indices,len(start))
            else:
                # Cover a long line of sight with small balls. One ball would take in half the city.
                delta = end-start
                count = np.clip(np.ceil(length(delta)/(2*size)),1,32).astype(int)
                rows = np.repeat(np.arange(len(start)),count)
                u = (np.arange(len(rows))+.5-np.repeat(count.cumsum()-count,count))/count[rows]
                mid = start[rows]+u[:,None]*delta[rows]
                span = radius+np.sqrt(3)*pad+.5*length(delta)/count
                reach = np.hypot(span,size+.5*clock*(until-time)) if clock else span
                near = tree.query_ball_point(np.column_stack((mid,clock*(time[rows]+until[rows])*.5)),reach[rows])
                i = np.repeat(rows,[len(q) for q in near])
                if not len(i): continue
                j = indices[np.concatenate(near).astype(int)]
            keep = (time[i] <= self.end[j]) & (until[i] >= self.begin[j])
            if sight:
                keep &= self.clear[j] == 0
            i, j = i[keep], j[keep]
            if not len(i): continue
            # In the box frame both motions reduce to a single segment against three pairs of planes.
            axes, mid, velocity, first = self.axes[j], self.mid[j], self.velocity[j], self.begin[j]
            def local(p,t):
                return np.einsum("ni,nij->nj",p[i]-mid-(t[i]-first)[:,None]*velocity,axes)
            a,b = local(start,time),local(end,until)
            half = self.half[j]+pad[i,None]
            d = b-a
            d[abs(d)<1e-12] = 1e-12
            x,y = (-half-a)/d,(half-a)/d
            enter, leave = np.minimum(x,y).max(1), np.maximum(x,y).min(1)
            if sight:
                hit = (enter<=1) & (leave>=0) & (abs(b)>half).any(1)
            else:
                dt = until[i]-time[i]
                hit = (enter<=np.minimum(1,(self.end[j]-time[i])/dt)) & (leave>=np.maximum(0,(first-time[i])/dt))
            blocked[i[hit & (enter<=leave)]] = True
        return blocked.reshape(shape)


def course(points, pins, dates, t, timed, fit=False):
    """Measure the curve first. Match the speeds on either side of each appointment."""
    s = np.r_[0,length(np.diff(points,axis=0)).cumsum()]
    line = CubicSpline(s,points,bc_type="natural")
    u = np.r_[np.linspace(s[:-1],s[1:],33,endpoint=False).T.ravel(),s[-1]]
    far = np.r_[0,length(np.diff(line(u),axis=0)).cumsum()]
    if timed:
        metres = far[pins*33]
        speed = np.diff(metres)/np.diff(dates)
        join = 2/(1/speed[:-1]+1/speed[1:])
        distance = CubicHermiteSpline(dates,metres,np.r_[speed[0],join,speed[-1]])(t)
    else:
        if fit and len(pins)>2:
            # Keep untimed places on the final spline too, at their actual distances after detours.
            t = np.unique(np.round(np.r_[t, dates[0]+far[pins[1:-1]*33]/far[-1]*(dates[-1]-dates[0])],10))
        distance = far[-1]*(t-dates[0])/(dates[-1]-dates[0])
    along = CubicSpline(far,u,bc_type="natural")(distance)
    return line(along), along, t


def plan(sample, lo, hi, path, eye, to, subject=None, via=(), at=None, clearance=None, bank=1,
         items=None, still=False, keys=()):
    start = perf_counter()
    points = np.array([eye,*via,to],float)
    step = length(np.diff(points,axis=0))
    if np.any(step < 1e-5):
        raise Problem(path, "Give each leg two different places")
    dates = np.r_[lo,at,hi] if at is not None else lo+(hi-lo)*np.r_[0,step.cumsum()]/step.sum()
    if len(dates) != len(points) or np.any(np.diff(dates)<=0):
        raise Problem(path+".at", f"Give one increasing second per place in via, between {lo:g} and {hi:g}")
    if not 0<=bank<=2 or clearance is not None and not .05<=clearance<=100:
        raise Problem(path, "Choose bank from 0 to 2 and clearance from .05 to 100 metres")
    speed = step/np.diff(dates)
    room = clearance or .22+.105*speed.max()
    times = np.unique(np.round([*np.linspace(lo,hi,min(121,max(5,int(np.ceil(10*(hi-lo)))+1))), *keys, *dates],10))
    times[0],times[-1] = lo,hi
    frames, aims, radii = zip(*(snapshot(*sample(float(t)),items or {},subject,path) for t in (times[:1] if still else times)))
    world = Airspace(times,frames,room)
    radius = min(radii)
    target = CubicSpline(times,np.broadcast_to(aims,(len(times),3)),bc_type="natural")
    pins = np.arange(len(points))
    timed = at is not None
    # A broad bend often clears several walls. Try both sides and above, measuring the view all along each arc.
    grid = np.unique(np.round([*np.linspace(lo,hi,min(1801,max(97,round((hi-lo)*48)+1))),*times],10))

    def trouble(p,t,goal):
        v = length(np.diff(p,axis=-2))/np.diff(t)
        gap = clearance or .22+.105*v
        if p.ndim == 2:
            # A cubic never bows farther from a chord than either of its two inner Bezier controls.
            slope, dt, d = CubicSpline(t,p)(t,1), np.diff(t)[:,None], np.diff(p,axis=0)
            gap += np.maximum(length(slope[:-1]*dt-d),length(slope[1:]*dt-d))/3
        hit = world.hit(p[...,:-1,:],p[...,1:,:],t[:-1],t[1:],gap)
        look = goal-p
        front = goal-radius*look/np.maximum(length(look)[...,None],1e-8)
        hidden = world.hit(p,front,t,t,.035,True)
        # A fine rail across the middle of a large subject need not send us round the building.
        if radius and hidden.any():
            i = np.nonzero(hidden)
            for sign in (-1,1):
                hidden[i] &= world.hit(p[i], front[i]+[0,0,sign*.45*radius],t[i[-1]],t[i[-1]],.02,True)
        steep = length(look[...,:2]) < np.maximum(.6*abs(look[...,2]),room)
        return np.maximum(np.pad(4*hit,[(0,0)]*(hit.ndim-1)+[(0,1)]),np.maximum(2*hidden,steep))

    for attempt in range(14):
        p, along, t = course(points,pins,dates,grid,timed,True)
        goal = target(t)
        bad = trouble(p,t,goal)
        if not bad.any():
            break
        a = int(np.argmax(bad))
        b = a+np.argmax(np.r_[bad[a:]<bad[a],True])
        k = (a+b-1)//2
        if a == 0: k = 0
        if attempt == 13 or k in (0,len(t)-1):
            why = {4:"No room for the camera",2:"Something hides the subject",1:"Too close above or below the subject"}
            raise Problem(path,f"{why[bad[a]]} at {t[k]:.3g} s. Move a place or give the flight a way round in via")
        s = np.r_[0,length(np.diff(points,axis=0)).cumsum()]
        j = int(np.searchsorted(s,along[k]))
        nearest = int(abs(s-along[k]).argmin())
        if nearest not in pins and abs(s[nearest]-along[k]) < max(room,.1*s[-1]):
            j = nearest
        else:
            j = np.clip(j,1,len(points)-1)
            points = np.insert(points,j,p[k],axis=0)
            pins = pins+(pins>=j)
        forward = points[j+1]-points[j-1]
        side = np.cross(forward,[0,0,1])
        if length(side)<1e-6: side = np.array([1.,0,0])
        side /= length(side)
        up = np.cross(side,forward)/max(length(forward),1e-8)
        directions = np.array([side,-side,up,-up,(up+side)*.71,(up-side)*.71])
        span = max(room,along[b-1]-along[a])
        trial = np.unique(np.r_[0:len(t):max(1,len(t)//36),a,k,b-1,len(t)-1])
        choices, curves = [], []
        for r in (.25,.45,.65,.85,1.05,1.3,1.7,2.5,4.):
            for delta in directions*span*r:
                q = points.copy()
                q[j] += delta
                if length(np.diff(q,axis=0)).min() < 1e-5: continue
                choices.append(q)
                curves.append(course(q,pins,dates,t[trial],timed)[0])
        v = np.diff(curves,axis=1)/np.diff(t[trial])[None,:,None]
        cost = length(np.diff(curves,axis=1)).sum(1)+.2*length(np.diff(v,axis=1)).sum(1)
        faults = trouble(np.array(curves),t[trial],goal[trial])
        faults[faults==2] = 6              # a blocked view often means passing on the wrong side of an obstacle
        cost += step.sum()*(faults.mean(1)*3+faults[:,(trial>=a)&(trial<b)].mean(1)*.75+faults.max(1)*.07)
        points = choices[np.argmin(cost)]

    eye = CubicSpline(t,p)
    v, acc = eye(t,1), eye(t,2)
    gaze = goal-p
    right = np.column_stack((gaze[:,1],-gaze[:,0],np.zeros(len(t))))/length(gaze[:,:2])[:,None]
    # Speed changes alone are not turns. A sideways look sees little of a bank.
    across = np.column_stack((v[:,1],-v[:,0],np.zeros(len(t))))/np.maximum(length(v)[:,None],1e-6)
    side = (across*acc).sum(1)*(right*across).sum(1)
    lean = 12*np.tanh(side/(6+.6*length(v)))
    # Only sustained turns deserve a lean. Leave the horizon level at the ends.
    grid = np.linspace(lo,hi,len(t))
    roll = gaussian_filter1d(np.interp(grid,t,lean),max(1,.16/(grid[1]-grid[0])))
    roll *= bank*np.sin(np.clip(np.minimum(grid-lo,hi-grid)/.38,0,1)*np.pi/2)**2
    return Flight(t,p,goal,np.interp(t,grid,roll),start)


class Flight:
    def __init__(self,t,eyes,goal,roll,start):
        self.eyes = eyes
        self.line = CubicSpline(t,np.column_stack((eyes,goal,roll)))
        self.seconds = round(perf_counter()-start,3)

    def __call__(self,t):
        a = self.line(t)
        return dict(eye=tuple(a[:3]),target=tuple(a[3:6]),roll=float(a[6]))

    def inspect(self,t,camera):
        a = self.line(t).round(5)
        return dict(eye=a[:3].tolist(),target=a[3:6].tolist(),roll=round(float(camera.roll),5),
                    metres_per_second=round(float(length(self.line(t,1)[:3])),3),plan_seconds=self.seconds)
