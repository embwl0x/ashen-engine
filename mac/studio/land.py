"""Uplift, drainage and cover on one survey shared by the camera and the people in it."""
import json
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .grow import row, ROOM, GRAVEL
from .sculpt import Figure, indices, norm, pigment, xyz
from .world import settle


BASE = dict(scale=3600,relief=1850,reach=60000,angle=17,rough=.64,rain=.67,ice=.24,frost=.46,wind=.16,
            rock="#82776b",grass="#838246",wood="#354637",trees=890,forest=dict(like="fir",branching=41,litter=0),snow=1480,rivers=0,forms=[],detail=1,
            underfoot=[GRAVEL,dict(like="grass",height=.24,branching=15,spread=.32,litter=0,color="#9a9547")])
TROUGH = dict(path=[[500,-100000],[-430,-2900],[0,0],[230,1450],[-810,4250],[-3450,6650]],radius=2700,
              profile=[[0,0],[.05,.001],[.16,.023],[.4,.29],[.76,.78],[1,1]],mix=True,bend=.35)
LANDS = {k:BASE|v for k,v in {
    "alps":dict(ice=.94,relief=2460,snow=1230,rough=.68,rock="#756e68",forms=[TROUGH]),
    "fjord":dict(ice=1,relief=1910,sea=94,snow=1240,trees=460,
                 forms=[dict(TROUGH,radius=1680,path=[[300,-6000],[0,0],[-320,2100],[1400,5300]])]),
    "badlands":dict(relief=310,scale=870,reach=14000,step=52,rain=1.4,wind=.7,ice=0,trees=-1,forest=False,underfoot=[GRAVEL],
                    rock="#bb6943",grass="#c79461",forms=[dict(TROUGH,radius=740)]),
    "volcano":dict(relief=405,rough=.63,rock="#544e50",trees=570,snow=2860,rain=1.45,
                   forms=[dict(at=[0,7300],radius=7300,height=3180,bend=.42,profile=[[0,.74],[.069,1],[.4,.42],[.78,.09],[1,0]]),
                          dict(at=[-2390,5100],radius=1540,height=480,profile=[[0,.7],[.18,1],[.53,.31],[1,0]])]),
    "coast":dict(scale=770,reach=20000,relief=110,sea=11,trees=60,forest=False,angle=-10,step=69,
                 forms=[dict(path=[[-410,-3000],[340,950],[-520,2700],[0,7000]],radius=530,height=-156,bend=.83,
                             profile=[[-.075,0],[0,.23],[.029,1]])])
}.items()}


def lift(x,y,r,rng):
    # Fold along the strike. Each smaller fault breaks and displaces the larger faces.
    a = np.radians(r["angle"])
    u,v = (x*np.cos(a)-y*np.sin(a))/r["scale"],(x*np.sin(a)+y*np.cos(a))/r["scale"]
    def rock(u,v):
        return map_coordinates(rng.standard_normal((256,256),dtype="f4"),[u,v],order=3,mode="grid-wrap",prefilter=False)
    bend = rock(u,v)+.31*rock(u*4,v*4)
    u,v = u+.27*bend,v+.25*rock(u*.81,v)
    z = .52+.4*rock(u*.74,v*.63)
    for k in range(7):
        slip = rock(u*1.38,v*.85)
        z += (.46**k)*(.41-abs(slip))*(1 if not k else r["rough"]*1.3)
        u,v = 1.82*u+.71*v+.13*slip,1.82*v-.71*u
    return (.02+np.maximum(0,z)**1.24)*r["relief"],bend


def drain(z):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    # On the cheapest tree joining every hollow to the sea, the highest sill on
    # the way out gives the lake level. A little of the lower end breaks ties downhill.
    i = np.arange(z.size).reshape(z.shape)
    rim = np.r_[i[0],i[-1],i[1:-1,0],i[1:-1,-1]]
    a = np.concatenate([i[:-1].ravel(),i[:,:-1].ravel(),i[:-1,1:].ravel(),rim])
    b = np.concatenate([i[1:].ravel(),i[:,1:].ravel(),i[1:,:-1].ravel(),np.full(len(rim),z.size)])
    h = np.append(z,z.min()-1)
    cost = np.maximum(h[a],h[b])-h.min()+1+1e-9*np.minimum(h[a],h[b])
    tree = minimum_spanning_tree(csr_matrix((cost,(a,b)),shape=(len(h),len(h))))
    _,to = breadth_first_order(tree,z.size,directed=False)
    to[-1] = z.size
    # Double each downstream jump, accumulating rain once for each upstream site.
    flow = np.ones(len(h))
    while to.min()<z.size:
        flow += np.bincount(to,flow,minlength=len(h))
        h = np.maximum(h,h[to])
        to = to[to]
    return np.log(flow[:-1]).reshape(z.shape),h[:-1].reshape(z.shape)


class Land(Figure):
    @lru_cache(maxsize=12)
    def grove(self,index):
        from .grow import plant
        from .swarm import Swarm, turns
        rng = np.random.default_rng(self.seed+index)
        # Scatter clumps above the flood plain. Keep their roots on the same triangles as at().
        tree = plant(self.plants[index])
        h = tree.rule[2].get("height",3)
        radius = min(self.reach,h*len(self.axes[0])*(.32 if not index else .095))
        count = int((radius/h)**2*.034/max(1,tree.rule[2].get("spread",1)**2))
        clusters = rng.uniform(-radius,radius,(count,2))
        x,y = (np.repeat(clusters,63,0)+rng.normal(0,h*3,(count*63,2))).T
        x += self.axes[1][len(self.axes[1])//2]
        y += self.axes[0][len(self.axes[0])//2]
        site = self.at(x,y)
        z = site["height"]
        high = np.clip((self.line-z)/max(h,.42*self.line),0,1) if not index else np.ones_like(z)
        keep = site["slope"]<39
        if not index: keep &= z>h*.21
        if self.stream: keep &= site["dampness"]<.93
        if self.sea is not None: keep &= z>self.sea
        keep &= rng.random(len(x))<high*(.38+site["dampness"])
        scale = (rng.uniform(.55,1.42,len(x))*(.44+.56*high))[keep]
        return Swarm(tree,xyz(x,y,z)[keep],turns([0,0,1],rng.uniform(0,6.28,len(scale))),scale,
                     color=rng.uniform(.6,1.24,(len(scale),1))*np.ones(3))

    def at(self,x,y):
        """Height in metres, slope in degrees, normal, soil, dampness and log upstream area."""
        def cell(p,a):
            t = np.interp(p,a,np.arange(len(a)))
            k = np.minimum(t.astype(int),len(a)-2)
            return k,t-k
        (j,v),(i,u) = map(cell,np.broadcast_arrays(y,x),self.axes)
        w = len(self.axes[1])
        start = j*w+i
        def sample(q):
            a,b,c,d = (q[start+k] for k in (0,1,w,w+1))
            return a+u*(b-a)+v*(c-a)+np.maximum(0,u+v-1)*(a+d-b-c)
        n = norm(xyz(*map(sample,self.normals.T)))
        return dict(height=sample(self.positions[:,2]),normal=n,slope=np.degrees(np.arccos(n[...,2].clip(-1,1))),
                    dampness=sample(self.wet),flow=sample(self.flow),soil=sample(self.soil))


def land(kind="alps",*,eye=(0,0,0),pixels=1080,fov=45,seed=0,fn=None,picture=None,**fields):
    r = BASE|row(kind,LANDS)|fields
    picture = r.pop("picture",picture)
    if min(r["scale"],r["reach"],r["detail"])<=0: raise ValueError("Use positive scale, reach and detail, such as detail=1")
    n = max(8,round(266*r["detail"]*(pixels/1080*45/fov)**.22))
    if 8*n*n>ROOM: raise ValueError(f"Keep land within {ROOM} triangles on this machine. Try detail={r['detail']*(ROOM/(8*n*n))**.5*.95:.3g}")
    if picture is not None and not isinstance(picture,str):
        a = np.asarray(picture,"f4")
        picture = a.shape,a.tobytes()
    return survey(json.dumps(r),seed,n,tuple(r.get("center",eye[:2])),fn,picture)


@lru_cache(maxsize=4)
def survey(key,seed,n,center,fn,picture):
    r = json.loads(key)
    rng = np.random.default_rng(seed)
    t = np.linspace(-1,1,2*n+1)
    reach,scale = r["reach"],r["scale"]
    inner = min(2.4*scale,.84*reach)
    span = inner*(.48*t+.52*t**3)+(reach-inner)*t**13
    axes = [span+c for c in center[::-1]]
    x,y = np.meshgrid(*axes[::-1])
    z,bend = lift(x,y,r,rng)
    if fn: z += fn(x,y)
    if picture:
        if isinstance(picture,str):
            from .pictures import opened
            a = np.asarray(opened(picture).convert("L"))/255
        else: a = np.frombuffer(picture[1],"f4").reshape(picture[0])
        z += r.get("rise",scale)*map_coordinates(a,[(.5-y/scale)*(len(a)-1),(.5+x/scale)*(a.shape[1]-1)],order=1,mode="nearest")
    for form in r["forms"]:
        radius = form.get("radius",scale*.43)
        path = form.get("path",[form.get("at",[0,0])])
        if radius<=0 or not path: raise ValueError("Give a positive radius and at=[x,y] or path=[[0,0],[100,250]]")
        d = np.hypot(x-path[0][0],y-path[0][1])
        for (a,b),(c,e) in zip(path,path[1:]):
            u,v = c-a,e-b
            f = np.clip(((x-a)*u+(y-b)*v)/max(.000001,u*u+v*v),0,1)
            gap = np.hypot(x-a-u*f,y-b-v*f)
            d = np.where(gap<=abs(d),np.copysign(gap,(x-a)*v-(y-b)*u),d)
        p,h = np.asarray(form.get("profile",[[0,0],[.65,0],[1,1]] if form.get("mix") else [[0,1],[1,0]])).T
        if np.any(np.diff(p)<=0): raise ValueError("Put profile distances in increasing order, such as [[0,1],[1,0]]")
        d = d/radius
        if p[0]>=0: d = abs(d)
        h = np.interp(d*np.exp(form.get("bend",.18)*bend),p,h)
        amount = form.get("height",0 if form.get("mix") else radius*.7)
        z = amount+(z-amount)*h if form.get("mix") else z+amount*h
    if step:=r.get("step"):
        layer = z/step+.24*bend
        z += step*.79*(np.clip((layer%1-.38)*4.2,0,1)-layer%1)
    if spacing:=r.get("spacing"):
        a = np.radians(r["angle"])
        wave = ((x*np.cos(a)+y*np.sin(a))/spacing+.7*bend)%1
        z += spacing*r["wind"]*.17*np.minimum(wave/.74,(1-wave)/.26)
    # Lose detail across the narrow axis too, or a long cell carries a needle to the horizon.
    pitch = np.maximum.outer(np.gradient(span),np.gradient(span))
    z += (gaussian_filter(z,1.22)-z)*np.clip(4*pitch/scale-.08,0,1)
    # An unsupported face sheds its excess to the foot. Transfer across the same edge in both directions.
    for _ in range(4):
        for axis in (0,1):
            gap = np.diff(z,axis=axis)
            excess = np.maximum(0,abs(gap)-np.diff(span).reshape((-1,1) if axis==0 else (1,-1))*1.46)
            flux = np.sign(gap)*excess*min(.46,r["frost"])
            z += np.diff(flux,axis=axis,prepend=0,append=0)
    flow,_ = drain(z)
    pitch = np.minimum(np.minimum.outer(np.gradient(span),np.gradient(span)),scale*.015)
    dy,dx = np.gradient(z,*axes)
    steep = np.hypot(dx,dy)
    hollow = np.clip(gaussian_filter(z,2)-z,-pitch,pitch)
    cut = r["rain"]*gaussian_filter(flow,.79)+r["ice"]*gaussian_filter(flow,2.1)
    z -= pitch*steep**2/(.32+steep**2)*(.39*cut+r["wind"]*np.maximum(0,dx)/(1+steep))
    z += r["frost"]*.41*hollow*np.clip(steep-.46,0,1)
    sea = r.get("sea")
    stream = None
    if r["rivers"]>0:
        from ashen_core import Mesh
        from scipy.ndimage import minimum_filter
        # Cut a bed below the overflow. On either bank tuck the water back into the rock.
        flow,spill = drain(z)
        river = gaussian_filter(np.clip(flow-np.log(r["rivers"])+.5,0,1),1.42)
        # Continue the lake level under the first dry triangle or the edge follows its teeth.
        pools = spill>z+.01
        shore = minimum_filter(np.where(pools,spill,np.inf),3)
        water = np.where(pools,spill,np.minimum(shore,z-.031*pitch))
        z -= .19*pitch*river
        flood = (water>z+.001)&(water>(sea if sea is not None else -np.inf))
        faces = indices(len(z),len(z)).reshape(-1,3)
        ids = faces[flood.ravel()[faces].any(1)].ravel()
        if len(ids):
            stream = settle(Mesh(xyz(x,y,water).reshape(-1,3)[ids],np.tile([0.,0.,1.],(len(ids),1))))
    dy,dx = np.gradient(z,*axes)
    normal = norm(xyz(-dx,-dy,1))
    bank = np.clip(hollow/np.maximum(pitch,scale*.006),-1,1)
    wet = np.clip(.11*r["rain"]*gaussian_filter(flow,1.4)+.23*bank+.17,0,1)
    if stream: wet[flood] = 1
    if sea is not None: wet = np.maximum(wet,np.clip(1-(z-sea)*.45,0,1))
    soil = np.clip(5.7*(normal[:,:,2]-.79)+bank*.23,0,1)
    line = max(1,scale*.093)
    wood = np.clip((r["trees"]-z)/line+.36*bend+wet,0,1)*soil*np.clip((z-3)/19,0,1)
    cold = np.clip((z-r["snow"])/line+.39*bank+.45*normal[:,:,1]+.2*bend,-1,1)
    tint = pigment(r["rock"])+(pigment(r["grass"])-pigment(r["rock"]))*soil[...,None]
    tint += (pigment(r["wood"])-tint)*wood[...,None]
    tint *= np.maximum(.17,.85-.46*bank+.28*bend)[...,None]
    paint = np.column_stack((tint.reshape(-1,3),wet.ravel()*.39,3+cold.ravel(),-33-soil.ravel())).astype("f4")
    mesh = Land(xyz(x,y,z).reshape(-1,3),normal.reshape(-1,3),paint,indices(len(z),len(z)))
    mesh.axes,mesh.wet,mesh.soil,mesh.flow,mesh.sea,mesh.reach = axes,wet.ravel(),soil.ravel(),flow.ravel(),sea,reach
    a,b = center
    # From a dry headland move out over the water to see the cliff.
    i = n
    if sea is not None and z[n,n]>sea and (z[n]<sea).any():
        i = np.where(z[n]<sea,abs(abs(span)-.5*scale),np.inf).argmin()
    rise = .29*max(0,z.max()-3*r["relief"])
    start = max(z[n,i],sea if sea is not None else -np.inf)+.04*scale
    mesh.outlook = (a+span[i],b,start+rise),(a,b+scale,.19*z.max()+rise)
    mesh.stream = stream
    mesh.damp = mesh.wet[mesh.corners[::3]]
    mesh.plants,mesh.line,mesh.seed = [r["forest"],*r["underfoot"]],r["trees"],seed
    return settle(mesh)
