"""Local axes and origins for one sample. Resolve names before changing any of the objects."""
import numpy as np

from .sculpt import rotate


def fail(name, why):
    from .schema import Problem
    raise Problem(name+".on", why)


def anchored(at,turn,pivot):
    """Put this local point at the given place."""
    return at-turn@pivot


def place(item):
    turn = rotate(*item.get("rotation", ())) * np.asarray(item.get("scale", 1))
    at = np.asarray(item.get("position", (0,0,0)), float)
    if "pivot" in item: at = anchored(at,turn,item["pivot"])
    return turn, at


def joint(one, name):
    from .focus import part
    from .person import rides
    joints = getattr(one,"joints",{}) or {}
    keys = part(joints,name)
    if not keys:
        point = getattr(one,"sites",{}).get(name)
        if point is None and one is not None and name in ("seat","opening","hold","hinge","handle","edge"):
            from .act import sites
            point = sites(one.mesh).get(name)
        if np.shape(point)==(3,): return one.transform, one.position+one.transform@point
        raise ValueError(f"No joint or site called {name}")
    key = keys[0]
    axes = getattr(one,"joint_axes",{})
    return axes.get(key,axes.get(rides(key),one.transform)), joints[key]


def compose(R,T,r,t):
    """Every inner frame in each outer one, in draw order."""
    return ((R[:,None]@r).reshape(-1,3,3),
            (T[:,None]+(R[:,None]@t[...,None])[...,0]).reshape(-1,3))


class Frame:
    def __init__(self, turn, at, ids=None):
        self.R = np.asarray(turn).reshape(-1,3,3)
        self.T = np.asarray(at).reshape(-1,3)
        self.ids = ids

    def then(self, other):
        if self is WORLD: return other
        if other is WORLD: return self
        ids = self.ids if other.ids is None else other.ids
        if self.ids is not None and other.ids is not None:
            # Row numbers in nested copies are local to their outer copy.
            from .ways import MOST
            if len(self.ids)*len(other.ids)>MOST: fail("copies",f"Use at most {MOST} nested copies")
            ids = (self.ids[:,None]*MOST+other.ids).ravel()
        return Frame(*compose(self.R,self.T,other.R,other.T),ids)

    def point(self, p):
        return (self.R@np.asarray(p)[...,None])[...,0]+self.T

    def select(self, name, i):
        rows = np.flatnonzero(self.ids==i) if self.ids is not None else []
        if len(rows)!=1: fail(name,f"No single copy {i} of {name}")
        return Frame(self.R[rows],self.T[rows])

    def camera(self, camera):
        from ashen_core.scene import view_matrix
        if len(self.T)!=1: fail("camera","Choose one copy for the camera, such as birds.3")
        eye,target = camera["eye"],camera["target"]
        across,vertical = view_matrix(eye,target)[:2,:3]
        roll = np.radians(camera.get("roll",0))
        up = self.R[0]@(np.sin(roll)*across+np.cos(roll)*vertical)
        eye,target = tuple(self.point(eye)[0]),tuple(self.point(target)[0])
        right,level = view_matrix(eye,target)[:2,:3]
        camera.update(eye=eye,target=target,roll=float(np.degrees(np.arctan2(right@up,level@up))))

    def lights(self, lamp):
        rows = np.broadcast_to(np.asarray(lamp,float),(len(self.R),4,4)).copy()
        rows[:,:2,:3] = rows[:,:2,:3]@self.R.transpose(0,2,1)+self.T[:,None]
        rows[:,0,3] *= np.cbrt(abs(np.linalg.det(self.R)))
        if lamp[3][3]!=-1:
            way = self.R@np.asarray(lamp[3][:3])
            rows[:,3,:3] = way/np.maximum(1e-9,np.linalg.norm(way,axis=1,keepdims=True))
        return rows if self.ids is None else rows[np.argsort(self.ids)]

    def swarm(self, local):
        if self.ids is None and len(self.R)==1: return self.then(local)
        if len(self.R)!=len(local.R): fail("swarm","Give one local pose per parent copy")
        return Frame(self.R@local.R,self.T+(self.R@local.T[...,None])[...,0],self.ids)

    def first(self,one):
        from .ways import put
        return put(one,self.R[:1],self.T[:1]) if len(self.T) else one

    def put(self, one):
        from .swarm import Swarm
        if self is WORLD: return one
        if hasattr(one,"records"):
            # A swarm on a swarm gives each parent its own local pose.
            frame = self.swarm(drawn(one))
            one.records[:,3:12:4] = frame.T
            one.placed(frame.R,np.eye(4))
            one.ids = frame.ids
            return one
        if self.ids is None and len(self.R)==1: return self.first(one)
        many = Swarm.of(one,self.R,self.T)
        many.ids = self.ids
        for k in ("known_as","owner","part","moving","studio_primitive","model","face_key"):
            if k in vars(one): setattr(many,k,getattr(one,k))
        return many


WORLD = Frame(np.eye(3),np.zeros(3))


def drawn(one):
    if not hasattr(one,"records"): return Frame(one.transform,one.position)
    rows = one.records[:,:12].reshape(-1,3,4)
    ids = one.ids if one.ids is not None else getattr(one,"rows",np.arange(one.count))
    return Frame(rows[:,:,:3],rows[:,:,3],ids)


def links(p):
    return {k:item["on"] for kind in ("objects","groups") for k,item in p.get(kind,{}).items() if "on" in item}


def check_links(p):
    from .ways import under, names
    known = names(p)+list(p.get("lamps",{}))
    parents = {k:next((q for q in reversed(chain) if isinstance(q,str)),None) for k,chain in p.get("layout",{}).items()}
    for key,name in links(p).items():
        parents[key],_ = under(name,known)
        if not parents[key]: fail(key,f"No object called {name}")
    for kind in ("lamps","views","volumes","camera"):
        for key,row in ({"camera":p["camera"]} if kind=="camera" else p.get(kind,{})).items():
            if "on" not in row: continue
            parent,_ = under(row["on"],known)
            if not parent: fail(key,f"No object called {row['on']}")
            if kind=="lamps" and key not in p["objects"]: parents[key] = parent
    for key in parents:
        chain = []
        while key:
            if key in chain: fail(key,"Attachment cycle: "+" on ".join([*chain[chain.index(key):],key]))
            chain.append(key)
            key = parents.get(key)


class Frames:
    def __init__(self, objects, links, roots=None, posed=None):
        self.objects,self.links,self.roots = objects,dict(links),dict(roots or {})
        self.copies,self.outer,self.active = {},{},[]
        self.posed,self.groups,self.parts = posed,{},{}
        if posed:
            for key,item in posed.get("groups",{}).items():
                self.roots[key] = Frame(*place(item))
            for key,chain in posed.get("layout",{}).items():
                for link in reversed(chain):
                    if isinstance(link,str):
                        if key not in self.links: self.groups[key] = link
                        break
                    r,t = link
                    numbers = posed.get("numbers",{}).get(key)
                    ids = None if len(r)==1 and not numbers else np.arange(len(r))
                    if numbers and all(n.isdigit() for n in numbers): ids = np.asarray(numbers,int)
                    self.copies[key] = Frame(r,t,ids)

    def parent(self, key):
        if key not in self.outer:
            if key in self.active:
                fail(key,"Attachment cycle: "+" on ".join([*self.active[self.active.index(key):],key]))
            self.active.append(key)
            try:
                frame = WORLD
                if key in self.parts: frame = self.parent(self.parts[key])
                elif key in self.links: frame = self.find(self.links[key])
                elif key in self.groups: frame = self.single(self.groups[key],"")
                self.outer[key] = frame.then(self.copies.get(key,WORLD))
            finally:
                self.active.pop()
        return self.outer[key]

    def find(self, name):
        if not isinstance(name,str) or not name: fail("object","Give on a name, such as hero.head")
        name = name.removesuffix(".*")
        if self.posed and "origins" in self.posed:
            from .ways import members,under,names
            root,detail = under(name,names(self.posed))
            many = members(self.posed,root) if root else []
            if detail.partition(".")[0].isdigit() and root in many:
                return self.single(root,detail)
            if len(many)>1 or many and root not in many:
                rows,ids = [],[]
                for k in many:
                    f = self.single(k,detail)
                    rows.append(f)
                    ids.extend(f.ids if f.ids is not None else self.posed["origins"][k][1][-1])
                return Frame(np.concatenate([f.R for f in rows]),np.concatenate([f.T for f in rows]),np.asarray(ids))
        key = name
        while key and key not in self.objects and key not in self.roots:
            key = key.rpartition(".")[0]
        if not key: fail(self.active[-1] if self.active else "object",f"No object called {name}")
        return self.single(key,name[len(key)+1:])

    def base(self,key):
        return self.roots[key] if key in self.roots else drawn(self.objects[key])

    def single(self,key,detail):
        number,_,rest = detail.partition(".")
        index = int(number) if number.lstrip("-").isdigit() else None
        if index is not None or number=="*": detail = rest
        if detail and key+"."+detail in self.objects:
            result = self.single(key+"."+detail,"")
            return result if index is None else result.select(key,index)
        outer = self.parent(key)
        one = self.objects.get(key)
        if detail:
            try: local = Frame(*joint(one,detail))
            except ValueError as e: fail(key,f"{key}.{detail}: {e}")
        elif one is not None and getattr(one,"follows_body",False):
            local = drawn(one).then(Frame(*one.mesh.origin_frame))
        else: local = self.base(key)
        result = outer.swarm(local) if hasattr(one,"records") and key not in self.roots else outer.then(local)
        return result if index is None else result.select(key,index)

    def apply(self, scene, keys, camera, lamps):
        # A camera and a lamp may have been written before the things they go with.
        for key in self.links: self.parent(key)
        if getattr(scene,"still",False) and (self.links or "on" in camera or self.posed is not None):
            scene.origins = {k:self.parent(k).then(self.base(k)) for k,o in self.objects.items() if not hasattr(o,"records")}
        if "on" in camera: self.find(camera.pop("on")).camera(camera)
        if lamps:
            scene.lamps = [row for i,lamp in enumerate(scene.lamps)
                           for row in (self.find(lamps[i]).lights(lamp) if i in lamps else [lamp])]
        if sources := getattr(scene,"sources",None):
            from .nature import add_volume
            for name,row in sources:
                frame = self.find(name)
                for R,T in zip(frame.R,frame.T):
                    add_volume(scene,scene.surface_time,frame=(R,T),**row)
        frames = [self.parent(key) for key in keys]
        for i,frame in enumerate(frames):
            scene.objects[i] = frame.put(scene.objects[i])
