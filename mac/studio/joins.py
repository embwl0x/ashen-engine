"""Local axes and origins for one sample. Resolve names before changing any of the objects."""
from zlib import crc32

import numpy as np

from .sculpt import rotate


def fail(name, why):
    from .schema import Problem
    raise Problem(name+".on", why)


def anchored(at,turn,pivot):
    """Put this local point at the given place."""
    return at-turn@pivot


def place(item):
    rot = item.get("rotation", ())
    turn = (np.asarray(rot,float) if np.shape(rot)==(3,3) else rotate(*rot)) * np.asarray(item.get("scale", 1))
    if item.get("shape")=="text": turn *= item.get("size",1)
    at = np.asarray(item.get("position", (0,0,0)), float)
    if "pivot" in item: at = anchored(at,turn,item["pivot"])
    return turn, at


def jointed(one, name):
    """The names of the joints of something that this one means."""
    from .focus import part
    return part(getattr(one,"joints",{}) or {},name)


def joint(one, name):
    from .person import rides
    joints,keys = getattr(one,"joints",{}) or {},jointed(one,name)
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


def surface(mesh):
    """All points of a mesh and its triangles. What bends counts as it is at rest, or it would sit elsewhere in every pose."""
    mesh = getattr(mesh,"rest",mesh)
    p = np.asarray(mesh.positions,float).reshape(-1,3)
    t = getattr(mesh,"corners",None)
    return p,(np.arange(len(p)) if t is None else np.asarray(t)).reshape(-1,3).astype(int)


def compose(R,T,r,t):
    """Every inner frame in each outer one, in draw order."""
    return ((R[:,None]@r).reshape(-1,3,3),
            (T[:,None]+(R[:,None]@t[...,None])[...,0]).reshape(-1,3))


def births(outer,inner):
    """A part starts over when it or any of its carriers starts over."""
    if outer is None: return inner
    if inner is None: return outer
    return np.column_stack((outer,inner))


def nested(outer,inner):
    from .ways import MOST
    if len(outer)*len(inner)>MOST: fail("copies",f"Use at most {MOST} nested copies")
    return (outer[:,None]*MOST+inner).ravel()


class Frame:
    chosen = False
    party = None

    def __init__(self, turn, at, ids=None, born=None):
        self.R = np.asarray(turn).reshape(-1,3,3)
        self.T = np.asarray(at).reshape(-1,3)
        self.ids,self.born = ids,born

    def then(self, other):
        if self is WORLD: return other
        if other is WORLD: return self
        ids = self.ids if other.ids is None else other.ids
        if self.ids is not None and other.ids is not None and not self.chosen:
            # Row numbers in nested copies are local to their outer copy.
            ids = nested(self.ids,other.ids)
        outer,inner = self.born,other.born
        if outer is not None and len(other.R)!=1: outer = np.repeat(outer,len(other.R),axis=0)
        if inner is not None and len(self.R)!=1: inner = np.tile(inner,(len(self.R),)+(1,)*(inner.ndim-1))
        frame = Frame(*compose(self.R,self.T,other.R,other.T),ids,births(outer,inner))
        frame.party = other.party or self.party
        if self.chosen and other.ids is None: frame.chosen = True
        return frame

    def point(self, p):
        return (self.R@np.asarray(p)[...,None])[...,0]+self.T

    def sources(self,owner):
        """Owner and local row of each copy, in the order the attachment sees them."""
        if hasattr(self,"rows"): return self.rows
        if hasattr(self,"hair"): return [q for q in self.hair[2].sources(owner) for _ in range(len(self.R)//len(self.hair[2].R))]
        return ((owner,getattr(self,"row",i)) for i in range(len(self.R)))

    def nearest(self, eye, offset=None):
        """An eye in the coordinates of the nearest copy, and the axes of that copy."""
        if not len(self.R): return WORLD.nearest(eye,offset)
        eyes = np.linalg.solve(self.R,(eye-self.T)[...,None])[...,0]
        if offset is not None: eyes -= offset
        i = np.linalg.norm(eyes,axis=1).argmin()
        return eyes[i],self.R[i]

    def eye(self, eye, offset=None): return self.nearest(eye,offset)[0]

    def select(self, name, i):
        rows = np.flatnonzero(self.ids==i) if self.ids is not None else []
        if len(rows)!=1: fail(name,f"No single copy {i} of {name}")
        frame = Frame(self.R[rows],self.T[rows])
        frame.party,frame.row = self.party,rows[0]
        if self.born is not None:
            # Keep its identity for motion, but the chosen copy carries any number of local rows.
            frame.ids,frame.born,frame.chosen = self.ids[rows],self.born[rows],True
        return frame

    def camera(self, camera):
        from .view import bearing,vertical
        if len(self.T)!=1: fail("camera","Choose one copy for the camera, such as birds.3")
        eye,target = camera["eye"],camera["target"]
        if camera.get("_spin") is None: camera["_spin"] = camera.get("roll",0)
        up = self.R[0]@vertical(eye,target,camera.get("roll",0))
        eye,target = tuple(self.point(eye)[0]),tuple(self.point(target)[0])
        camera.update(eye=eye,target=target,roll=bearing(eye,target,up))

    def lights(self, lamp):
        rows = np.broadcast_to(np.asarray(lamp,float),(len(self.R),4,4)).copy()
        rows[:,:2,:3] = rows[:,:2,:3]@self.R.transpose(0,2,1)+self.T[:,None]
        rows[:,0,3] *= np.cbrt(abs(np.linalg.det(self.R)))
        if lamp[3][3]!=-1:
            way = self.R@np.asarray(lamp[3][:3])
            rows[:,3,:3] = way/np.maximum(1e-9,np.linalg.norm(way,axis=1,keepdims=True))
        return rows if self.ids is None else rows[np.argsort(self.ids)]

    def swarm(self, local):
        if self.chosen or self.ids is None and len(self.R)==1: return self.then(local)
        if len(self.R)!=len(local.R): fail("swarm","Give one local pose per parent copy")
        born = births(self.born,local.born)
        frame = Frame(self.R@local.R,self.T+(self.R@local.T[...,None])[...,0],self.ids,born)
        frame.party = local.party or self.party
        return frame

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
            one.ids,one.born = frame.ids,frame.born
            return one
        if len(self.R)==1 and (self.ids is None or self.born is None and getattr(one,"follows_body",False)): return self.first(one)
        many = Swarm.of(one,self.R,self.T)
        many.ids,many.born = self.ids,self.born
        for k in ("known_as","owner","part","moving","studio_primitive","model","face_key","bulb","_float_party","_float_opts","body","thing"):
            if k in vars(one): setattr(many,k,getattr(one,k))
        return many


WORLD = Frame(np.eye(3),np.zeros(3))


def travel(opts,time):
    from .locomotion import travelled
    offset,turn,unit = travelled(opts,time)
    if opts.get("incline"): offset = offset*[1,1,0]
    return turn,offset*unit


def drawn(one):
    if not hasattr(one,"records"): return Frame(one.transform,one.position)
    rows = one.records[:,:12].reshape(-1,3,4)
    ids = one.ids if one.ids is not None else getattr(one,"rows",np.arange(one.count))
    return Frame(rows[:,:,:3],rows[:,:,3],ids,getattr(one,"born",None))


def members(scene,name):
    """The contents of a Python group, including nested groups but not later passengers."""
    return getattr(scene,"groups",{}).get(name)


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
    fasten = anchors = eye = laid = None
    walks,leads,painted = (),{},()                                            # leads: which thing each part is of that a shot adds in several
    lit = {}                                                                  # what each lamp is called, by its number

    def __init__(self, objects, links, roots=None, posed=None, make=None, time=0., moving=()):
        self.make,self.time = make,time
        self.moving = moving
        self.objects,self.links,self.roots = objects,dict(links),dict(roots or {})
        self.outer,self.active,self.heads = {},[],{}
        self.posed,self.parts = posed,{}
        if posed:
            self.lit = {i:"lamp "+key for i,key in enumerate(posed.get("lamps",{}))}
            for key,lamp in posed.get("lamps",{}).items():
                if key not in posed["objects"]:
                    self.roots[key] = Frame(np.eye(3),lamp["position"])
                    if "on" in lamp: self.links[key] = lamp["on"]
                if "on" in lamp:
                    self.roots["lamp "+key] = Frame(np.eye(3),lamp["position"])
                    self.links["lamp "+key] = lamp["on"]
                    if key not in posed["objects"]: self.leads = {**self.leads,key:"lamp "+key}

    def parent(self, key):
        if key not in self.outer:
            entry = self.time,key
            if entry in self.active:
                fail(key,"Attachment cycle: "+" on ".join(k for _,k in [*self.active[self.active.index(entry):],entry]))
            self.active.append(entry)
            try:
                frame = copies = WORLD
                if key in self.parts: frame = self.parent(self.parts[key])
                elif key in self.links:
                    frame = self.mount(self.links[key],key)
                    if hasattr(frame,"hair") or hasattr(frame,"wearers"):
                        if (whole:=self.whole(key))!=key: frame = self.parent(whole)
                        elif self.laid is not None: frame = self.set_in(key,frame)
                if self.posed:
                    for link in reversed(self.posed.get("layout",{}).get(key,())):
                        if isinstance(link,str):
                            if key not in self.links: frame = self.single(link,"")
                            break
                        r,t = link
                        numbers = self.posed.get("numbers",{}).get(key)
                        ids = None if len(r)==1 and not numbers else np.arange(len(r))
                        if numbers and all(n.isdigit() for n in numbers): ids = np.asarray(numbers,int)
                        copies = Frame(r,t,ids)
                self.outer[key] = frame.then(copies)
            finally:
                self.active.pop()
        return self.outer[key]

    def host(self,key):
        while key and key not in self.objects and key not in self.roots and not (self.posed and (key in self.posed["objects"] or key in self.posed.get("groups",{}))):
            key = key.rpartition(".")[0]
        whole,_,part = key.rpartition(".")
        return whole if part=="hair" and self.grown(whole) else key

    def grown(self,key):
        """Whether the part called hair is hair on a head, on which things go to a place. In a model it is a part like any other."""
        return getattr(getattr(self.objects.get(key+".hair"),"mesh",None),"headed",None) is not None

    def whole(self,key):
        """What goes along with something as one: the thing for each of its parts, and a lamp that shows for all that is on it."""
        whole = self.parts.get(key) or self.leads.get(key,key)
        return whole if key in self.parts or self.links.get(whole)==self.links.get(key) else key

    def head(self,key):
        """Whose hair it is, from all that is drawn of somebody."""
        from . import hairset
        if key not in self.heads:
            one = self.object(key) if self.make and key not in self.objects else self.objects[key]
            whole = list({id(o):o for o in [one,*(o for k,o in self.objects.items() if k.startswith(key+"."))]}.values())
            eye = None
            if self.eye is not None and not hasattr(one,"records"):
                frame = self.parent(key).then(drawn(one))
                eye = np.linalg.solve(frame.R[0],np.asarray(self.eye,float)-frame.T[0])
            try: self.heads[key] = one,hairset.head(whole,eye)
            except ValueError as e: fail(key,str(e))
        return self.heads[key]

    def hairs(self,key,words,thing=None,seed=0):
        """Spots in the hair of somebody, in the axes of its drawing, and what a thing there does to the hair."""
        from . import hairset
        found,sets = hairset.place(self.head(key)[1],words,thing,seed)
        if found is None: fail(key,f"Nothing of the head lies at {words or 'this spot'}. Choose one higher up")
        R,T = found
        return Frame(R,T,np.arange(len(R)) if len(R)>1 else None),sets

    def worn(self,hair,thing=None,seed=0):
        """The same in every copy of somebody. `hair` is whose, where in it, how each copy stands and which one was asked for."""
        local,sets = self.hairs(*hair[:2],thing,seed)
        frame = hair[2].then(local)
        frame.hair = hair
        return frame,sets

    def set_in(self,key,frame):
        """Lower all that goes along with `key` into the hair it is put on, of everybody who wears it, and note what that hair has to
        make room for. Only here is it settled where a thing in hair ends up. The scene tells whoever asks later, see `sunk` in apply."""
        from . import hairset
        thing = self.load(key)
        if thing is None: return frame
        *thing,borne = thing
        thing,rows = hairset.Thing(*thing),[]
        for k,one in getattr(frame,"wearers",[(None,frame)]):
            host,_,_,index = one.hair
            one,sets = self.worn(one.hair,thing,crc32(key.encode()))
            rows.append((k,one))
            if index is None: self.laid.setdefault(host,[]).extend(sets)      # copies share their hair, so one alone keeps it as it is
        if getattr(self.heads[host][1],"painted",False): self.painted += [(one,thing,R,T) for one,R,T in borne]
        self.sunk.append(key)
        return self.gathered(rows) if hasattr(frame,"wearers") else rows[0][1]

    def load(self,key):
        """The surface of everything that `key` carries, in its own frame, as points and triangles, and how each of it stands there."""
        def upon(k):
            for _ in range(64):
                if k==key: return True
                if (whole:=self.whole(k))!=k: k = whole
                elif k in self.links: k = self.host(self.links[k])
                else: k = next((q for q in reversed((self.posed or {}).get("layout",{}).get(k,())) if isinstance(q,str)),None)
                if not k: return False
        # It and all of its parts hang on the hair, and none of them may while it is measured.
        own = {k:self.links[k] for k in self.links if self.whole(k)==key}
        kept,self.outer,active,self.active,links = self.outer,{},self.active,[],self.links
        self.links = {k:name for k,name in links.items() if k not in own}
        try:
            p,t,n,borne = [],[],0,[]
            for one,k in {id(o):(o,k) for k,o in self.objects.items() if upon(k)}.values():
                if hasattr(one.mesh,"smoke"): continue
                q,f = surface(one.mesh)
                inner = self.parent(k).then(drawn(one))
                borne.append((one,inner.R[0],inner.T[0]))
                for R,T in zip(inner.R,inner.T):
                    p.append(q@R.T+T); t.append(f+n); n += len(q)
            return (np.concatenate(p),np.concatenate(t),borne) if n else None
        finally: self.outer,self.active,self.links = kept,active,links

    def mount(self,name,key,point=None):
        if self.fasten or self.anchors is not None:
            owner = self.host(name.removesuffix(".*"))
            if self.posed and "origins" in self.posed:
                from .ways import under,names
                owner = under(name,names(self.posed))[0] or owner
            owner = self.parts.get(owner,owner)
            if self.fasten and (frame:=self.fasten(name,key,owner)) is not None: return frame
        frame = self.find(name)
        if self.anchors is not None:
            if point is None: point = self.base(key).T[0]
            self.anchors[name,key] = owner,frame,frame.point(point)
        return frame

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
                return self.gathered([(k,self.single(k,detail)) for k in many])
        key = self.host(name)
        if not key: fail(self.active[-1][1] if self.active else "object",f"No object called {name}")
        return self.single(key,name[len(key)+1:])

    def gathered(self,frames):
        """One frame from those on copies that were split, in the order of their numbers."""
        ids,sources = [],[]
        for k,f in frames:
            sources.extend(f.sources(k))
            # A split outer copy no longer has a row number in its frame.
            order = self.posed["origins"][k][1]
            numbers = np.asarray(order[0])
            for inner in order[1:]: numbers = nested(numbers,inner)
            if hasattr(f,"hair") and len(f.R)>len(numbers): numbers = nested(numbers,np.arange(len(f.R)//len(numbers)))      # a row on each head
            ids.extend(numbers if len(numbers)==len(f.R) else f.ids)
        rank = np.argsort(ids)
        frame = Frame(np.concatenate([f.R for _,f in frames])[rank],np.concatenate([f.T for _,f in frames])[rank],np.asarray(ids)[rank])
        frame.rows = [sources[i] for i in rank]
        if all(hasattr(f,"hair") for _,f in frames): frame.wearers = frames
        return frame

    def object(self,key):
        if key not in self.objects:
            self.objects[key] = self.make(self,key)
        return self.objects[key]

    def base(self,key):
        if key in self.roots: return self.roots[key]
        if key in self.objects: return drawn(self.objects[key])
        if key in self.posed.get("groups",{}): return Frame(*place(self.posed["groups"][key]))
        item = self.posed["objects"][key]
        return Frame(*place(item))

    def origin(self,key):
        """The writing frame, before a walk, a model clip or a deed moves any part."""
        return self.parent(key).then(self.base(key))

    def single(self,key,detail):
        number,_,rest = detail.partition(".")
        index = None
        if number.startswith("-") or number.isdigit():
            if not number.removeprefix("-").isdecimal(): fail(key,f"Give a whole copy number, such as {key}.1")
            try: index = int(number)
            except ValueError: fail(key,"Give a shorter copy number")
        if index is not None or number=="*": detail = rest
        one = self.objects.get(key)
        if not detail and key in self.walks:
            result = self.parent(key).then(self.walks[key])
            return result if index is None else result.select(key,index)
        if self.make and key in self.posed["objects"]:
            item = self.posed["objects"][key]
            opts = item.get("person",{})
            if not detail and item["shape"]=="person" and not opts.keys() & {"do","rig"}:
                result = self.origin(key).then(Frame(*travel(opts,self.time)))
                return result if index is None else result.select(key,index)
            if detail or item["shape"]=="person" or key in self.moving: one = self.object(key)
        if detail and key+"."+detail in self.objects and not (detail=="hair" and self.grown(key)):
            result = self.single(key+"."+detail,"")
            return result if index is None else result.select(key,index)
        outer = self.parent(key)
        if (detail=="hair" or detail.startswith("hair.")) and not jointed(one,detail):
            one,_ = self.head(key)
            carrier = outer.swarm(drawn(one)) if hasattr(one,"records") and key not in self.roots else outer.then(drawn(one))
            if index is not None: carrier = carrier.select(key,index)
            return self.worn((key,detail[5:],carrier,index))[0]
        if detail:
            try: local = Frame(*joint(one,detail))
            except ValueError as e: fail(key,f"{key}.{detail}: {e}")
        elif one is not None and getattr(one,"follows_body",False):
            local = drawn(one).then(Frame(*one.mesh.origin_frame))
        else: local = self.base(key)
        result = outer.swarm(local) if hasattr(one,"records") and key not in self.roots else outer.then(local)
        result.party = getattr(one,"_float_party",result.party)
        return result if index is None else result.select(key,index)

    def pressed(self,host,sets):
        one,head = self.heads[host]
        if not sets or not head.pressed: return
        made = head.pressed(sets)
        if hasattr(head,"parts"):
            new = {id(a):b for a,b in zip(head.parts,made)}
            for k,o in self.objects.items():
                if k==host or k.startswith(host+"."): o.mesh = new.get(id(o.mesh),o.mesh)
        else: one.mesh = made

    def lit_with(self,one,thing,R,T):
        """Give a thing the light of the pictures of whom it is on. What shines, or has pictures or bones of its own, keeps what it has."""
        from . import hairset
        look = one.material
        if look.emission or look.matter or getattr(look,"transmission",0) or any(hasattr(one.mesh,k) for k in ("rest","paint","records","smoke")) or not hasattr(one.mesh,"positions"): return
        one.mesh = hairset.painted(one.mesh,look,thing,R,T)
        one.in_pieces = True                                           # it stays as it is, and no finer box or ball takes its place

    def hairy(self):
        """Whether anything is said to be in hair."""
        return any(".hair" in name for name in self.links.values())

    def apply(self, scene, keys, camera, lamps):
        if self.hairy():
            if getattr(scene,"still",False): scene.unsunk = True
            else:
                # Now all of it is there: things sink into hair by what they are, and hair makes room for them.
                self.outer,self.heads,self.laid,self.painted,self.sunk = {},{},{},[],[]
                if "on" not in camera: self.eye = camera["eye"]
        # A camera and a lamp may have been written before the things they go with.
        for key in list(self.links): self.parent(key)
        if getattr(scene,"still",False) and (self.links or "on" in camera or self.posed is not None):
            scene.origins = {k:self.origin(k) for k,o in self.objects.items() if not hasattr(o,"records")}
        view = self.mount(camera.pop("on"),None,camera["eye"]) if "on" in camera else WORLD
        if view is not WORLD: view.camera(camera)
        lights = {i:self.mount(name,i,scene.lamps[i][0][:3]) for i,name in lamps.items()}
        # A light in hair is where its bulb lies, or what else is on it.
        for i,key in (*self.lit.items(),*((getattr(o,"bulb",None),k) for k,o in self.objects.items() if self.whole(k)==k)):
            if i in lights and (hasattr(lights[i],"hair") or hasattr(lights[i],"wearers")): lights[i] = self.parent(key)
        glows = [(self.parent(name),rows) for name,rows in vars(scene).pop("carried_glows",())]
        sources = []
        for i,(name,row) in enumerate(getattr(scene,"sources",())):
            item = row["kind"] if isinstance(row.get("kind"),dict) else row
            sources.append((self.mount(name,("volume",i),item.get("pos",item.get("position",(0,0,0)))),row))
        frames = [self.parent(key) for key in keys]
        scene.riding = {key for key,frame in zip(keys,frames) if frame is not WORLD}
        if self.laid is not None: scene.sunk = {key:self.outer[key] for key in self.sunk}
        for host,sets in (self.laid or {}).items(): self.pressed(host,sets)
        for one,thing,R,T in self.painted: self.lit_with(one,thing,R,T)
        for i,frame in enumerate(frames):
            scene.objects[i] = one = frame.put(scene.objects[i])
            if frame.party and not hasattr(one,"_float_party"):
                one._float_party,one._float_opts = frame.party,None
        parties = {view.party,*(f.party for f in lights.values()),*(f.party for f,_ in glows+sources)}
        parties.discard(None)
        moves = {}
        if parties:
            from .nature import aboard
            moves = aboard(scene,parties,camera["eye"])
            if view.party in moves: moves[view.party].camera(camera)
        def carried(frame):
            return moves.get(frame.party,WORLD).then(frame)
        if lamps:
            placed, starts = [], []
            for i,lamp in enumerate(scene.lamps):
                starts.append(len(placed))
                placed.extend(carried(lights[i]).lights(lamp) if i in lights else [lamp])
            scene.lamps = placed
            for one in scene.objects:
                if not hasattr(one,"bulb"): continue
                first = starts[one.bulb]
                if hasattr(one,"records"):
                    # Frame.lights sorts lamps by id. The bulbs stay in draw order.
                    rows = np.arange(first,first+one.count)
                    if one.ids is not None: rows[np.argsort(one.ids)] = rows.copy()
                    one.bulb = rows
                else: one.bulb = first
        for frame,rows in glows:
            frame = carried(frame)
            placed = vars(scene).setdefault("glows",[])
            for lamp in rows: placed.extend(frame.lights(lamp))
        if sources:
            from .nature import add_volume
            for frame,row in sources:
                frame = carried(frame)
                for R,T in zip(frame.R,frame.T):
                    add_volume(scene,scene.surface_time,frame=(R,T),**row)
