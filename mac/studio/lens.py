"""How finely towns, hills and actors are cut hangs on the lens. Between two cuts of a film it is learned once how the camera
goes and where it asks for a new cut, always from the first moment on. So each time has its own lens, whatever was drawn before."""
import json

import numpy as np

from .crew import each
from .reel import Reader

LEAP = 16                                    # metres a camera may move before what is near it is cut anew


class Way(dict):
    """The lenses while a shot's way is learned. Every new cut is noted, and the town that already stands is what is asked for."""
    def __init__(self, built=()):
        super().__init__()
        self.built = dict(built)


class Asked(Way):
    """The lenses while one look is taken by itself. It notes what is asked for, in order, for whoever puts the looks together."""
    def __init__(self, built=()):
        super().__init__(built)
        self.asks = []


def undo(lenses):
    """A call that brings back the lenses as they are now."""
    held, built, asks = dict(lenses), dict(getattr(lenses, "built", ())), list(getattr(lenses, "asks", ()))

    def back():
        lenses.clear()
        lenses.update(held)
        if isinstance(lenses, Way): lenses.built = built
        if isinstance(lenses, Asked): lenses.asks = asks
    return back


def hold(lenses, key, eye, fov, pixels):
    """Whoever acts keeps the lens they were first seen with."""
    if isinstance(lenses, Asked): lenses.asks.append((hold, key, eye, fov, pixels))
    return lenses.setdefault(key, (eye, pixels, fov))


def view(lenses, key, eye, fov, pixels):
    if isinstance(lenses, Asked): lenses.asks.append((view, key, eye, fov, pixels))
    # Recut after a move big enough to bring a different block into the foreground.
    lens = tuple(eye), 2*np.tan(np.radians(fov*.5))/pixels
    old = lenses.get(key)
    if old and (lenses.get("still") or np.linalg.norm(eye-old[0]) < max(LEAP, .42*abs(eye[2])) and .78 < lens[1]/old[1] < 1.28): lens = old
    else: lenses[key] = lens
    return lenses.built.setdefault(key, old or lens) if isinstance(lenses, Way) else lens


class Looks(Reader):
    """Where the camera of a shot is at one time after another, and what it asked of the lenses, while everything stands as it was
    cut for these. Nothing is made for it, so every core can take some."""
    builds = True

    def __init__(self, shot, lenses):
        self.shot, self.lenses = shot, lenses

    def __reduce__(self):
        return type(self), (self.shot, self.lenses)

    def function(self, time):
        lenses = self.shot.sites["lenses"] = Asked(self.lenses)
        return self.shot.frame(time, still=True)[1], lenses.asks


class Places(Looks):
    """The camera with the place of each town."""
    def function(self, time):
        self.shot.sites["lenses"] = {**self.lenses, "still": True}
        return self.look(time)

    def look(self, time): return self.shot.look(time)


def walk(shot, times):
    """The camera at each of these times and at some between, where it is fast, and its lenses there with the camera they were made for."""
    way = Way(shot.sites.get("lenses", {}))
    look = Looks(shot, dict(way.built))
    seen, new = {}, sorted(times)
    while new:
        seen.update(zip(new, each(look, new)))
        rows = sorted(seen)
        new = [(a+b)/2 for a, b in zip(rows, rows[1:]) if b-a > .02 and np.linalg.norm(np.subtract(seen[b][0].eye, seen[a][0].eye)) > LEAP]
    shot.sites["lenses"], cameras, lenses, settled = way, {}, {}, None
    for t in sorted(seen):
        (camera, asks), before = seen[t], dict(way)
        for ask, *what in asks: ask(way, *what)
        if settled is None or any(way[k] is not before.get(k) for k in way): settled = camera
        cameras[t], lenses[t] = camera, (dict(way), settled)
    return cameras, lenses


class Heads(Places):
    """The camera with everybody's head: who it is, in what clothes, where it is and how tall they are."""
    def look(self, time):
        from .act import player
        from .crew import once
        camera, people = self.shot.people(time)
        rows = []
        for mesh, turn, at in people:
            if type(mesh.person) is not tuple: continue
            M, T, *_ = mesh.call[0](*mesh.call[1:], still=True)
            body = once(player, mesh.person[0])
            k = list(body.joints).index("head")
            rows.append((mesh.person, turn@(M[k]@body.joints["head"]+T[k])+at, body.who["height"]*.01*np.linalg.norm(turn[:, 2])))
        return camera, rows


SINGLE = 420                                 # dots a metre from where on single hairs show


def nearness(shot, person, time):
    """How finely the hair of somebody is drawn: 0 as single hairs, 1 as locks. It is the finest that any moment between two
    cuts asks for, wherever they walk and the camera goes, so it never changes in sight. Learned once, from looks at the camera
    and at bones."""
    pixels, way = getattr(shot, "piece_detail", None) or 1080, shot.data.get("look")
    _, lo, hi = shot.interval(time)
    known, key = shot.sites.setdefault("near", {}), (pixels, float(lo)) if not way else (pixels, float(time), json.dumps(way, default=str))
    if key not in known:
        if way: known.clear()                                         # somebody looks around, who may go anywhere next
        kept = shot.sites.get("lenses")
        look = Heads(shot, {**(kept or {}), "still": True})
        times = [time] if way else np.linspace(lo, hi, 2+int(4*(hi-lo))).tolist()
        try: looks = [look.function(times[0])]                                 # it may plan a flight, which the others then know
        finally:
            shot.sites.pop("lenses", None)
            if kept is not None: shot.sites["lenses"] = kept
        near = known[key] = {}
        for camera, rows in looks+each(look, times[1:]):
            for who, head, tall in rows:
                far = max(.01, np.linalg.norm(np.subtract(camera.eye, head))-.24*tall)
                near[who] = min(near.get(who, 1), int(pixels*tall/1.75/(2*np.tan(np.radians(camera.fov/2))*far) < SINGLE))
    return known[key].get(person, 0)


CLEAR = .5                                   # metres that whatever moves or is parked in a town keeps from the lens
PASS = .2                                    # and somebody who drives and steers round it, who may have a parked car on the other side


def passage(shot, town):
    """Every place the lens is in through the whole film as somebody in this town sees it, wherever the town itself goes. Rows of a
    second and a point, close enough together that nothing slips through between two of them. Learned once, from looks at the camera
    alone: every tenth of a second, at each cut and key, and halved wherever it does not go straight."""
    if "passage" not in shot.sites:
        shot.sites["passage"] = {}                                    # nothing is asked while it is being learned
        kept,end = shot.sites.get("lenses"),shot.data["duration"]
        try:
            cuts = np.array([cut["at"] for cut in shot.data.get("cuts",())],float)
            times = np.r_[np.linspace(0,end,2+int(10*end)),cuts,cuts-1e-6,[t for name,keys in shot.data.get("tracks",{}).items() if name.startswith(("camera","views","objects")) for t,*_ in keys]]
            times = np.unique(np.clip(times,0,end)).tolist()
            held = shot.sites["lenses"] = {**(kept or {}),"still":True}
            looks = [shot.look(times[0])]                             # what had no lens yet has one from here on, the same for all looks
            look = Places(shot,held)
            looks += each(look,times[1:])
            towns = list(dict.fromkeys(k for _,at in looks for k in at))
            def seen(t,look):
                eye,at = look
                # A town that is not there at a time is far away.
                return np.r_[t,np.ravel([np.linalg.solve(at[k][1],np.subtract(eye,at[k][0])) if k in at else np.full(3,1e6) for k in towns])]
            path = [seen(*q) for q in zip(times,looks)]
            spans = list(zip(path,path[1:]))
            while spans := [(a,c) for a,c in spans if c[0]-a[0]>.004]:
                # All that are still open at once, so every core has some.
                halves = [(a[0]+c[0])/2 for a,c in spans]
                rows = [seen(*q) for q in zip(halves,each(look,halves))]
                bent = [(a,m,c) for (a,c),m in zip(spans,rows) if abs(m-(a+c)/2).max()>.03]
                path += [m for _,m,_ in bent]
                spans = [q for a,m,c in bent for q in ((a,m),(m,c))]
            path.sort(key=lambda row: row[0])
        finally:
            shot.sites.pop("lenses",None)
            if kept is not None: shot.sites["lenses"] = kept
        path = np.array(path)
        long = np.diff(path[:,0])
        far = np.linalg.norm(np.diff(path[:,1:],axis=0).reshape(len(long),-1,3),axis=2).max(1,initial=0)
        far[long<=.004] = 0                                           # over a cut it goes nowhere
        steps = np.maximum(1,np.ceil(np.maximum(long*20,far/.4))).astype(int)
        path = np.vstack([*(a+(c-a)*np.arange(n)[:,None]/n for a,c,n in zip(path,path[1:],steps)),path[-1:]])
        shot.sites["passage"] = {k:path[:,[0,*range(3*i+1,3*i+4)]] for i,k in enumerate(towns)}
    return shot.sites["passage"].get(town)


def past(host):
    """The passage by this town, or nothing when there is no film."""
    rows = getattr(host,"passage",None)
    return np.zeros((0,4)) if rows is None else rows
