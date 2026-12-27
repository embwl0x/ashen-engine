"""How finely towns, hills and actors are cut hangs on the lens. Between two cuts of a film it is learned once how the camera
goes and where it asks for a new cut, always from the first moment on. So each time has its own lens, whatever was drawn before."""
import numpy as np

LEAP = 16                                    # metres a camera may move before what is near it is cut anew


class Way(dict):
    """The lenses while a shot's way is learned. Every new cut is noted, and the town that already stands is what is asked for."""
    def __init__(self, built=()):
        super().__init__()
        self.built = dict(built)


def view(lenses, key, eye, fov, pixels):
    # Recut after a move big enough to bring a different block into the foreground.
    lens = tuple(eye), 2*np.tan(np.radians(fov*.5))/pixels
    old = lenses.get(key)
    if old and (lenses.get("still") or np.linalg.norm(eye-old[0]) < max(LEAP, .42*abs(eye[2])) and .78 < lens[1]/old[1] < 1.28): lens = old
    else: lenses[key] = lens
    return lenses.built.setdefault(key, old or lens) if isinstance(lenses, Way) else lens


def walk(shot, times):
    """The camera at each of these times and at some between, where it is fast, and its lenses there with the camera they were made for."""
    way = shot.sites["lenses"] = Way(shot.sites.get("lenses", {}))
    cameras, lenses, left, last, settled = {}, {}, sorted(times, reverse=True), None, None
    while left:
        t, before = left.pop(), dict(way)
        camera = shot.frame(t, still=True)[1]
        if last is not None and t-last > .02 and np.linalg.norm(np.subtract(camera.eye, cameras[last].eye)) > LEAP:
            way.clear()
            way.update(before)
            left += t, (t+last)/2
            continue
        if settled is None or any(way[k] is not before.get(k) for k in way): settled = camera
        cameras[t], lenses[t], last = camera, (dict(way), settled), t
    return cameras, lenses


CLEAR = .5                                   # metres that whatever moves or is parked in a town keeps from the lens


def passage(shot):
    """Every place the lens is in through the whole film, as rows of a second and a point, close enough together that nothing
    slips through between two of them. Learned once, from looks at the camera alone, and halved wherever it does not go straight."""
    if "passage" not in shot.sites:
        shot.sites["passage"] = None                                  # nothing is asked while it is being learned
        kept,end = shot.sites.get("lenses"),shot.data["duration"]
        shot.sites["lenses"] = {**(kept or {}),"still":True}
        try:
            def seen(t): return np.array([t,*shot.eye(t)],float)
            rows = [seen(t) for t in np.linspace(0,end,2+int(2*end))]
            spans,path = list(zip(rows,rows[1:]))[::-1],[rows[0]]
            while spans:
                a,c = spans.pop()
                if (a[1:]!=c[1:]).any() and c[0]-a[0]>.004:
                    m = seen((a[0]+c[0])/2)
                    if np.linalg.norm(m-(a+c)/2)>.04:
                        spans += (m,c),(a,m)
                        continue
                path.append(c)
        finally:
            shot.sites.pop("lenses",None)
            if kept is not None: shot.sites["lenses"] = kept
        path = np.array(path)
        far = np.linalg.norm(np.diff(path[:,1:],axis=0),axis=1)
        far[np.diff(path[:,0])<=.004] = 0                             # over a cut it goes nowhere
        steps = np.maximum(1,np.ceil(np.maximum(np.diff(path[:,0])*20,far/.4))).astype(int)
        shot.sites["passage"] = np.vstack([*(a+(c-a)*np.arange(n)[:,None]/n for a,c,n in zip(path,path[1:],steps)),path[-1:]])
    return shot.sites["passage"]


def past(scene, host):
    """The passage as somebody in this town sees it, or nothing when there is no film."""
    rows = scene.passage() if getattr(scene,"passage",None) else None
    if rows is None: return np.zeros((0,4))
    return np.column_stack((rows[:,0],np.linalg.solve(host.transform,(rows[:,1:]-host.position).T).T))
