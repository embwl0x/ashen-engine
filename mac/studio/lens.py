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
