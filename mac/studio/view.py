"""The camera of Ashen Core, which can also lean to a side."""
from bisect import bisect_right
from dataclasses import dataclass, field, replace
import math

import numpy as np

import ashen_core
from ashen_core.scene import view_matrix


def near_plane(away):
    """Leave room in front of the subject without spending distant depth precision on empty space."""
    return min(ashen_core.Camera.near, max(1e-5, .03*float(away)))


def carry(a,b,up):
    # Parallel transport by the shortest turn from a to b.
    return up-(a+b)*((up@b)/max(1e-12,1+a@b))


def bearing(eye,target,up):
    right,level = view_matrix(eye,target)[:2,:3]
    return float(np.degrees(np.arctan2(right@up,level@up)))


def vertical(eye,target,roll):
    right,level = view_matrix(eye,target)[:2,:3]
    r = np.radians(roll)
    return right*np.sin(r)+level*np.cos(r)


def follow(shot,time,view,camera,read,keys=()):
    """Fixed stations from the cut, never from the previous frame. Stay level until a tilt reaches a pole."""
    from .scene import Shot
    _,lo,hi = Shot.interval(shot,time)
    hi = min(hi,math.nextafter(shot.data["duration"],-math.inf))
    paths = vars(shot).setdefault("_paths",{})
    key = view,lo,hi
    if key not in paths:
        times = sorted({lo,hi,*(t for t in np.arange(lo,hi,.25) if t<hi),*(t for t in keys if lo<t<hi)})
        paths[key] = times,[],[]
    times,axes,ups = paths[key]
    missed = set()
    while len(axes)<len(times) and (not axes or times[len(axes)-1]<=time):
        t = times[len(axes)]
        try:
            q = camera if t==time else read(float(t))
            _,level,b = view_matrix(q["eye"],q["target"])[:3,:3]
        except Exception:
            if t==time: raise
            # Skip an unavailable probe, including when subdivision asks for it again.
            missed.add(times.pop(len(axes)))
            continue
        up = None
        if axes:
            a = axes[-1]
            up = ups[-1]
            # Resolve fast tilts between stations without mistaking a pan for a pole crossing.
            mid = (times[len(axes)-1]+t)/2
            step = np.linalg.norm(a-b)
            if step>.04 and (up is not None or min(np.linalg.norm(a[:2]),np.linalg.norm(b[:2]))<step+.045) and t-mid>1e-6 and mid not in missed:
                times.insert(len(axes),mid)
                continue
            if up is None and abs(b[2])>.999:
                up = ups[-1] = np.cross(a,np.cross([0,0,1],a))
                up /= np.linalg.norm(up)
            if up is not None:
                up = carry(a,b,up)
                up /= np.linalg.norm(up)
        elif abs(b[2])>.999: up = level
        axes.append(b)
        ups.append(up)
    j = bisect_right(times,time)-1
    if j>=0 and ups[j] is not None:
        eye,target = camera["eye"],camera["target"]
        up = carry(axes[j],view_matrix(eye,target)[2,:3],ups[j])
        camera["_spin"] = camera.get("roll",0)
        camera["roll"] = camera["_spin"]+bearing(eye,target,up)


@dataclass(frozen=True)
class Camera(ashen_core.Camera):
    roll: float = 0                                    # degrees. Above zero it leans to the right, as in a right turn
    _spin: float = field(default=None,kw_only=True)     # authored turns before carrying or mounting the camera

    @classmethod
    def aimed(cls, eye, target, fov=45, near=None, far=250, roll=0, *, _spin=None):
        if near is None:
            near = near_plane(np.linalg.norm(np.subtract(eye, target)))
        return cls(eye, target, fov, near, far, roll, _spin=_spin)

    @property
    def spin(self):
        return self.roll if self._spin is None else self._spin

    def between(self, other, k):
        mix = lambda a,b: (1-k)*np.asarray(a,float)+k*np.asarray(b,float)
        eye,target = tuple(mix(self.eye,other.eye)),tuple(mix(self.target,other.target))
        roll = float(mix(self.roll,other.roll))
        if self._spin is not None or other._spin is not None:
            def base(c): return vertical(c.eye,c.target,c.roll-c.spin)
            roll = float(mix(self.spin,other.spin))+bearing(eye,target,mix(base(self),base(other)))
        return replace(self,eye=eye,target=target,fov=float(mix(self.fov,other.fov)),roll=roll)

    def matrix(self, aspect):
        whole = super().matrix(aspect)
        if not self.roll:
            return whole
        if not np.isfinite(self.roll):
            raise ValueError("Choose a camera roll in degrees")
        c, s = np.cos(np.radians(self.roll)), np.sin(np.radians(self.roll))
        whole[:2] = [c*whole[0]-s/aspect*whole[1], s*aspect*whole[0]+c*whole[1]]
        return whole

