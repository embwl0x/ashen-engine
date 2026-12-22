"""Data-only shots. No evaluation of user code or paths."""
from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np

from ashen_core import Scene, Camera, Sun, Material
from .schema import check, Problem
from .world import geometry, Sparks


@dataclass(frozen=True)
class Surface(Material):
    emission: float = 0
    tag: float = 0


def sample(keys, t, smooth):
    if t <= keys[0][0]:
        return keys[0][1]
    for (start, a), (end, b) in zip(keys, keys[1:]):
        if t <= end:
            f = (t-start)/(end-start)
            if smooth:
                f = f*f*(3-2*f)
            return (np.asarray(a)*(1-f) + np.asarray(b)*f).tolist()
    return keys[-1][1]


def pose(data, time):
    if not 0 <= time <= data["duration"]:
        raise Problem("at", f"Choose seconds from 0 to {data['duration']}")
    out = deepcopy(data)
    out.setdefault("light", {})
    for name, keys in data.get("tracks", {}).items():
        dest = out
        *parts, field = name.split(".")
        for key in parts:
            dest = dest.setdefault(key, {})
        dest[field] = sample(keys, time, data.get("ease") == "smooth")
    return out


def direction(value, path):
    length = np.linalg.norm(value)
    if length < 1e-7:
        raise Problem(path, "Direction must have nonzero length")
    return value / length


def axes(data):
    view = data["camera"]
    return (np.subtract(view["eye"], view["target"]),
            np.array(data["light"].get("direction", Sun.direction)))


def check_axes(data):
    # Each interval is a line segment even with smooth timing. Detect a
    # camera passing through its target between keys, before scheduling a film.
    names = ("camera.eye", "camera.target", "light.direction")
    tracks = data.get("tracks", {})
    times = sorted({0, data["duration"], *(t for k in names for t, _ in tracks.get(k, []))})
    for a, b in zip(times, times[1:]):
        for field, x, y in zip(("camera.eye", "light.direction"), axes(pose(data, a)), axes(pose(data, b))):
            d = y-x
            if data.get("ease") == "smooth" and field == "camera.eye" and all(k in tracks for k in names[:2]):
                # Different key times give a cubic relative trajectory. Check
                # its stationary distances as well as both ends.
                samples = [axes(pose(data, a + f*(b-a)))[0] for f in (0, 1/3, 2/3, 1)]
                co = np.polynomial.polynomial.polyfit([0, 1/3, 2/3, 1], samples, 3)
                poly = sum(np.polynomial.Polynomial(c)**2 for c in co.T)
                for r in (0, 1, *poly.deriv().roots()):
                    if np.isreal(r) and 0 <= r.real <= 1:
                        direction(np.polynomial.polynomial.polyval(r.real, co), "$." + field)
            else:
                f = np.clip(-np.dot(x, d)/max(1e-20, np.dot(d, d)), 0, 1)
                direction(x + f*d, "$." + field)


class Shot:
    def __init__(self, data):
        check(data)
        check_axes(data)
        self.data = data
        self.meshes = {}
        self.routes = {}
        self.triangles = 0
        cache = {}
        for key, item in data["objects"].items():
            if item["shape"] == "person":
                from .person import Person, figure_triangles
                from .locomotion import plan_route
                route = plan_route(item.get("person",{}),f"objects.{key}.person")
                if route:
                    self.routes[key] = route
                figure = Person(item, data["materials"][item["material"]]["color"])
                self.meshes[key] = figure
                self.triangles += figure_triangles(item.get("person", {}).get("cut","swept"))
            else:
                signature = tuple(item.get(k) for k in ("shape", "seed", "count", "tube"))
                if signature not in cache:
                    cache[signature] = geometry(item)
                mesh = self.meshes[key] = cache[signature]
                self.triangles += len(mesh.normals)//3
            if self.triangles > 750000:
                raise Problem("$.objects." + key, "Reduce the scene to 750,000 triangles or fewer")

    def frame(self, time):
        p = pose(self.data, time)
        light = p["light"]
        sun = Sun(**{k: light.pop(k) for k in ("direction", "power", "color") if k in light})
        clouds, stars = light.pop("clouds", 0), light.pop("stars", 0)
        scene = Scene(sun=sun, surface_time=time, **light)
        scene.clouds, scene.stars = clouds, stars
        materials = {k: Surface(**m) for k, m in p["materials"].items()}
        for key, item in p["objects"].items():
            mesh = self.meshes[key]
            if isinstance(mesh, Sparks):
                mesh = mesh.at(time)
            if item["shape"] == "person":
                opts = item.get("person",{})
                holds = {}
                if opts.get("grasp"):
                    from .grasp import targets
                    from .sculpt import rotate
                    def transform(name):
                        prop = p["objects"][name]
                        matrix = rotate(*prop.get("rotation",()))*np.asarray(prop.get("scale",1))
                        return np.asarray(prop.get("position",[0,0,0])),matrix
                    holds = targets(opts["grasp"],time,transform,item.get("position",[0,0,0]),
                                    rotate(*item.get("rotation",())),item.get("scale",1))
                mesh = mesh.build(time,opts,holds)
            instance = scene.add(mesh, materials[item["material"]],
                                 **{k: item[k] for k in ("position","rotation","scale","casts_shadow") if k in item})
            if item["shape"] == "person":
                from .person import rig
                rig(instance)
        return scene, Camera(**p["camera"])


def bounds(instance):
    p = instance.mesh.positions @ instance.transform.T + instance.position
    return p.min(axis=0), p.max(axis=0)


def reframe(shot, subject, time, occupancy, aspect):
    """Fit a sphere around a subject, preserving the view direction."""
    subject, _, detail = subject.partition(".")
    if subject not in shot.meshes:
        raise Problem("subject", "Choose " + ", ".join(shot.meshes))
    scene, camera = shot.frame(time)
    item = scene.objects[list(shot.meshes).index(subject)]
    if detail:
        if not hasattr(item, "joints") or detail not in ("head","chest","left_hand","right_hand"):
            raise Problem("subject", "Use a whole object, PERSON.head, PERSON.chest, PERSON.left_hand or PERSON.right_hand")
        joints = item.joints
        centre = joints["head"].copy()
        if detail == "chest":
            centre = (centre + joints["chest"])*.5
        params = shot.data["objects"][subject].get("person",{})
        scale = np.linalg.norm(item.transform,axis=0).max()*params.get("height",1.75)/1.75
        radius = (.155 if detail=="head" else .31)*scale*(1+.2*params.get("style",0))
        if detail.endswith("_hand"):
            side = detail.split("_")[0]
            centre = joints[side+"_palm"]
            radius = .138*scale
    else:
        lo, hi = bounds(item)
        centre = (lo+hi)*.5
        points = item.mesh.positions @ item.transform.T + item.position
        radius = np.linalg.norm(points-centre, axis=1).max()
    slope = math.tan(math.radians(camera.fov/2)) * occupancy * min(aspect, 1)
    distance = max(radius + camera.near * 2, radius / math.sin(math.atan(slope)))
    if distance + radius >= camera.far:
        raise Problem("subject", "Reduce subject scale or increase camera FOV to fit inside the far plane")
    eye = centre + distance * direction(np.subtract(camera.eye, camera.target), "camera.eye")
    data = deepcopy(shot.data)
    for name in ("camera.eye", "camera.target", "camera.fov"):
        data.get("tracks", {}).pop(name, None)
    data["camera"] = dict(eye=eye.round(6).tolist(), target=centre.round(6).tolist(), fov=camera.fov)
    return data


def framing(shot, scene, camera, aspect):
    matrix = camera.matrix(aspect)
    report = {}
    for name, obj in zip(shot.meshes, scene.objects):
        p = obj.mesh.positions @ obj.transform.T + obj.position
        clip = p @ matrix[:, :3].T + matrix[:, 3]
        w = clip[:, 3:]
        state = "inside"
        if np.any(np.all(clip[:, :3] < -w, axis=0) | np.all(clip[:, :3] > w, axis=0)):
            state = "outside"
        elif np.any(np.abs(clip[:, :3]) > w):
            state = "partial"
        record = report[name] = {"frame": state}
        if hasattr(obj, "joints"):
            record["joints"] = {k:v.round(5).tolist() for k,v in obj.joints.items()}
            record["contacts"] = obj.contacts
            record["gait"] = obj.gait
            if obj.grasps:
                record["grasps"] = obj.grasps
        if w.min() > 1e-6:
            xy = clip[:, :2] / w * [.5, -.5] + .5
            record["box"] = np.concatenate((xy.min(0), xy.max(0))).round(3).tolist()
    return report
