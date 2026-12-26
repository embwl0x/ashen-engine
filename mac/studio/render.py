"""Preview and stream the same camera samples through the selected renderer."""
from bisect import bisect_right
from contextlib import closing, redirect_stderr, redirect_stdout, suppress
from copy import copy
from itertools import combinations
from functools import lru_cache
import io
import sys
import json
import os
import re
import shutil
from pathlib import Path
import tempfile
from time import perf_counter, thread_time

import numpy as np
from PIL import Image
from ashen_core import Renderer, save_png
from encode import stream
from .audio import soundtrack
from .crew import Machine, Unfit, flow
from . import sound
from .direct import Script
from .live import Live
from .scene import Shot, framing
from .schema import Problem
from .quality import resolve
from .sculpt import triangle_count
from .surfaces import Refinement

ROOT = Path(__file__).resolve().parents[2]
TAKES = ROOT / "takes"
SIZES = {"draft": (640, 360), "hd": (1280, 720), "full": (1920, 1080), "4k": (3840, 2160)}
EXACT = r"([1-9]\d{1,3})x([1-9]\d{1,3})"
SIZE = {"type": "string", "pattern": "^("+"|".join(SIZES)+"|"+EXACT+")$", "description": ", ".join(SIZES)+", or exact pixels such as 1080x1350"}


def dimensions(data, size):
    if size not in SIZES:
        w, h = map(int, re.fullmatch(EXACT, size).groups())
        if w % 2 or h % 2 or not (64 <= w <= 8192 and 64 <= h <= 8192):
            raise Problem("size", "Give a size as WIDTHxHEIGHT with even numbers from 64 to 8192")
        return w, h
    w, h = SIZES[size]
    return {"portrait": (h, w), "square": (h, h), "wide": (w, h)}[data.get("aspect", "wide")]


def cast(poses):
    """The poses of one exposure with the same things in each. A named thing, or a copy with
    an id, that comes or goes in between holds still where it was seen."""
    lists = []
    for scene, _ in poses:
        plain, named = 0, {}
        for obj in scene.objects:
            key = getattr(obj, "known_as", None)
            if key is None:
                key, plain = plain, plain+1
            named[key] = obj
        lists.append(named)
    if any(list(one) != list(lists[0]) for one in lists):
        if len({sum(isinstance(k, int) for k in one) for one in lists}) > 1:
            return poses                                                    # nobody can tell which one is new
        for before, after in combinations(lists, 2):
            if before.keys()-after.keys() and after.keys()-before.keys():
                raise ValueError("named objects replace one another")         # holding both would draw them on top of each other
        order = list(lists[0])
        for one in lists[1:]:
            at = 0
            for key in one:
                if key in order:
                    at = order.index(key)+1
                else:
                    order.insert(at, key)
                    at += 1
        lists = [{k: one[k] if k in one else next(o[k] for o in lists if k in o) for k in order} for one in lists]
    changed = [list(one.values()) for one in lists]
    for k, crowd in enumerate(zip(*changed)):
        ids = [getattr(o, "ids", None) for o in crowd]
        if any(i is None for i in ids) or all(np.array_equal(ids[0], i) for i in ids[1:]):
            continue
        every = np.unique(np.concatenate(ids))
        for one, part in zip(changed, joined(crowd, ids, every)):
            one[k] = part
    out = []
    for (scene, camera), objects in zip(poses, changed):
        scene = copy(scene)
        scene.objects = objects
        out.append((scene, camera))
    return out


def joined(crowd, ids, every):
    """The same swarm in several poses, each with every copy that is in any of them."""
    places, middle = [np.searchsorted(every, i) for i in ids], len(crowd)//2
    always = np.sum([np.isin(every, i, assume_unique=True) for i in ids], axis=0) == len(crowd)
    balls = all(getattr(o, "balls", None) is not None for o in crowd)
    fields = ["records", "reach"]+["balls"]*balls
    # Where a copy that is not in all of them stands: as the middle pose has it, if it does.
    still = {k: np.empty((len(every), *getattr(crowd[0], k).shape[1:]), getattr(crowd[0], k).dtype) for k in fields}
    for one, there in sorted(zip(crowd, places), key=lambda p: p[0] is crowd[middle]):
        for k in fields:
            still[k][there] = getattr(one, k)
    for one, own in zip(crowd, places):
        whole, stays = copy(one), always[own]
        for k in fields:
            field = still[k].copy()
            field[own[stays]] = getattr(one, k)[stays]
            setattr(whole, k, field)
        whole.ids, whole.count = every, len(every)
        whole.low, whole.high = np.min([o.low for o in crowd if o.count], axis=0), np.max([o.high for o in crowd if o.count], axis=0)
        yield whole


def bend(opening, middle, closing, u, height):
    """What moves too far off a line between two poses to blend them, or nothing.

    The pose at u must land within a pixel of the blend. Fast spins, sharp
    turns, flashing lamps and changing geometry do not, and need a pose for every sample.
    """
    (a, ca), (m, cm), (b, cb) = opening, middle, closing
    off = lambda x, y, z: np.asarray(y, float)-(1-u)*np.asarray(x, float)-u*np.asarray(z, float)
    called = lambda o, k: getattr(o, "known_as", None) or f"object {k+1}"
    reach = lambda p: np.sqrt((np.asarray(p)**2).sum(axis=-1).max(initial=0))
    if not len(a.objects) == len(m.objects) == len(b.objects):
        return "things come and go without a name"
    eye, target = np.asarray(cm.eye, float), np.asarray(cm.target, float)
    pixels = height/(2*np.tan(np.radians(cm.fov)/2))
    drift = reach(off(ca.eye, cm.eye, cb.eye))+reach(off(ca.target, cm.target, cb.target))
    if drift*pixels > np.linalg.norm(target-eye) or abs(off(ca.fov, cm.fov, cb.fov))*height > cm.fov:
        return "the camera turns sharply"
    if abs(off(ca.roll, cm.roll, cb.roll))*height > 57:                    # a corner that would land a dot away
        return "the camera rolls sharply"
    p, q, r = (np.asarray(getattr(s, "lamps", ()), float).reshape(-1, 4, 4) for s in (a, m, b))
    if not len(p) == len(q) == len(r):
        return "lamps come and go"
    if len(q):
        between = (1-u)*p+u*r
        between[:, 3, :3] /= np.maximum(1e-9, np.linalg.norm(between[:, 3, :3], axis=1, keepdims=True))
        away = np.maximum(np.linalg.norm(q[:, :2, :3]-eye, axis=2), cm.near)
        brightest = np.maximum(np.maximum(p, r), q)[:, 2, :3].max(axis=1, keepdims=True)
        wrong = np.abs(q-between)
        if ((np.linalg.norm(wrong[:, :2, :3], axis=2)*pixels > away).any() or (wrong[:, 2, :3] > .02*brightest).any()
                or (np.linalg.norm(wrong[:, 3], axis=1)*pixels > 1).any()):
            return "a lamp moves or flashes"
    for k, (x, y, z) in enumerate(zip(a.objects, m.objects, b.objects)):
        if not hasattr(x, "records") == hasattr(y, "records") == hasattr(z, "records"):
            return f"{called(y, k)} changes its kind"
        if hasattr(y, "records"):
            if not x.count == y.count == z.count:
                return f"{called(y, k)} comes and goes. Give its copies ids"
            move = off(x.records[:, :12], y.records[:, :12], z.records[:, :12]).reshape(-1, 3, 4)
            size, place = reach(y.mesh.positions), y.records[:, 3:12:4]
        else:
            move = np.column_stack((off(x.transform, y.transform, z.transform),
                                    off(x.position, y.position, z.position)))[None]
            size, place = reach(y.mesh.positions) if np.abs(move[0, :, :3]).max() > 1e-9 else 0, np.asarray(y.position)[None]
        # A thing that sets off or lands in between is early or late along its own way, which only shifts
        # the light within its streak. What leaves that way is what shows.
        way = z.records[:, 3:12:4]-x.records[:, 3:12:4] if hasattr(y, "records") else np.subtract(z.position, x.position, dtype=float)[None]
        long = np.linalg.norm(way, axis=1, keepdims=True)
        way = way/np.maximum(long, 1e-12)
        along = np.clip((move[:, :, 3]*way).sum(axis=1, keepdims=True), -.25*long, .25*long)
        gap = np.linalg.norm(move[:, :, 3]-along*way, axis=1)+size*np.linalg.norm(move[:, :, :3], axis=(1, 2))
        if x.mesh is not y.mesh or y.mesh is not z.mesh:
            p, q, r = (o.mesh.positions for o in (x, y, z))
            if not p.shape == q.shape == r.shape:
                return f"{called(y, k)} changes its mesh"
            gap = gap+reach(off(p, q, r) @ y.transform.T)
        away = np.maximum(np.linalg.norm(place-eye, axis=1)-size, cm.near)
        # A pixel, and for what draws a long streak across the picture a small part of its length.
        turned = (z.records[:, :12]-x.records[:, :12]).reshape(-1, 3, 4)[:, :, :3] if hasattr(y, "records") else np.subtract(z.transform, x.transform)[None]
        sight = place-eye
        sight = sight/np.maximum(np.linalg.norm(sight, axis=1, keepdims=True), 1e-9)
        past = way*long-np.subtract(cb.eye, ca.eye)
        travel = np.linalg.norm(past-(past*sight).sum(axis=1, keepdims=True)*sight, axis=1)+size*np.linalg.norm(turned, axis=(1, 2))
        if (stray := (gap-.03*travel)*pixels > away).any():
            return f"{called(y, k)} jumps or spins fast"+(f" ({int(stray.sum())} of {len(stray)} copies)" if len(stray) > 1 else "")
    return None


def falling(scene,camera):
    """Wrap a wind-borne volume round the lens, keeping each drop on its own path."""
    from .swarm import Swarm,turns
    w,t = scene.world,scene.surface_time
    cold = w["temperature"]<=0
    v = np.array([*w["wind"],-1.3 if cold else -11])
    rng = np.random.default_rng(316)
    points = rng.uniform(-16,16,(round(w["rain"]*32000),3))
    eye = np.asarray(camera.eye)
    p = eye+(points+t*v-eye+16)%32-16
    d = p-eye
    ray = np.subtract(camera.target,eye)
    keep = (d@ray>np.linalg.norm(ray)*.54*np.linalg.norm(d,axis=1))&(np.linalg.norm(d,axis=1)>.7)
    p = p[keep]
    if cold: p[:,0] += .16*np.sin(p[:,2]*2+points[keep,1])
    turn = turns([v[1],-v[0],0],np.arctan2(np.linalg.norm(v[:2]),-v[2]))
    if cold: turn = turn@turns([1,1,0],points[keep,2]+t*2)
    size = rng.uniform(.004,.014,len(points))[keep] if cold else (.002,.002,.063)
    part = Swarm(drop(),p,turn,size,color="#d8e1ef",
                 shadow=False,traced=False,emission=.18 if cold else .29,ids=np.flatnonzero(keep))
    part.owner = part.known_as = "snow" if cold else "rain"
    scene.objects.append(part)


@lru_cache
def drop():
    from .world import settle
    from ashen_core import triangles
    return settle(triangles(np.vstack((np.eye(3),-np.eye(3))),[[i,j,k] for i in (0,3) for j in (1,4) for k in (2,5)]))


def drawn(o):
    return o.drawn if hasattr(o,"drawn") else triangle_count(o.mesh)*getattr(o,"count",1)


def prepare(shot, plan):
    """Choose the cut of the pieces before planning any flight or sound."""
    height = plan["internal"][1] if plan["geometry"]=="auto" else None
    if isinstance(shot, Script):
        if getattr(shot,"piece_detail",None)!=height:
            shot.flights.clear()
        shot.piece_detail = height
    elif not hasattr(shot,"flights") or shot.actions and shot.piece_detail!=height:
        shot.direct(height)


class Drawing:
    """One shot at one size. Call it with a time to start a frame, and call what it gives back for the pixels.
    It is work for the crew, see there. A copy in another process gives the same pixels, and proves it with a frame drawn here."""
    ahead = 3                                    # frames under way at once
    opening = 0.                                 # seconds the first look at the world took
    first = proof = None
    helping = False

    def __init__(self, shot, plan, settings, size, name="full", *, action="render", report=None, reusable=None, running=False, draft=False, renderer_type=Renderer):
        """`running` says that frames are asked for one after another, so each can share its poses with the next. A `draft`
        may be a few pixels off where something curves."""
        self.running, self.draft = (running or draft) and hasattr(renderer_type, "sweep"), draft
        self.passed, self.alone, self.bent = {}, 0, 0
        self.paths, self.lenses, self.next_pose = {}, {}, None
        # What a film tells about itself, by the second, so that it is the same whoever drew which frame.
        self.weather, self.framed, self.held, self.slow, self.counts = self.facts = {}, {}, {}, {}, {}
        self.shot, self.plan, self.size, self.action = shot, plan, size, action
        self.run, self.bytes = 8 if running else 1, size[0]*size[1]*3
        self.report = {} if report is None else report
        self.reusable = getattr(shot,"static",False) if reusable is None else reusable
        self.duration = shot.data["duration"]
        prepare(shot,plan)
        self.keys = sorted({t for keys in shot.data.get("tracks",{}).values() for t,_ in keys})
        self.refine = Refinement(shot.data, plan["internal"][1]) if plan["geometry"] == "auto" else None
        self.frozen, self.near, self.laid, self.cut = None, {}, {}, 0.
        self.made = dict(settings=settings, name=name, action=action, reusable=self.reusable, running=running, draft=draft, renderer_type=renderer_type)
        self.renderer = renderer_type(*size, 1024 if name == "draft" else 3072 if max(size) > 2600 else 2048,
                                      source=shot.source if isinstance(shot, Script) else None, **settings)
        if hasattr(renderer_type, "worked"): self.chip = renderer_type.worked
        self.chained = self.running              # whether a frame hangs on those before it, back to the start of its run. See follow
        self.report["shader"] = self.renderer.shader_sha256

    def __enter__(self):
        self.renderer.__enter__()
        return self

    def __exit__(self, *problem):
        return self.renderer.__exit__(*problem)

    # What the crew asks of a work.

    def __reduce__(self):
        shot = self.shot
        if shot.sites.get("lenses") and not self.lenses:
            raise Unfit("How a town is cut hangs on the frame before")
        source = (shot.build.__globals__["__file__"], shot.text, shot.data) if isinstance(shot, Script) else shot.written
        sites = {k: shot.sites[k] for k in ("lenses", "route") if k in shot.sites}
        return reopened, (source, self.plan, self.size, self.made, dict(paths=self.paths, lenses=self.lenses, first=self.first), sites)

    def open(self):
        self.__enter__()
        self(self.first)()                       # builds the world and the shaders before anybody waits for them
        for some in self.facts: some.clear()

    def close(self):
        self.__exit__(None, None, None)

    def expect(self, times):
        """Survey the first cut. Gives the seconds of a core one more look at the world takes."""
        self.first = times[0]
        return self.survey(*self.within(times[0]))

    def tell(self):
        if not self.helping:
            return self.proof
        self.counts[os.getpid()] = self.counted()
        out = [dict(some) for some in self.facts]
        for some in self.facts: some.clear()
        return out

    def hear(self, news):
        if not self.helping:
            for mine, some in zip(self.facts, news): mine.update(some)
        else:
            time, pixels = news
            off = np.abs(self(time)().astype("i4")-pixels)          # rays may round the last bit another way each time
            if (off > np.iinfo(pixels.dtype).max/100).mean() > 1e-5:
                raise Unfit("The same moment looks different in another process")
            for some in self.facts: some.clear()

    def counted(self):
        return {k: v for k, v in self.renderer.device.items() if k in ("geometry_packs", "geometry_reuses", "acceleration_builds", "ray_pass_frames")}

    def finish(self):
        """Put what all frames told into the report."""
        report, self.counts[os.getpid()] = self.report, self.counted()
        for (time, name), grasps in sorted(self.held.items(), key=lambda h: h[0]):
            from .grasp import summarize
            summarize(report, name, grasps, time)
        if self.slow:
            why = [w for _, w in sorted(self.slow.items())]
            report["posed_per_sample"] = {"frames": len(why), "because": {w: why.count(w) for w in dict.fromkeys(why)}}
        report["device"] = {**self.renderer.device, **{k: sum(c.get(k, 0) for c in self.counts.values()) for k in self.counted()}}

    def pose_at(self, time):
        shot, report = self.shot, self.report
        if self.cut in self.lenses:
            # Start each recut from the same surveyed lens, even on a seek.
            views = self.lenses[self.cut]
            shot.sites["lenses"] = views[min(views,key=lambda t: abs(time-t))].copy()
        if self.frozen is not None:
            return self.seen(*shot.frame(time,self.frozen))
        scene, camera = shot.frame(time)
        self.words = getattr(scene, "titles", ())
        if self.action=="render":
            for name,obj in zip(shot.meshes,scene.objects):
                if getattr(obj,"grasps",None):
                    self.held[round(time,6),name] = obj.grasps
        info = self.refine.apply(scene, shot.meshes) if self.refine else None
        if self.reusable:
            scene._static_token = object()
            self.frozen = scene
        scene, camera = self.seen(scene, camera)
        if "triangles" not in report:
            report.update(triangles=sum(drawn(o) for o in scene.objects),
                          objects=sum(getattr(o,"count",1) for o in scene.objects))
            if info:
                report["geometry"] = info
        return scene, camera

    def seen(self, scene, camera):
        """Sculptures as finely as the picture can show them."""
        if getattr(scene,"daylight",0):
            scene = copy(scene)
            towns = [(*town.origin,town.mesh.size) for town in getattr(scene,"towns",{}).values()]
            sky = scene.atmosphere = np.vstack((scene.atmosphere,towns)).astype("f4") if towns else scene.atmosphere.copy()
            if self.plan.get("manual_exposure"): sky[6,3] = -1
            sky[10,:2] = len(towns),self.cut
        growing = any(hasattr(o.mesh,"rule") or getattr(o,"covered",False) for o in scene.objects)
        state = getattr(scene,"world",{})
        rain = state.get("rain")
        if state and self.action=="render" and (getattr(scene,"outdoors",False) or self.plan.get("sound")):
            # The solid angle of nearby roofs gives the low patter under the hiss of rain.
            roofs = 0.
            if rain and state["temperature"]>0:
                for o in scene.objects:
                    if hasattr(o.mesh,"roofs") and len(q:=o.mesh.roofs):
                        d = q[:,:3] @ o.transform.T + o.position - camera.eye
                        roofs += np.sum(q[:,3]/(1+(d*d).sum(1)))
            self.weather[scene.surface_time] = (rain if state["temperature"]>0 else 0,
                min(1,float(np.linalg.norm(state["wind"]))/9),state["snow"],state["wet"],roofs/(1+roofs))
        if not self.refine and not growing and not rain:
            return scene, camera
        objects = scene.objects
        scene = copy(scene)
        scene.objects = list(objects)
        if rain: falling(scene,camera)
        if growing:
            from .grow import seen
            # A previous camera's extra trees can block rays on a seek.
            if self.paths.get(self.cut):
                for o in scene.objects:
                    if hasattr(o.mesh,"rule") and hasattr(o,"view"): o.view.pop("keep",None)
            seen(scene,camera,self.size[0]/self.size[1],self.plan["internal"][1])
        if self.refine: self.refine.seen(scene, camera, self.near)
        if getattr(scene, "_static_token", None) is not None:                  # what stands still is laid out once for each way it is cut
            scene._static_token = self.laid.setdefault(tuple(id(o.mesh) for o in scene.objects), object())
        return scene, camera

    def __call__(self, t):
        self.words = ()
        if self.running and round(t*self.plan["fps"]) % self.run == 0:
            self.alone = self.bent = 0           # what follows must not hang on frames another process may have drawn
        pixels = self.start(t)
        words = self.words

        def whole():
            out = pixels()
            if words:
                from .titles import over
                out = over(out, words)
            if not self.running or round(t*self.plan["fps"]) % self.run == 0:
                self.proof = t, out
            return out
        return whole

    def within(self, t):
        return self.shot.interval(t)[1:] if self.shot.data.get("cuts") else (0., self.duration)

    def survey(self, lo, hi):
        """Learn how the camera and its cuts of a town run between two cuts. Gives the seconds one moment of it took after the first."""
        shot, self.cut = self.shot, lo
        if self.plan.get("subframes",1)<2 or not getattr(self.renderer,"surface_light",False) or lo in self.paths:
            return 0.
        shot.sites.pop("lenses",None)
        began = perf_counter()
        here = self.pose_at(lo)
        self.opening, cpu = perf_counter()-began, thread_time()
        scene,camera = here
        self.paths[lo], times = [], [lo]
        if getattr(scene,"daylight",0) or len(getattr(scene,"lamps",())):
            times = sorted(set(np.linspace(lo,hi,2+int((hi-lo)*2))) | {k for k in self.keys if lo<k<hi})
            from .urban import Way
            views,shot.sites["lenses"] = {},Way(shot.sites.get("lenses",{}))
            for k in times:
                v = camera if k==lo else shot.frame(k)[1]
                if shot.sites.get("lenses"): views[k] = shot.sites["lenses"].copy()
                self.paths[lo].append((*v.eye,2*np.tan(np.radians(v.fov/2))/self.plan["internal"][1]))
            if views: self.lenses[lo] = views
            self.next_pose = lo,here
            self.chained &= bool(shot.data.get("cuts"))
        return (thread_time()-cpu)/len(times)

    def start(self, t):
        shot, renderer, pose_at, (w, h) = self.shot, self.renderer, self.pose_at, self.size
        self.near = {}
        total = self.plan.get("subframes",1)
        interval = self.plan.get("shutter_seconds",0)
        preview = self.action == "preview"
        lo,hi = self.within(t)
        self.cut = lo
        if total>1 and getattr(renderer,"surface_light",False):
            fps = self.plan["sampling_fps"]
            self.survey(lo,hi)
            self.near = {}
            if self.paths[lo]:
                here = self.next_pose[1] if self.next_pose and abs(t-self.next_pose[0])<1.e-10 else pose_at(t)
                scene,camera = here
                if scene.objects and (getattr(scene,"daylight",0) or len(getattr(scene,"lamps",()))):
                    if preview: self.framed[t] = framing(shot,scene,camera,w/h)
                    then = min(hi,(round(t*fps)+1)/fps if abs(t*fps-round(t*fps))<1.e-8 else t+1/fps) if interval else t
                    self.near = {}
                    later = pose_at(then) if then>t else here
                    self.next_pose = then,later
                    self.words = getattr(scene,"titles",())
                    return renderer.shutter(here,later,interval*fps,self.paths[lo])
        # Even a straight midpoint can miss a whole gesture between two keys.
        i = bisect_right(self.keys,t-interval/2)
        keyed = i<len(self.keys) and self.keys[i]<t+interval/2
        if self.running and interval and not keyed and (total>1 if self.draft else 2<total<9):
            if self.alone:
                self.alone -= 1
            else:
                with suppress(ValueError):                       # something comes, goes, hops or changes its shape
                    if (frame := self.follow(t, lo, hi, interval)) is not None:
                        self.bent = 0
                        return frame
                # What moves on a curve will most likely do so for a while. Each look costs a pose.
                self.bent = min(6, self.bent+1)
                self.alone, self.passed = 0 if self.draft else 2**self.bent-1, {}
        # Many samples of smooth motion: two poses go up, the GPU makes the rest.
        # Motion a line cannot follow takes a pose per sample, as does a changing cast.
        if total>8 and interval and not keyed and not self.draft and hasattr(renderer,"sweep"):
            near, far = max(lo,t-interval/2), min(hi,t+interval/2)
            poses = [pose_at(near), pose_at(near+.4*(far-near)), pose_at(far)]
            try:
                ends = cast(poses)
                if why := bend(*ends, .4, h):
                    raise ValueError(why)
                frame = renderer.sweep(ends[0], ends[2], t)
            except ValueError as e:
                # Every sample is posed on its own, which looks the same and takes much longer.
                self.slow[t] = re.sub(r" \(\d+ of .*", "", str(e))
            else:
                if preview:
                    self.framed[t] = framing(shot, *pose_at(t), w/h)
                return frame
        if total==1 or not interval or preview:
            scene, camera = pose_at(t)
        else:
            scene, camera = pose_at(max(lo,t+interval*(.5/total-.5)))
        if preview:
            self.framed[t] = framing(shot, scene, camera, w/h)
        if total == 1 or not interval:
            return renderer.still(scene, camera)
        # Evaluate animation at actual shutter times, even for previews.
        def exposure():
            for i in range(total):
                sample = t+interval*((i+.5)/total-.5)
                if i or preview:
                    yield pose_at(min(hi,max(lo,sample)))
                else:
                    yield scene,camera
        return renderer.submit(exposure(), t)


    def follow(self, t, lo, hi, interval):
        """A frame of a film that runs, with its motion blur, for one new pose. The poses stand halfway between the frames
        and each serves the frame before it and the one after. A film that is to keep also looks at the middle of the frame,
        so nothing quick slips by, and where that is a pixel off the line it takes the poses it needs. Where three poses in a
        row are not on a line, a draft takes three of its own, and blends between them or, where something hops or spins
        fast, shows each for a third of the time."""
        step, total, high = 1/self.plan["fps"], self.plan["subframes"], self.size[1]
        times = lambda *q: [min(hi, max(lo, t+k)) for k in q]

        def straight(poses, height):
            with suppress(ValueError):                           # something came, went or changed its shape
                poses = cast(poses)
                return None if bend(*poses, .5, height) else poses
        near = times(-1.5*step if self.draft else 0, -.5*step, .5*step)
        self.passed = {round(k, 6): self.passed.get(round(k, 6)) or self.pose_at(k) for k in near}
        near = [self.passed[round(k, 6)] for k in near]
        there = [[getattr(o, "known_as", None) for o in scene.objects] for scene, _ in near]
        # The oldest pose tells how the motion bends. Over twice the time a curve strays four times as far, so a draft is off by three pixels at most.
        if there[0] == there[1] == there[2] and (straight(near, high/12) if self.draft else straight([near[1], near[0], near[2]], high)):
            ends, within = cast(near[1:]), min(1, interval/step)              # without the oldest, which may hold what is gone by now
        elif not self.draft:
            return None
        else:
            near = [self.pose_at(k) for k in times(-interval/2, 0, interval/2)]
            line, within = straight(near, high/3), 1
            ends = line and line[::2]
        self.words = getattr(near[1 if self.draft else 0][0], "titles", ())
        if ends:
            return self.renderer.sweep(*ends, t, within=within)
        return self.renderer.submit((near[3*i//total] for i in range(total)), t)


def reopened(source, plan, size, made, knows, sites):
    """A Drawing as it is, in another process."""
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):     # a script has said its words where it ran first
        if isinstance(source, tuple):
            file, text, data = source
            if file == "<shot.py>": sys.stdin = io.TextIOWrapper(io.BytesIO(text))
            shot = Script("-" if file == "<shot.py>" else file)
            if shot.text != text: raise Unfit("The script has changed since")
            shot.data = data
        else:
            shot = Shot(source, defer=True)
        out = Drawing(shot, plan, size=size, **made)
    vars(out).update(knows, helping=True)
    shot.sites.update(sites)
    return out


def levels(pixels):
    """How dark, middling and bright a picture is."""
    return np.percentile(pixels[::4, ::4] @ [.2126, .7152, .0722], [5,50,95]).round(1).tolist()


def told(draw, shot, time):
    """What stands in a shot at one moment, counted as it would be drawn."""
    scene, _ = draw.pose_at(time)
    # Traffic and broken pieces can follow the last named mesh.
    names, each = iter(shot.meshes), []
    for i, o in enumerate(scene.objects):
        name = next(names, None) or getattr(o, "known_as", None) or getattr(o, "owner", None) or f"object {i+1}"
        each.append((triangle_count(o.mesh)*getattr(o, "count", 1), name, getattr(o, "count", None)))
    return {"at": time, "objects": len(each), "copies": sum(n or 0 for _, _, n in each), "triangles": sum(t for t, _, _ in each),
            "heaviest": [{"name": name, **({} if n is None else {"copies": n}), "triangles": t} for t, name, n in sorted(each, key=lambda e: -e[0])[:5]]}


def contact(pictures, words):
    """Pictures of one size on one sheet up to 1920 wide, each with its words in the corner."""
    from PIL import ImageDraw
    from .shared import font
    w, h = pictures[0].size
    n = len(pictures)
    across = min(range(1, n+1), key=lambda k: abs(np.log(k*w/(-(-n//k)*h)/2)) + -n%k/n)   # about twice as wide as high, with few empty places
    k = min(1, 1920/across/w)
    w, h = round(w*k), round(h*k)
    sheet = Image.new("RGB", (w*across, h*-(-n//across)))
    size = max(12, round(min(w, h)/14))
    for i, (picture, word) in enumerate(zip(pictures, words)):
        x, y = i%across*w, i//across*h
        sheet.paste(picture.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+size//2, y+size//3), word, font=font(size), fill="white", stroke_width=max(1, size//10), stroke_fill="black")
    return sheet


def glimpse(shot, **args):
    """One still for a sheet. Nothing of it stays on disk."""
    take = Path(render(shot, "preview", args, "0"*20)["file"])
    with Image.open(take) as im:
        out = im.convert("RGB")
    shutil.rmtree(take.parent, ignore_errors=True)
    return out


def render(shot, action, args, revision, *, renderer_type=Renderer, writer=stream, resolve_settings=resolve):
    start = perf_counter()
    size = args.get("size", {"render":"full", "preview":"hd", "board":"draft"}[action])
    w, h = dimensions(shot.data, size)
    fps, duration = args.get("fps", 60), shot.data["duration"]
    count = max(1, round(duration*fps))
    at = args.get("at", 0)
    several = action == "preview" and isinstance(at, list)
    times = [float(t) for t in np.linspace(0, max(0, duration - 1/fps), 6)] if action == "board" else list({round(t, 4): t for t in at}.values()) if several else [at]
    frames = count if action == "render" else len(times)
    options = dict(args)
    if getattr(shot,"places",None) and args.get("quality","film")=="film":
        options.setdefault("subframes",48)            # soft edges of a cut-out add up from many samples
    if args.get("subframes")==1 or args.get("quality")=="standard" and not any(args.get(k) for k in ("subframes","shutter","aperture","focus")):
        pass                                          # one sharp pass is what was asked for
    elif getattr(shot,"soft",False):
        options.setdefault("subframes",32 if options.get("quality","film") == "film" else 12)      # a soft edge is many sharp ones
    elif getattr(shot,"has_focus",False):
        options.setdefault("aperture",6)
    plan, settings = resolve_settings(options,action,size,w,h,frames,fps)
    if "exposure" in args: plan["manual_exposure"] = True
    prepare(shot,plan)
    if getattr(shot, "soft", False) and "aperture" not in args and plan.get("subframes", 1) > 1:
        plan["aperture"] = "scene"
    if getattr(shot, "has_focus", False) and plan.get("aperture") and "focus" not in args:
        plan["focus"] = "scene"
    if shot.data.get("cuts"):
        plan["cuts"] = shot.data["cuts"]
    reusable = getattr(shot,"static",False) and args.get("reuse",True)
    plan["reuse_geometry"] = reusable
    music = None
    custom = None
    if action=="render":
        audio_args = {k:v for k,v in args.items() if k in sound.OPTIONS or k in sound.LOCAL}
        default = getattr(shot,"soundtrack",None)
        if default is not None and "soundtrack" not in audio_args:
            audio_args = {**sound.defaults(default),**audio_args}
        if args.get("impacts"):
            from .dynamics import impact_cues
            hits = impact_cues(shot,count/fps)
            plan["impact_cues"] = len(hits)
            audio_args["cues"] = [*audio_args.get("cues",[]),*hits]
        if args.get("footsteps"):
            from .locomotion import footstep_cues
            contacts = footstep_cues(shot.contacts() if isinstance(shot, Script) else shot,count/fps)
            plan["footsteps"] = sum(c["count"] for c in contacts)
            audio_args["cues"] = [*audio_args.get("cues",[]),*contacts]
        if audio_args:
            music = sound.plan(audio_args,count/fps)
            if music:
                plan["sound"] = music
        else:
            custom = getattr(shot,"score",None)
            if custom:
                plan["sound"] = "Python score(t)"
    if not 0 <= min(times) <= max(times) <= duration:
        raise Problem("at", f"Choose seconds between 0 and {duration}")
    if args.get("dry_run"):
        out = {"plan":plan, "action":action, "dry_run":True}
        if action != "render":                        # all of the work but the drawing, on a tiny target
            with Drawing(shot, plan, settings, (64, 64), "draft", action=action, renderer_type=renderer_type) as draw:
                out["moments"] = [told(draw, shot, t) for t in times]
        return out
    if TAKES.is_symlink():
        raise ValueError("Use a local takes directory")
    directory = Path(tempfile.mkdtemp(prefix="shot-", dir=TAKES))
    if isinstance(shot, Script):
        (directory/"shot.py").write_bytes(shot.text)
    else:
        (directory/"scene.json").write_text(json.dumps(shot.written, indent=2)+"\n")
    report = dict(action=action, revision=revision, width=w, height=h, plan=plan, options=args)
    name = getattr(shot, "name", None)
    if name:
        report["name"] = name
    with (Live(keep=revision == "0"*20, doing=action, folder=str(directory), name=name, width=w, height=h, frames=frames, fps=fps,
               revision=revision, at=at, geometry=plan["geometry"]) as live,
          Drawing(shot, plan, settings, (w, h), size, action=action, report=report, reusable=reusable, running=action == "render",
                  renderer_type=renderer_type) as draw,
          Machine() as machine):
        def drawn_at(times):
            for pixels in flow(draw, times):
                live.notice(pixels)
                yield pixels

        if action == "render":
            codec = plan["codec"]
            dest = directory/("film.mov" if codec == "prores" else "film.mp4")
            with closing(drawn_at([i/fps for i in range(count)])) as ready:
                writer(dest, lambda t: lambda: next(ready), count, fps, w, h, hdr=settings.get("hdr", False),
                       **({"hevc": True} if codec == "hevc" else {}))
            draw.finish()
            report["machine"], weather = machine.told(), draw.weather
            report.update(frames=count, fps=fps, seconds=count/fps, codec=codec)
            if weather and not custom and audio_args.get("soundtrack")!="off":
                music = sound.outdoors(music,weather,count/fps)
                if music: plan["sound"] = music
            if music or custom:
                scored = directory/("scored"+dest.suffix)
                # Keep a usable movie and receipt if an optional soundtrack fails.
                report.update(file=str(dest), elapsed=round(perf_counter()-start, 3))
                (directory/"receipt.json").write_text(json.dumps(report, indent=2)+"\n")
                live.say(doing="sound", left=None)
                try:
                    with redirect_stdout(sys.stderr):
                        if music:
                            sound.produce(music,scored,dest)
                        else:
                            soundtrack(custom, dest, scored, count/fps)
                except Exception as exc:
                    raise Problem("score", f"{exc}. Silent movie saved at {dest}") from exc
                report["audio"] = sound.AUDIO
                dest = scored
        elif action == "board":
            dest = directory/"board.jpg"
            sheet = Image.new("RGB", (w*3, h*2))
            for i, pixels in enumerate(drawn_at(times)):
                sheet.paste(Image.fromarray(pixels), (i%3*w, i//3*h))
            sheet.save(dest, quality=91)
            report.update(times=np.round(times, 4).tolist())
        elif several:
            dest = directory/"board.jpg"
            stills, pictures = [], []
            for t, pixels in zip(times, drawn_at(times)):
                word = f"{t:.4f}".rstrip("0").rstrip(".")
                file = directory/f"at-{word}.png"
                save_png(file, pixels)
                stills.append({"at": t, "file": str(file), "luma_5_50_95": levels(pixels), "framing": draw.framed[t]})
                picture = Image.fromarray(pixels)
                picture.thumbnail((1920, 1920))
                pictures.append(picture)
            contact(pictures, [f"{Path(s['file']).stem[3:]} s" for s in stills]).save(dest, quality=91)
            report["stills"] = stills
            del report["width"], report["height"]      # those of a still are in the plan, and the sheet has its own
        else:
            dest = directory/"preview.png"
            pixels, = drawn_at([at])
            save_png(dest, pixels)
            report["framing"] = draw.framed[at]
            report["at"] = at
            report["luma_5_50_95"] = levels(pixels)
        if action != "render":
            draw.finish()
            report["machine"] = machine.told()
    report.update(file=str(dest), take=directory.name, elapsed=round(perf_counter()-start, 3))
    receipt = directory/"receipt.json"
    receipt.write_text(json.dumps(report, indent=2)+"\n")
    result = {k: report[k] for k in ("revision","take","file","elapsed","frames","fps","audio","luma_5_50_95","times")
              if k in report}
    result["receipt"] = str(receipt)
    if "grasp_summary" in report:
        result["grasp_summary"] = report["grasp_summary"]
    if ("sound" in plan or "subframes" in plan or plan["quality"] != "standard" or settings.get("hdr")
            or plan["scale"] != "native" or plan["lighting"] != "raster"):
        result["plan"] = dict(plan,sound=sound.summary(music)) if music else plan
        if plan["lighting"] in ("gi", "reflections") and report["device"]["ray_pass_frames"] == 0:
            result["warning"] = "No triangle geometry. Sky and post shaders alone do not trace rays."
    if several:
        result["stills"] = [{k:v for k,v in still.items() if k != "framing"} for still in report["stills"]]
    elif action == "preview":
        boxes = report["framing"]
        if len(boxes) <= 12:
            # Keep the reply compact. Full rig coordinates stay in the receipt
            # and are available from inspect without another draw.
            result["framing"] = {key:{k:v for k,v in box.items() if k != "joints"}
                                 for key,box in boxes.items()}
        else:
            result["objects"] = len(boxes)
            result["outside"] = sum(v["frame"] == "outside" for v in boxes.values())
    return result
