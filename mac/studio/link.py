"""Two programs in one world while both work. The link is a folder, so anything that can read and write a file can be the other end.

Each side writes only in a folder of its own and reads those of the others. In it:
  now.json   {"n": 7, "world": 3, "on": 2, "things": {"objects.crate": {"move": [x,y,z], "turn": [x,y,z,w], "size": [x,y,z]}}}
  world-3.glb  the whole world, when more than places changed
`n` goes up with every change, and a file is written beside itself and then put in place, so nobody reads half of one. `things` has what
is not as it is in the world the side is `on`, by the name each node has in its extras as "ashen". Places are those of glTF: metres, Y up,
each inside its parent. A thing the side made itself goes by the name of its node. A camera also has "fov", a lamp "power" and "hue", a material "color", "rough" and "metal", numbers as in the file.
Once a side wrote a world of its own, its `things` count from that one. What Ashen no longer lists is again as it was in its world.
Ashen also says in "seen" which `n` of each side it has taken in. Until that is yours, what you changed is newer than what it says, and a new world waits.
A side may repeat in "heard" the `things` it last took from Ashen, so that only its own changes count as its own.
A side that can only save a whole file just writes world-1.glb, world-2.glb and so on, or .usdz, .usdc or .fbx, and no now.json. What changed last counts."""
from copy import deepcopy
import json
from pathlib import Path
import re
import shlex
import shutil
from time import monotonic, sleep, time

import numpy as np
from scipy.spatial.transform import Rotation

from . import glb, home, into
from .found import Broken
from .render import ROOT, TAKES
from .schema import Problem
from .shared import alone, put, read, slug

LINKS = TAKES/"links"
ENDS = (".glb", ".usdz", ".usdc", ".usda", ".usd", ".fbx")          # what a side may write a whole world as
OURS = "ashen"
SIDES = {"Blender": (ROOT/"connect"/"blender"/"ashen.py", "In Blender install the add-on {side} (Edit > Preferences > Add-ons > Install from Disk), open the sidebar of the 3D view with N, choose Ashen and link this folder"),
         "Godot": (ROOT/"connect"/"godot"/"ashen.gd", "In Godot copy {side} into the project, put it on an empty Node3D, set Folder to this folder")}


def Shot_(data):
    from .scene import Shot
    return Shot(data, defer=True)


def differs(a, b):
    """What makes `b` out of `a`, where None takes something away. Nothing at all is an empty one."""
    return {k: None if k not in b else differs(a[k], b[k]) if isinstance(a.get(k), dict) and isinstance(b[k], dict) else b[k] for k in {**a, **b} if k not in a or k not in b or a[k] != b[k]}


def patched(a, change):
    if not isinstance(change, dict): return deepcopy(change)
    out = dict(a) if isinstance(a, dict) else {}
    for k, v in change.items():
        if v is None: out.pop(k, None)
        else: out[k] = patched(out.get(k), v)
    return out


def shifted(stage, things):
    """A stage with some of its things somewhere else, whatever way they go from there."""
    of = {}; [of.setdefault((n.more or {}).get(home.WORD), i) for i, n in enumerate(stage.nodes)]; [of.setdefault(n.name, i) for i, n in enumerate(stage.nodes)]; looks = {q.name: k for k, q in enumerate(stage.looks)}; [looks.setdefault(re.sub(r"\.\d{3}$", "", q.name), k) for k, q in enumerate(stage.looks)]

    def new(node, what, was, now, by=np.add):
        hit = False
        for c in stage.clips:
            for k, (n, w, t, v) in enumerate(c.tracks):
                if n == node and w == what:
                    v = np.asarray(v, float)
                    if by == "turn": v = (Rotation.from_quat(now)*Rotation.from_quat(v[0]).inv()*Rotation.from_quat(v)).as_quat()
                    elif by == "times": v = v*(np.asarray(now, float)/np.where(v[0] == 0, 1, v[0]))
                    else: v = v+(np.asarray(now, float)-v[0])
                    c.tracks[k] = (n, w, t, v.astype("f4")); hit = True
        return hit
    for name, q in things.items():
        if name.startswith("materials."):
            k = looks.get(name.partition(".")[2])
            if k is None: continue
            look = stage.looks[k]
            if "color" in q: look.color = (*map(float, q["color"][:3]), look.color[3]); new(k, "color", None, look.color)
            for w in ("rough", "metal"):
                if w in q: setattr(look, w, float(np.ravel(q[w])[0]))
            continue
        i = of.get(name)
        if i is None: continue
        n = stage.nodes[i]
        for w, wide in (("move", 3), ("turn", 4), ("size", 3)):
            v = np.asarray(q.get(w, ()), float)
            if v.shape != (wide,) or not np.isfinite(v).all(): continue
            if w == "turn": v = v/max(np.linalg.norm(v), 1e-9)
            new(i, w, getattr(n, w), v, {"turn": "turn", "size": "times"}.get(w, np.add)); setattr(n, w, tuple(v))
        if n.eye and "fov" in q: v = float(np.ravel(q["fov"])[0]); new(i, "fov", None, v); n.eye = {**n.eye, "fov": v}
        if n.lamp and "power" in q: v = float(np.ravel(q["power"])[0]); new(i, "power", None, v, "times"); n.lamp = {**n.lamp, "power": v}
        if n.lamp and "hue" in q: n.lamp = {**n.lamp, "color": tuple(map(float, q["hue"][:3]))}
    return stage


class Link:
    def __init__(self, name):
        self.name = name; self.folder = LINKS/name; self.own = self.folder/OURS; self.file = self.own/"link.json"; self.read_, self.quick_ = {}, {}
        self.state = read(self.file) or {"scene": None, "world": 0, "base": {}, "taken": {}, "last": {}, "n": 0}; self.said = self.kept = None; self.fresh = False

    def keep(self):
        """What the link knows, and the scene as somebody may open it."""
        now, text = json.dumps(self.state), json.dumps(self.state["scene"], indent=1)+"\n"
        if now != self.kept: put(self.file, now); self.kept = now
        if text != self.said: put(self.folder/"scene.json", text); self.said = text

    def again(self):
        """Another run may have gone on with it meanwhile."""
        self.state = read(self.file) or self.state; self.kept = json.dumps(self.state)

    def tell(self, **more):
        """Say how everything is now."""
        base, now = (home.values(q) for q in (self.state["base"][str(self.state["world"])], self.state["scene"])); things = {k: {w: v for w, v in q.items() if w not in base[k] or np.abs(np.subtract(v, base[k][w])).max() > 1e-6} for k, q in now.items() if k in base and q != base[k]}
        self.state["n"] += 1; put(self.own/"now.json", json.dumps({"n": self.state["n"], "world": self.state["world"], "seen": {k: v["n"] for k, v in self.state["taken"].items()}, "things": {k: v for k, v in things.items() if v}, "duration": self.state["scene"]["duration"], **self.state.get("shown", {}), **more}))

    def build(self):
        """The whole world anew, for all who are on an older one."""
        from .export import Out, radiance
        out = Out(None); out.scene(self.state["scene"], self.name); k = self.state["world"]+1; self.own.mkdir(parents=True, exist_ok=True); file = self.own/f"world-{k}.glb"; new = file.with_suffix(".new"); glb.write(out.stage, new); new.replace(file)
        if out.stage.sky is not None: radiance(out.stage.sky, self.own/f"world-{k}.hdr")
        self.state["world"] = k; self.state["loose"] = False; self.state["base"][str(k)] = deepcopy(self.state["scene"]); self.left = out.left
        on = {k, *(q["on"] for q in self.others().values())}
        for old in self.own.glob("world-*.*"):
            if (m := re.fullmatch(r"world-(\d+)\.(glb|hdr)", old.name)) and int(m[1]) not in on: old.unlink(missing_ok=True); self.state["base"].pop(m[1], None)

    def others(self):
        """What each other side says, or only shows by the files it writes."""
        out = {}
        for p in sorted(self.folder.iterdir()) if self.folder.is_dir() else ():
            if not p.is_dir() or p.is_symlink() or p.name == OURS or p.name[0] == ".": continue
            q = read(p/"now.json"); files = {int(m[1]): f for f in p.iterdir() if (m := re.fullmatch(r"world-(\d{1,9})(\.\w+)", f.name)) and m[2].lower() in ENDS and f.is_file()}
            if not isinstance(q, dict) or not q:
                files = {k: f for k, f in files.items() if time()-f.stat().st_mtime > .5}      # one that is still being written waits
                if not files: continue
                q = {"n": 0, "world": max(files)}
            whole = lambda k, other: q[k] if isinstance(q.get(k), int) and not isinstance(q[k], bool) else other; things = lambda k: {str(n): v for n, v in q[k].items() if isinstance(v, dict)} if isinstance(q.get(k), dict) else {}
            out[p.name] = {**q, "n": whole("n", 0), "world": whole("world", 0), "on": whole("on", self.state["world"]), "things": things("things"), "heard": things("heard"), "file": files.get(whole("world", 0))}
        return out

    def set(self, data):
        """What somebody changed on this side."""
        from .agent import digest
        from .scene import Shot
        Shot(data, defer=True); old = self.state["scene"]; self.state["scene"] = data
        if old is None: self.build(); self.tell(); return ["a new world"]
        if digest(old) == digest(data): return []
        light = self.lightly(differs(old, data), old)
        if light and self.state.get("loose"): was, now, base = (home.values(q) for q in (old, data, self.state["base"][str(self.state["world"])])); light = all(k in base for k in now if now[k] != was.get(k))
        if not light: self.build()
        self.tell(); return ["places and looks" if light else "the world"]

    def lightly(self, change, data):
        """Whether a change only moves, turns, resizes or tints what is there."""
        def placed(kind, q): return isinstance(q, dict) and all(k in {"objects": ("position", "rotation", "scale"), "lamps": ("position", "aim", "power", "color"), "materials": ("color", "roughness", "metallic")}[kind] or k == "objects" and isinstance(v, dict) and all(name in ((data.get("objects") or {}).keys() | names) and placed("objects", w) for name, w in v.items()) for k, v in q.items())
        names = set(re.findall(r'"([\w-]+)":', json.dumps(data.get("objects", {})))); tracked = {k.rsplit(".", 1)[0] for k in data.get("tracks", {})}
        for k, v in change.items():
            if k == "camera":
                if "camera" in tracked or not isinstance(v, dict) or v.keys()-{"eye", "target", "fov", "roll"}: return False
            elif k in ("objects", "lamps", "materials"):
                if not isinstance(v, dict) or any(q is None or n not in data.get(k, {}) or f"{k}.{n}" in tracked or not placed(k, q) for n, q in v.items()): return False
            else: return False
        return True

    def stage(self, file):
        """A world from a file, as a stage to change."""
        key = str(file), file.stat().st_mtime_ns
        if key not in self.read_:
            while len(self.read_) > 2: self.read_.pop(next(iter(self.read_)))
            self.read_[key] = into.read(file)
        s = self.read_[key]; new = glb.Stage(); vars(new).update(vars(s)); new.nodes, new.looks = [deepcopy(n) for n in s.nodes], [glb.replace(q) for q in s.looks]; new.clips = [glb.replace(c, tracks=list(c.tracks)) for c in s.clips]; return new

    def places(self, file, things, side):
        """A world with some things elsewhere, as a scene. Only places, light and colors count here, so two of these differ in nothing else."""
        key = str(file), file.stat().st_mtime_ns, json.dumps(things, sort_keys=True)
        if key not in self.quick_:
            while len(self.quick_) > 5: self.quick_.pop(next(iter(self.quick_)))
            b = home.Back(shifted(self.stage(file), things), f"{self.name}-{side}", quick=True); self.quick_[key] = b.compare(), b
        return self.quick_[key]

    def take(self):
        """What the other sides changed since. Gives what to say of it."""
        from .agent import digest
        said = []; sides = self.others()
        for side, q in sides.items():
            seen, last = self.state["taken"].get(side, {}), self.state["last"].get(side) or {}; now = {"n": q["n"], "world": q["world"]}
            if seen == now: continue
            self.state["taken"][side] = now; self.fresh = True; self.state["shown"] = {**self.state.get("shown", {}), **{k: q[k] for k in ("at", "eye") if k in q}}; file, things, heard = q["file"], q["things"], q["heard"]; ours = self.own/f"world-{q['on']}.glb"; base = [q["on"], q["world"]]; fresh = file is not None and q["world"] != seen.get("world", 0)
            try:
                if fresh:
                    b = home.Back(shifted(self.stage(file), things), f"{self.name}-{side}"); data = b.compare(); of = digest(b.said["scene"]); known = last["scene"] if last.get("of") == of else b.said["scene"]
                    if heard and ours.is_file(): known = patched(known, differs(self.places(ours, last.get("heard", {}) if last.get("of") == of else {}, side)[0], self.places(ours, heard, side)[0]))
                    change = differs(known, data); mine = data
                else:
                    old = last.get("things", {}) if last.get("base") == base else {}
                    if things == old or not (file or ours).is_file(): continue
                    was, _ = self.places(file or ours, old, side); data, b = self.places(file or ours, things, side); of = digest(b.said["scene"]); change = differs(was, data); mine = patched(last["scene"] if last.get("of") == of else b.said["scene"], change)
            except (Problem, Broken, KeyError, TypeError, ValueError, IndexError) as exc: said.append({"side": side, "wrong": str(exc)}); continue
            self.state["last"][side] = {"of": of, "scene": mine, "base": base, "things": things, "heard": heard}
            if not change: continue
            was = self.state["scene"]; new = patched(was, change); names = {n for kind in ("objects", "lamps", "views", "materials") for n in (change.get(kind) or {})}
            try: Shot_(new)
            except Problem as exc: said.append({"side": side, "wrong": f"{exc.path}: {exc}"}); continue
            self.state["scene"] = new; some = [c for c in b.changed if fresh or any(n in c for n in names) or "camera" in change and "camera" in c]; said.append({"side": side, "changed": some or b.changed, **({"notes": b.notes} if b.notes else {})})
            if fresh and not self.lightly(differs(was, new), was): self.state["loose"] = True
        if self.state.get("loose") and (len(sides) > 1 or any(q["on"] != self.state["world"] for q in sides.values())): self.build(); self.fresh = True
        return said

    def draw(self):
        """Ashen's picture of the world, from where the other side looks at it if it says so."""
        from .render import glimpses
        from .scene import Shot
        data, shown = self.state["scene"], self.state.get("shown", {}); at = float(np.clip(shown.get("at", 0) or 0, 0, data["duration"])); eye = shown.get("eye")
        if isinstance(eye, dict) and {"move", "turn", "fov"} <= eye.keys():
            M = glb.TURN.T @ Rotation.from_quat(eye["turn"]).as_matrix(); spot = np.asarray(eye["move"], float) @ glb.TURN; to = spot-M[:, 2]*5; back, right = M[:, 2], M[:, 0]; level = np.cross((0, 0, 1.) if abs(back[2]) < .999 else (0, 1., 0), back); level = level/np.linalg.norm(level); roll = np.degrees(np.arctan2(-right @ np.cross(back, level), right @ level))
            data = {**data, "camera": {"eye": home.rounded(spot), "target": home.rounded(to), "roll": round(float(roll), 3), "fov": round(float(np.clip(np.degrees(np.ravel(eye["fov"])[0]), 3, 140)), 3)}, "tracks": {k: v for k, v in data.get("tracks", {}).items() if not k.startswith("camera.")}}; data.pop("cuts", None); data = data if data["tracks"] else {k: v for k, v in data.items() if k != "tracks"}
        shot = Shot(data); picture = next(iter(glimpses([(shot, dict(size="draft", at=at))]))).convert("RGB"); put(self.own/"look.png", picture); return self.own/"look.png"


def link(what, change=None, wait=None, live=False, way="cli", say=lambda q: print(json.dumps(q), flush=True)):
    """Start a link with a scene, or go on with one: take in what others changed, and send what is new here."""
    from .agent import decode, digest, load, merge, save
    begun = monotonic(); LINKS.mkdir(parents=True, exist_ok=True); told = []; path = Path(what).expanduser() if isinstance(what, str) else None; here = isinstance(what, str) and re.fullmatch(r"[\w-]+", what) and (LINKS/what/OURS/"link.json").is_file(); name = what if here else slug(path.stem, "world") if path is not None else "world"; new = None
    if not here: new = decode(path.read_bytes()) if path is not None and path.suffix == ".json" and way == "cli" and path.is_file() else load(what)
    with alone(LINKS/name):
        q = Link(name); fresh = q.state["scene"] is None; upto = q.state.get("answered", 0)
        if new is not None: digest(new) != digest(q.state.get("given") or {}) and told.append({"side": OURS, "changed": q.set(patched(q.state["scene"], differs(q.state["given"], new)) if not fresh else new)}); q.state["given"] = new

        def step():
            """Take in what is new, and give all that came since this run last looked, whichever run took it in."""
            nonlocal upto
            q.fresh = False; said = q.take()
            for m in said: q.state["came"] = q.state.get("came", 0)+1; q.state["log"] = [*q.state.get("log", ()), [q.state["came"], m]][-20:]
            if said or q.fresh: q.tell()
            q.keep(); more = [m for k, m in q.state.get("log", ()) if k > upto]; upto = q.state.get("came", 0); return more
        told += step()
        if change: told.append({"side": OURS, "changed": q.set(merge(q.state["scene"], change))})
        look = q.draw(); q.tell(look=round(time(), 3)); q.keep(); shown, drawn = q.state.get("shown"), q.state["n"]
    while (live or wait and monotonic()-begun < wait) and (live or not any(t["side"] != OURS for t in told)):
        sleep(.15)
        with alone(LINKS/name):
            q.again(); more = step()
            if more or q.state.get("shown") != shown or q.state["n"] != drawn:
                try: q.draw(); q.tell(look=round(time(), 3)); q.keep()
                except (Problem, Broken) as exc: more.append({"side": OURS, "wrong": str(exc)})
                shown, drawn = q.state.get("shown"), q.state["n"]
        told += more
        if live: [say(m) for m in more]; told = told[-20:]
        if live and (q.folder/"stop").exists(): (q.folder/"stop").unlink(missing_ok=True); break
    if not live:
        with alone(LINKS/name): q.again(); q.state["answered"] = upto; q.keep()
    scene = save(q.state["scene"]); file = q.folder/"scene.json"; there = sorted(q.others())
    ask = (lambda **p: {"tool": "ashen_link", "arguments": {"link": name, **p}}) if way == "mcp" else (lambda **p: {"action": "link", "link": name, **p}) if way == "call" else (lambda **p: " ".join([f"./run.sh agent link {name}", *(f"--{k}" if v is True else f"--{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in p.items())]))
    return {"link": name, "folder": str(q.folder), "step": "linked" if there else "1 of 2: connect the other program", "do": "Look at the picture. `changed` has what came from each side since the last time. Send changes with `change`, and `next` waits for theirs." if there else "Connect the other program to `folder`. `sides` says how for each one there is a side for. For any other, write one after `protocol`: it is a folder with files. Then run `next`, which answers when something changed there.",
            "look": str(look), "changed": told, "scene": scene, "file": str(file), "sides": there or {k: say_.format(side=p) for k, (p, say_) in SIDES.items()}, **({} if there else {"protocol": __doc__.partition("\n\n")[2]}), "change": ask(set={"objects": {"crate": {"position": [0, 0, 0]}}}), "next": ask(wait=60), **({"keep": f"./run.sh agent link {name} --live"} if way == "cli" else {}), "ready": bool(there), **({"left_behind": q.left} if getattr(q, "left", None) else {})}
