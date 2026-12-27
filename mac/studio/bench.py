"""What a person can click and change in a take: the things in its scene, the one under a spot, the fields of one, and a new
take with the changes in it. The Mac app asks for these through closer.py. What can be changed comes from the calls, schemas
and filled rows of Ashen itself."""
import inspect
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from . import hand as hands, live, point
from .direct import Script, Stage
from .schema import LIFE, OBJECT, PERSON, TOLD, Problem

# Where the word in a shot is not the one a person uses.
WORDS = {"fov": "Lens", "pos": "Place", "position": "Place", "rot": "Turn", "rotation": "Turn", "heading": "Turn", "eye": "Where it stands",
         "target": "What it looks at", "roll": "Lean", "emission": "Glow", "metallic": "Metal", "transmission": "Clearness", "scale": "Size",
         "like": "Kind", "kind": "Kind", "made": "Made of", "top": "On top", "bustle": "Life in the streets", "add": "Shape", "swarm": "Many",
         "color": "Colour", "azimuth": "Way round", "elevation": "Height", "radius": "Radius", "shadow": "Casts a shadow", "casts_shadow": "Casts a shadow"}
PAIRS = {"sun": ("way round", "height")}
BOOKS = {"style": "building", "town": "town", "parts": "part", "rooms": "room", "blocks": "block", "top": "made"}
UNITS = (("metres per second", "m/s"), ("m/s", "m/s"), ("degrees", "°"), ("metres", "m"), ("seconds", "s"), ("kg", "kg"), (" cm", "cm"))
MOST = 200                                   # things in one answer


def title(word):
    if word in WORDS: return WORDS[word]
    word = re.sub(r"[_\-. ]+", " ", str(word)).strip()
    return word[:1].upper()+word[1:]


def answer(ready, do, ask):
    told = {"things": things, "pick": pick, "fields": fields, "keep": keep}.get(do)
    if not told: raise ValueError(f"The bench knows things, pick, fields and keep, not {do}")
    return told(ready, ask)


def sheet(ready, ask):
    """The scene at this second with what each thing was called with. It stays until something changes."""
    shot, at, size = ready.open(ask)
    if ready.sheet and ready.sheet.at == at: return ready.sheet
    draw = ready.drawing(next((k[:2] for k in ready.draws), size), quick=next((k[2] for k in ready.draws), True))
    lo, hi = draw.within(at)
    draw.cut, draw.quick = lo, True
    draw.survey(at, lo, hi)                                # the same town as in the picture
    if not shot.data.get("look") and (views := draw.lenses.get(lo)):
        shot.sites["lenses"] = {**views[min(views, key=lambda t: abs(at-t))][0], "still": True}
    if isinstance(shot, Script):
        calls = point.Calls()
        scene, camera = shot.frame(at, calls=calls)
        told, order = calls.told, dict(zip(shot.meshes, scene.objects))
        owner = {key: name for name, one in told.items() for key in one["keys"]}
    else:
        scene, camera = shot.frame(at)
        order = dict(zip(shot.meshes, scene.objects))
        calls, told, owner = None, {}, {}
    ready.sheet = SimpleNamespace(at=at, scene=scene, camera=camera, meshes=shot.meshes, told=told, objects=order, owner=owner, calls=calls,
                                  matrix=camera.matrix(ready.shape))
    return ready.sheet


def boxed(points, seen):
    """Where these points lie in the picture, or None when none of it does."""
    p = np.asarray(points, float).reshape(-1, 3) @ seen.matrix[:, :3].T+seen.matrix[:, 3]
    ahead = p[p[:, 3] > max(1e-4, seen.camera.near)]
    if not len(ahead): return None
    x, y = (ahead[:, :2]/ahead[:, 3:]*[.5, -.5]+.5).T
    box = [0., 0., 1., 1.] if len(ahead) < len(p) and x.min() < 1 and x.max() > 0 and y.min() < 1 and y.max() > 0 else [x.min(), y.min(), x.max(), y.max()]
    return np.clip(box, 0, 1).round(4).tolist() if box[2] > 0 and box[3] > 0 and box[0] < 1 and box[1] < 1 else None


def spread(one):
    """A few points that show how far an object reaches."""
    from .scene import corners
    if hasattr(one, "records"):
        if not one.count: return np.empty((0, 3))
        grid = one.records[:, :12].reshape(-1, 3, 4)
        some = grid[np.linspace(0, len(grid)-1, min(len(grid), 400)).astype(int)]
        return (corners(one.mesh) @ some[:, :, :3].transpose(0, 2, 1)+some[:, None, :, 3]).reshape(-1, 3)
    return corners(one.mesh) @ one.transform.T+one.position if len(one.mesh.positions) else np.empty((0, 3))


def entry(name, kind, *, called=None, count=1, inside=(), box=None):
    return {"name": name, "title": called or title(name), "kind": kind, "count": count, "inside": list(inside), "box": box}


def stem(name):
    """tube-0-1 is one of tube-*."""
    plain = re.sub(r"([-_ ]?\d+)+$", "", name)
    return plain+name[len(plain):len(plain)+1]*(name[len(plain):len(plain)+1] in tuple("-_ "))+"*" if plain and plain != name else name


def grouped(entries):
    """What is called alike with a number behind it is one entry with the others inside."""
    out, sets = [], {}
    for one in entries:
        group = stem(one["name"])
        sets.setdefault(group, []).append(one)
        if len(sets[group]) == 1: out.append(group)
    done = []
    for group in out:
        some = sets[group]
        if len(some) == 1 or group == "item*" and len(some) <= 12:
            done += some
            continue
        kinds, boxes = {q["kind"] for q in some}, [q["box"] for q in some if q["box"]]
        word = "Everything without a name" if group == "item*" else title(group.rstrip("*-_ "))
        done.append(entry(group, kinds.pop() if len(kinds) == 1 else "group", called=word, count=len(some), inside=[dict(q, inside=[]) for q in some[:MOST]],
                          box=[min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None))
    return done


def plot(town, key, address, seen):
    """A plot of a town as a box in the picture."""
    p, size = town.mesh.sites[address]
    known = town.mesh.known.get(address) or {}
    high = known.get("height") or 12
    corners = np.array([[x, y, z] for x in (-size/2, size/2) for y in (-size/2, size/2) for z in (0, high)])+p
    return entry(f"{key}.{address}", "house" if known else "block", called=address_of(town.mesh, address), box=boxed(corners @ town.turn.T+town.origin, seen))


def address_of(mesh, address):
    """arcade+2 as a person says it. A street runs from its first point, so a plus is on its left."""
    if name := mesh.names.get(address): return title(name)
    parts = re.fullmatch(r"(.+?)([+-])(\d*)", address)
    if not parts: return f"Block {address}"
    street, side, number = parts.groups()
    return f"{title(street)} {number or 'all'}, {'left' if side == '+' else 'right'}"


def inside_town(seen, one, town, key, name):
    """The streets of a town with their houses, and who is in them."""
    mesh, streets = town.mesh, {}
    for address in mesh.sites:
        streets.setdefault(re.sub(r"[+-]\d*$", "", address) if mesh.lines else "blocks", []).append(address)
    if name != key:
        return [plot(town, key, a, seen) for a in streets.get(name[len(key)+1:], ())][:MOST]
    people, cars = set(), {}
    for k in one["keys"]:
        o = seen.objects.get(k)
        if hasattr(o, "who"): people |= {(re.sub(r"batch\d+", "", k), w) for w in o.who}
        elif ".flow" in k: cars[k.rpartition(".")[0]] = max(cars.get(k.rpartition(".")[0], 0), o.count)
    return [entry(f"{key}.{street}", "street" if mesh.lines else "blocks", called=title(street), count=len(some)) for street, some in streets.items()]+[
        entry(f"{key}.traffic", "traffic", called="Traffic", count=sum(cars.values())), entry(f"{key}.people", "people", called="People", count=len(people))]


def town_of(seen, name):
    towns = getattr(seen.scene, "towns", {})
    return next((towns[k] for k in seen.told[name]["keys"] if k in towns), None) if name in seen.told else None


def python_things(ready, ask, seen):
    out, name = [], ask.get("name")
    for key, one in seen.told.items():
        if name and name != key and not name.startswith(key+"."): continue
        kind, given = one["call"], one["given"]
        parts = [seen.objects[k] for k in one["keys"] if k in seen.objects]
        if kind == "add": kind = given["shape"] if isinstance(given.get("shape"), str) else "shape"
        inside, count, box = [], 1, None
        town = town_of(seen, key)
        if town:
            inside, count = inside_town(seen, one, town, key, name or key), len(town.mesh.known) or len(town.mesh.sites)
        elif kind == "crowd" and parts:
            count = int(max((max(o.who)+1 for o in parts if hasattr(o, "who") and len(o.who)), default=0))
            if name == key: inside = [entry(f"{key}.{i}", "person", called=f"Person {i}") for i in range(min(count, MOST))]
        elif kind == "swarm" and parts: count = parts[0].count
        if points := [spread(o) for o in (parts[:1] if town else parts)]: box = boxed(np.concatenate(points), seen)
        elif "pos" in given and np.shape(given["pos"]) == (3,): box = boxed([given["pos"]], seen)
        if key.startswith("item"):
            words = given.get("text") if kind == "text" else None
            called = str(words).split("\n")[0][:32] if words else title(kind)
        else: called = title(key)
        out.append(entry(key, kind, called=called, count=count, inside=inside, box=box))
    return out


def json_things(ready, ask, seen):
    scene, out, name = ready.shot.written, [], ask.get("name")
    def walk(node, before):
        found = []
        for key, one in node.get("objects", {}).items():
            path = before+key
            mine = [o for k, o in seen.objects.items() if o is not None and (k == path or k.startswith(path+"."))]
            points = [spread(o) for o in mine]
            kind = one.get("shape", "group")
            copies = one.get("copies")
            count = math.prod(c["count"] for c in (copies if isinstance(copies, list) else [copies])) if copies else one.get("count", 1)
            inside = grouped(walk(one, path+".")) if "objects" in one else []
            if name == path and count > 1 and not inside: inside = [entry(f"{path}.{i}", kind, called=f"{title(key)} {i}") for i in range(min(count, MOST))]
            found.append(entry(path, kind, called=title(key), count=count, inside=inside, box=boxed(np.concatenate(points), seen) if points else None))
        return found
    out = walk(scene, "")
    for word, spec in hands.sections().items():
        if hands.many(spec) and word not in ("objects", "materials"):
            out += [entry(f"{word}.{k}", word.removesuffix("s"), called=title(k), box=boxed([v["position"]], seen) if "position" in v else None) for k, v in scene.get(word, {}).items()]
        elif word in ("water", "weather") and word in scene: out.append(entry(word, word))
    return [one for one in out if not name or name == one["name"] or name.startswith(one["name"]+".")]


def things(ready, ask):
    from .closer import NotHere
    try:
        seen = sheet(ready, ask)
    except (NotHere, OSError, KeyError, ValueError) as exc:
        ready.sheet = None
        why = "There is nothing to change here. The scene this was drawn from is not beside it." if isinstance(exc, (OSError, KeyError)) else str(exc)
        return {"things": [], "changes": False, "why": why, "view": None}
    found = (python_things if isinstance(ready.shot, Script) else json_things)(ready, ask, seen)
    top = ("camera", "light", "world")
    out = [entry(k, k) for k in top] if not ask.get("name") else []
    out += grouped([one for one in found if one["name"] not in top])
    # A long list shows its first level, and asks for more by name.
    if not ask.get("name"):
        for one in out:
            if len(one["inside"]) > 40: one["inside"] = []
    view = seen.camera
    return {"things": out, "changes": True, "view": {"eye": np.round(view.eye, 5).tolist(), "target": np.round(view.target, 5).tolist(), "fov": round(float(view.fov), 4)}}


def pick(ready, ask):
    """What is under a spot, by the name a hand knows it by."""
    seen = sheet(ready, ask)
    shot, look = ready.shot, ready.look
    spots = np.array([ask["spot"]], float)
    hits = point.pick(shot, seen.at, ready.shape, ready.high, look, spots, None, seen=seen)["on"]
    hit = hits[0]
    if hit["name"] == "sky":
        return {"name": "light", "title": "Sky", "box": hit["box"], "only": None}
    key, only = hit.pop("owner"), None
    if isinstance(shot, Script):
        name = seen.owner.get(key) or max((n for n in seen.told if key.startswith(n+".")), key=len, default=key)
        only = hit["only_this"][6:-2] if hit.get("only_this") else None               # out of HAND["town.arcade+2"]
        if town := town_of(seen, name):                                       # the sign of a shop is called after its house
            only = only or next((f"{name}.{a}" for a in town.mesh.sites if key.startswith(f"{name}.{a}.")), None)
    else:
        change = hit["change"]
        name = change[2:] if change.startswith("$.") and not change.startswith("$.objects.") else key
        name = name.split(".")[0] if name.split(".")[0] in ("water", "light", "world") else name
        if hit.get("only_this"):                                              # out of $.objects.arch.except.2.objects.frame.color
            words = r"((?:\.\d+)*)\.".join(map(re.escape, key.split(".")))+r"((?:\.\d+)*)"
            found = re.match(words, re.sub(r"\.(objects|except)(?=\.)", "", hit["only_this"].removeprefix("$.objects.")))
            only = found[0] if found and found[0] != name else None
    said = title(name.rpartition(".")[2]) if not name.startswith("item") else title(called(seen, name))
    if only: said = address_of(town.mesh, only[len(name)+1:]) if seen.told and town else f"{said} {'.'.join(re.findall(r'\d+', only[len(name.split('.')[0]):]))}"
    return {"name": name, "title": said, "box": hit["box"], "only": only}


def called(seen, name):
    one = seen.told.get(name, {})
    kind = one.get("call", name)
    return one["given"]["shape"] if kind == "add" and isinstance(one["given"].get("shape"), str) else kind


def forms(spec):
    """Every form a field can take."""
    yield spec
    for one in spec.get("anyOf", ()): yield from forms(one)


def nice(x):
    """A round number at or above this one."""
    if x <= 0: return 0
    ten = 10.**math.floor(math.log10(x)+1e-9)
    return next(k*ten for k in (1, 2, 2.5, 5, 10) if k*ten >= x*(1-1e-9))


def reach(value, spec, usual, unit=None):
    """From where to where a slider goes. Where the schema leaves more room than anyone can aim in, it goes by the value there is."""
    lo, hi = spec.get("minimum"), spec.get("maximum")
    size = max(abs(value or 0), abs(usual or 0))
    if unit == "°" and (lo is None or hi is None or hi-lo > 400): lo, hi = (-180, 180) if abs(value or 0) <= 180 else (min(0, value), 360)
    elif value is None and not size and (lo is None or hi is None): return None, None, None              # nothing says how far it goes
    if lo is None or hi is None or hi-lo > 400:
        most = nice(4*size) or 1
        low, high = (-most if value is not None and value < 0 or lo is None and not size else 0), most
        lo, hi = low if lo is None else max(lo, low), high if hi is None else min(hi, high)
    if value is not None: lo, hi = min(lo, value), max(hi, value)
    step = 1 if spec.get("type") == "integer" else nice((hi-lo)/200) or .01
    return lo, hi, step


def words_for(key, name, spec, call, inside=False):
    """What is said about a field: by its schema, by the town, or in the call itself. `inside` a row only what names it as a
    field counts, since the same word may mean something else there."""
    if about := spec.get("description"): return about
    if name == "town" and key in TOLD: return TOLD[key][0]
    if not inside and (about := OBJECT.get(key, {}).get("description") or PERSON["properties"].get(key, {}).get("description")): return about
    if call:
        for line in re.split(r"(?<=[.])\s+", " ".join((inspect.getdoc(call) or "").split())):
            if re.search(rf"\b{re.escape(key)}\b"+(r"[\"']?\s*[=:]" if inside else ""), line, re.I): return line.replace("`", "")
    return ""


def field(path, key, value, spec, usual, about, book, measured=True):
    """One field as something to set, or None when it takes more than one hand can hold."""
    value = hands.plain(value)
    given, every = value if value is not None else hands.plain(usual), list(forms(spec))
    out = {"path": path, "title": title(key), "about": about, "value": given}
    hexed = next((q for q in every if "pattern" in q and "a-fA-F0-9" in q["pattern"] or q.get("pattern") == "^#[0-9a-fA-F]{6}$"), None)
    shade = "color" in key or key in ("horizon", "zenith", "aurora", "skin", "mortar", "paving")
    numbers = [q for q in every if q.get("type") in ("number", "integer")]
    choices = list(book) or next((q["enum"] for q in every if q.get("enum") and q.get("type") == "string"), [])
    listed = isinstance(given, (list, tuple))
    if isinstance(given, bool) or given is None and any(q.get("type") == "boolean" for q in every) and not numbers:
        return {**out, "type": "switch"}
    if isinstance(given, str) and re.fullmatch("#[0-9a-fA-F]{6}", given) or given is None and hexed or listed and shade and len(given) == 3 and all(isinstance(v, (int, float)) for v in given):
        return {**out, "type": "color"}
    if isinstance(given, (int, float)) or given is None and numbers:
        q = next(iter(numbers), {})
        example = TOLD.get(key, (0, None))[1]
        example = example if type(example) in (int, float) else None
        if isinstance(given, float) and q.get("type") == "integer": q = {**q, "type": "number"}
        unit = "°" if key in ("fov", "heading", "roll", "azimuth", "elevation") else next((u for word, u in UNITS if measured and word in " "+about.split(". ")[0]), None)
        lo, hi, step = reach(given, q, usual if type(usual) in (int, float) else example, unit)
        if lo is None: return None
        return {**out, "type": "number", "low": lo, "high": hi, "step": step, "unit": unit}
    if listed and len(given) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in given):
        return {**out, "value": list(given), "type": "place", "unit": "°" if key in ("rot", "rotation") else None if "share" in about else "m"}
    if isinstance(given, str) or given is None and any(q.get("type") == "string" for q in every):
        return {**out, "type": "choice", "choices": [*dict.fromkeys([*([given] if given else []), *choices])]} if choices and (given is None or len(str(given)) < 40) else {**out, "type": "text"} if given is not None else None
    if given is None and any(q.get("type") == "array" and q.get("minItems") == 3 == q.get("maxItems") for q in every) and key in ("position", "target", "aim", "to"):
        return {**out, "type": "place", "unit": "m"}
    return None


def book_of(name, key):
    from .ask import books
    return books().get(name if key in ("kind", "like", "value") else BOOKS.get(key, key), {})


def settled(value, book):
    """A row as it stands: what it starts from with its own fields over that."""
    row = {"like": value} if isinstance(value, (str, int, float)) and not isinstance(value, bool) else dict(value or {})
    base = book.get(row.get("like"), {}) if isinstance(row.get("like"), str) else {}
    return row, {**(base if isinstance(base, dict) else {}), **row}


def fields_of(name, given, moves, scene=False):
    """Everything a thing takes, most useful first: what the shot itself sets, then what the thing starts from, then in the order it is described."""
    from .ask import props
    from .direct import OWN
    call = getattr(Stage, OWN.get(name, "add") if scene and not hasattr(Stage, name) else name, None)
    told, rows, own = " ".join((inspect.getdoc(call) or "").split()) if call else "", [], hands.takes(name, scene)
    def place(key):
        found = re.search(rf"\b{re.escape(key)}\b", told)
        return found.start() if found else len(told)
    def put(tier, path, key, value, spec, usual, whose, book):
        about = words_for(key, whose, spec, call, whose != name)
        measured = spec.get("description") or whose == "town" and key in TOLD         # what a sentence of the call measures may be something else
        if path.split(".")[0] in moves or path in moves: about = (about.rstrip()+" The shot moves this. Set here, it stays still.").strip()
        if isinstance(value, (list, tuple)) and len(value) == 2 and all(type(v) in (int, float) for v in value):
            for i, v in enumerate(value):
                each = [*spec.get("prefixItems", ()), {}, {}][i] or spec.get("items") or {}
                if one := field(f"{path}.{i}", key, v, each, None, about, (), measured): rows.append((tier, place(key), len(rows), {**one, "title": f"{one['title']}, {PAIRS.get(key, ('across', 'along'))[i]}"}))
        elif one := field(path, key, value, spec, usual, about, book, measured): rows.append((tier, place(key), len(rows), one))
    for key, (usual, spec) in own.items():
        if key in ("name", "seed", "tag", "traced", "clip", "sites") and key not in given: continue
        if key == "name": continue
        value, book = given.get(key), book_of(name, key)
        inner = props(spec)
        # A field that takes a row shows what the row starts from, and each of its fields.
        if inner and not (isinstance(value, (list, tuple)) or callable(value)) and (value is not None or key in given or key in ("town", "style", "kind", "who", "made")):
            row, whole = settled(value if value is not None else usual, book)
            if book or "like" in row: put(0 if key in given else 2, key, key, row.get("like"), {"type": "string"}, None, name, book)
            if key in given or key in ("town", "style", "kind", "who"):
                for k, q in inner.items():
                    if k in ("like", "seed", "wish") or k in given and k in own: continue
                    path = k if hands.within(name, k, scene) == key else f"{key}.{k}"
                    put(0 if k in row and key in given else 1 if k in whole else 3, path, k, whole.get(k), q, None, key, book_of("", k))
        else: put(0 if key in given else 2, key, key, value, spec, usual, name, book)
    rows.sort(key=lambda q: q[:3])
    return [one for *_, one in rows]


def moving(ready, seen, name):
    """Which arguments of a call are not the same all through the shot."""
    shot = ready.shot
    if ready.moves is None:
        ready.moves = []
        end, lenses = shot.data["duration"], shot.sites.get("lenses")
        look = shot.data.pop("look", None)
        shot.sites["lenses"] = {**(lenses or {}), "still": True}
        try:
            for t in np.linspace(0, end*.999, 5):
                calls = point.Calls()
                shot.frame(float(t), calls=calls, still=True)
                ready.moves.append(calls.told)
        finally:
            shot.sites.pop("lenses", None)
            if lenses is not None: shot.sites["lenses"] = lenses
            if look: shot.data["look"] = look
    rows = [told[name]["given"] for told in ready.moves if name in told]
    alike = lambda a, b: a is b or repr(hands.plain(a)) == repr(hands.plain(b)) if isinstance(a, (int, float, str, tuple, list, dict, type(None), np.ndarray)) else True
    return {k for row in rows for k in row if not alike(row[k], rows[0].get(k))}


def fields(ready, ask):
    seen, name = sheet(ready, ask), ask["name"]
    shot = ready.shot
    if isinstance(shot, Script):
        whole = next((n for n in seen.told if n == name), None) or max((n for n in seen.told if name.startswith(n+".")), key=len, default=None)
        if "*" in name:
            from fnmatch import fnmatchcase
            whole = next((n for n in seen.told if fnmatchcase(n, name)), None)
        if whole is None and name in ("light", "world"):
            state = seen.scene.world if name == "world" and hasattr(seen.scene, "world") else {}
            return {"name": name, "title": title(name), "fields": fields_of(name, {k: v for k, v in state.items() if k in hands.takes(name)}, set())}
        if whole is None:
            raise ValueError(f"Nothing here is called {name}")
        one, moves = seen.told[whole], moving(ready, seen, whole)
        if whole == "world": one = {**one, "given": {**{k: v for k, v in getattr(seen.scene, "world", {}).items() if k in hands.takes("world")}, **one["given"]}}
        if "*" not in name and whole != name:                                 # one of many
            word = name[len(whole)+1:]
            holds = next((k for k in hands.ONES if k in hands.takes(one["call"])), None)
            town = town_of(seen, whole)
            if holds and (town is None or word in town.mesh.sites):
                return {"name": name, "title": address_of(town.mesh, word) if town else f"{title(whole)} {word}", "fields": single(one, holds, word, town)}
            rows = fields_of(one["call"], one["given"], moves)
            first = {"people": ("people", "bustle"), "traffic": ("traffic", "bustle", "flow")}.get(word, ())
            rows.sort(key=lambda q: first.index(q["path"]) if q["path"] in first else len(first))
            return {"name": whole, "title": title(word), "fields": rows}
        group = title(name.rstrip("*-_ ")) if "*" in name else title(called(seen, name)) if name.startswith("item") else title(name)
        rows = fields_of(one["call"], one["given"], moves)
        if "*" in name:                                                       # one place for all of them would pile them up
            some = [q["given"] for n, q in seen.told.items() if fnmatchcase(n, name)]
            rows = [q for q in rows if q["type"] != "place" or len({repr(hands.plain(g.get(q["path"]))) for g in some}) == 1]
        return {"name": name, "title": group, "fields": rows}
    return json_fields(shot, name)


def single(one, holds, word, town):
    """The fields of one house or one person, with what it has now."""
    from .ask import props
    from .schema import BLOCK, CHANGE, STYLE
    given = next((v for k, v in (one["given"].get(holds) or {}).items() if str(k) == word), {})
    if isinstance(given, str): given = {"style": given}
    given = dict(given or {})
    spec, now = (BLOCK, {}) if town else (CHANGE, {})
    if town and word in town.mesh.known:
        now = town.house(word)
        now["style"] = {**now["style"], **settled(given.get("style"), book_of("", "style"))[1]}
    rows = []
    for k, q in props(spec).items():
        value = given.get(k, now.get(k))
        if k == "style":
            row, whole = settled(value, book_of("", "style"))
            if f := field(k, k, row.get("like"), {"type": "string"}, None, "What the house is built like.", book_of("", "style")): rows.append((0, f))
            for key, inner in props(STYLE).items():
                if key != "like" and (f := field(f"style.{key}", key, whole.get(key), inner, None, words_for(key, "town" if key in LIFE else "style", inner, None, True), book_of("", key))):
                    rows.append((0 if key in (now.get("style") or given.get("style") or {}) else 2, f))
        elif f := field(k, k, value, q, None, words_for(k, "town" if town else "", q, None), book_of("", k)): rows.append((0 if k in given else 1, f))
    return [f for _, f in sorted(rows, key=lambda q: q[0])]


def json_fields(shot, name):
    from .hand import at_path, names_of, shape_at, takes
    from .schema import MATERIAL
    from fnmatch import fnmatchcase
    from copy import deepcopy
    scene, said = deepcopy(shot.written), name
    if "*" in name and not (name := next((k for k in names_of(scene) if fnmatchcase(k, name)), None)): raise ValueError(f"Nothing here is called {said}")
    node, kind, path = at_path(scene, name)
    given = dict(node)
    if path.startswith("objects."):
        kind, whole = shape_at(scene, name)
        given = {**whole, **node}
        if "material" in given or "materials" in scene and kind not in ("building", "car", "crowd", "plant", "land", "person", "measured", "group", "city"):
            given.update({k: v for k, v in scene["materials"][given.get("material") or next(iter(scene["materials"]))].items() if k not in given})
    else: path = path.replace("lamp.", "lamps.")
    tracks = scene.get("tracks", {})
    moves = {t[len(path)+1:].split(".")[0] for t in tracks if t.startswith(path+".")} | {t.split(".")[2] for t in tracks if given.get("material") and t.startswith(f"materials.{given['material']}.")}
    if kind == "group": rows = [f for k in ("position", "rotation", "scale") if (f := field(k, k, given.get(k), OBJECT[k], (1, 1, 1) if k == "scale" else (0, 0, 0), words_for(k, "", OBJECT[k], None), ()))]
    else: rows = fields_of(kind, {k: v for k, v in given.items() if k not in ("shape", "material", "objects", "except")}, moves, True)
    return {"name": said, "title": title(said.rstrip("*-_ ").rpartition(".")[2] if not said.rpartition(".")[2].isdigit() else said), "fields": rows}


def keep(ready, ask):
    """A new take with the changes in it, and its source beside the takes. What was there before stays as it is."""
    from .agent import TAKES, digest
    from .quality import OPTIONS
    from .render import render
    shot, at, _ = ready.open({**ask, "view": None})
    hand, python = ask.get("hand") or {}, isinstance(shot, Script)
    kept = Path(ask.get("receipt") or Path(ask["take"])/"receipt.json")
    known = json.loads(kept.read_text()).get("name") if kept.is_file() else None
    word = re.sub(r"[^\w-]+", "-", str(ask.get("name") or known or Path(ask.get("scene") or ready.key[4] or "shot").stem)).strip("-") or "shot"
    ending = ".py" if python else ".json"
    file = next(f for f in (TAKES/f"{word}{'' if k == 1 else f'-{k}'}{ending}" for k in range(1, 100000)) if not f.exists())
    if python:
        from hashlib import sha256
        text = ready.first.text.decode() if isinstance(ready.first.text, bytes) else ready.first.text
        data = hands.signed(text, hands.both(ready.own, hand)).encode()
        mark = sha256(data).hexdigest()[:20]
    else:
        scene = hands.written(ready.first.written, hand)
        data, mark = (json.dumps(scene, indent=2)+"\n").encode(), digest(scene)
    with file.open("xb") as out: out.write(data)
    try:
        if python:
            live.ran(file, data)                                              # it is what ran here, with other numbers in one table
            fresh = Script(file)
        else:
            fresh = type(shot)(scene)
            fresh.name = file.stem
        look = {k: v for k, v in ready.look.items() if k in OPTIONS and k != "codec"}
        out = render(fresh, "preview", {**look, "at": min(at, fresh.data["duration"]), "size": "hd"}, mark)
    except BaseException:
        file.unlink()                                                         # it may need a file that lies beside the first one
        raise
    return {"take": str(TAKES/out["take"]), "file": str(file)}
