"""What a hand changes in a shot, as one plain table that the shot itself carries.

    HAND = {"town": {"neon": .6}, "light": {"time": 19.5}, "tube-*": {"emission": 2}}

Each row belongs to one thing by its name on the stage and is laid over the arguments of the call that puts it there, before
the call runs. Dictionaries merge, everything else replaces. A thing without a name= has the one the stage gives it, item0,
item1 and so on. What has no place of its own goes by its call: camera, light, world. A star stands for any letters. One person
or one house is crowd.12 or town.arcade+2, and False there leaves it out. There is no list of what can be changed. Whatever
the call takes, the hand can set, and a field of the row a call takes, as neon is of a town, needs no more than its own name.
In a JSON scene the same row is written into the scene at its path, so a scene needs no table."""
import ast
from copy import deepcopy
from difflib import get_close_matches
from fnmatch import fnmatchcase
from functools import lru_cache, partial
from inspect import Parameter, signature
from itertools import islice
import json
import pprint
import re

ONES = ("blocks", "except_", "except")       # arguments that hold single ones of many, each by its own name


def laid_out(hand):
    """The table of a shot, checked."""
    from .schema import Problem
    if not isinstance(hand, dict) or not all(isinstance(k, str) and (isinstance(v, dict) or v is False and "." in k) for k, v in hand.items()):
        raise Problem("HAND", 'Give a name and what to change of it, as in HAND = {"town": {"neon": .6}}')
    return hand


def merge(old, new):
    """What is new over what was there. A word that stands for a row stays the row it starts from."""
    if not isinstance(new, dict):
        return new
    if isinstance(old, (list, tuple)) and new and all(str(k).isdigit() and int(k) < len(old) for k in new):      # {"0": 236} is the first of them
        out = list(old)
        for k, v in new.items(): out[int(k)] = merge(out[int(k)], v)
        return type(old)(out)
    if not isinstance(old, dict):
        old = {} if old is None or isinstance(old, (bool, list, tuple)) or not isinstance(old, (str, int, float)) else {"like": old}
    out = dict(old)
    for k, v in new.items():
        k = next((own for own in out if str(own) == str(k)), k)
        out[k] = merge(out.get(k), v)
    return out


def both(hand, more):
    """One table with another laid over it."""
    return {**hand, **{name: merge(hand.get(name) or {}, row) for name, row in more.items()}}


def sections():
    from .schema import SCENE
    return SCENE["properties"]


def many(spec):
    """Whether a part of a scene holds things by names of their own."""
    return isinstance(spec.get("additionalProperties"), dict) and not spec.get("properties")


@lru_cache(maxsize=None)
def takes(name, scene=False):
    """All that a call of a shot takes, or a kind of thing in a JSON scene, each with what it is when nobody says and its schema."""
    from .ask import props
    from .schema import LAMP, MATERIAL, OBJECT, PERSON, SHAPES, USED_BY
    section = sections().get(name) or sections().get(name+"s") or {}
    section = props(section.get("additionalProperties", {}) if many(section) else section)
    if name == "person" and not scene: section = PERSON["properties"]
    about = lambda k: section.get(k) or OBJECT.get(k) or MATERIAL.get(k) or LAMP.get(k) or {}
    if scene:
        if name not in SHAPES: return {k: (None, q) for k, q in section.items()}
        from .direct import OWN
        call = takes(OWN.get(name, "add"))
        usual = lambda k: call.get({"position": "pos", "rotation": "rot"}.get(k, k), (None,))[0]
        mine = {k: q for k, q in OBJECT.items() if name in USED_BY.get(k, SHAPES) and k not in ("shape", "material", "objects", "except", "cover")}
        return {k: (usual(k), kind_of(name, k) or q) for k, q in {**mine, **{k: q for k, q in MATERIAL.items() if k not in mine}}.items()}
    from .direct import Stage
    from .swarm import Swarm
    from .titles import title
    method, out, rest = getattr(Stage, name), {}, False
    for k, p in signature(method).parameters.items():
        if p.kind is p.VAR_KEYWORD: rest = True
        elif k != "self" and p.kind is not p.VAR_POSITIONAL: out[k] = None if p.default is p.empty else p.default
    if rest:
        row = section or props(OBJECT.get(name, {}))
        out.update({k: out.get(k) for k in row} if row else {k: p.default for k, p in signature({"swarm": Swarm, "title": title}.get(name, Stage.add)).parameters.items()
                                                             if k not in out and p.default is not p.empty and p.kind is p.KEYWORD_ONLY})
    camera = props(sections()["camera"]) if getattr(method, "called", None) == "camera" else {}
    return {k: (default, kind_of(name, k) or camera.get(k) or props(camera.get("fly", {})).get(k) or about({"pos": "position", "rot": "rotation"}.get(k, k)))
            for k, default in out.items()}


def kind_of(name, k):
    """The schema of a field that means something else for each kind of thing."""
    from .schema import LAND, GROUND, PLANT, VEHICLE
    return {"land": LAND, "ground": GROUND, "plant": PLANT["kind"], "car": VEHICLE}.get(name) if k in ("kind", "land") else None


@lru_cache(maxsize=None)
def within(name, field, scene=False):
    """Which argument of a call takes a row that has this field, as town does for neon."""
    from .ask import props
    own = takes(name, scene)
    return None if field in own else next((k for k, (_, spec) in own.items() if field in props(spec)), None)


def open_ended(name):
    """Whether a call passes on what it does not know, so that somebody else says whether it is right."""
    from .direct import Stage
    return any(p.kind is p.VAR_KEYWORD for p in signature(getattr(Stage, name)).parameters.values())


def lacking(name, field, whose):
    """Say that a thing has no such field, and what it has."""
    from .ask import props
    from .schema import Problem
    own = takes(name)
    known = [*own, *(k for _, spec in own.values() for k in props(spec))]
    near = get_close_matches(str(field), known, 1, .55)
    raise Problem(f"HAND.{whose}.{field}", f"{whose} has no field {field}. "+(f"Try {near[0]}" if near else "It takes "+", ".join(own)))


def laid(name, given, row, whose):
    """The arguments of a call with the row of a hand over them."""
    given, own = dict(given), takes(name)
    for k, v in sorted(row.items(), key=lambda q: q[0] not in own):              # what a row starts from comes before its fields
        if k in own or (arg := within(name, k)) is None:
            if k not in own and not open_ended(name): lacking(name, k, whose)
            arg = k
        else:
            v = {k: v}
        if k == "color" and isinstance(v, (int, float)):
            from .schema import Problem
            raise Problem(f"HAND.{whose}.color", "Give a colour as #a0522d")
        given[arg] = merge(given[arg] if arg in given else own.get(arg, (None,))[0], v)
    return given


@lru_cache(maxsize=None)
def calls():
    from .ask import methods
    return frozenset(methods())


@lru_cache(maxsize=None)
def asked(name):
    """The signature of a call, without the stage."""
    from .direct import Stage
    q = signature(getattr(Stage, name))
    return q.replace(parameters=[p for k, p in q.parameters.items() if k != "self"])


def camera(name):
    from .direct import Stage
    return name == "camera" or getattr(getattr(Stage, name), "called", None) == "camera"


class Door:
    """What a shot calls s. Each call goes through here on its way to the stage. `told` is given what each thing was called with."""

    def __init__(self, stage, hand=(), told=None, look=None):
        self.__dict__.update(_stage=stage, _hand=hand, _told=told, _look=look, _names=set(), _met=set())
        if look: stage.camera(**look)

    def __getattr__(self, name):
        out = getattr(self._stage, name)
        if name not in calls(): return out
        self.__dict__[name] = out = partial(self._call, name, out)
        return out

    def __setattr__(self, name, value):
        setattr(self._stage, name, value)

    def __dir__(self):
        return dir(self._stage)

    def _call(self, name, method, /, *args, **given):
        stage = self._stage
        before = len(stage.meshes)
        if self._look and camera(name):              # somebody looks around, and the film's own camera waits
            if self._told is not None: self._tell(name, args, given, before)
            return None
        if (self._hand or self._told is not None) and (args or given or not getattr(method, "reads", False)):
            out = self._laid(name, method, args, given, before)
        else:
            out = method(*args, **given)
        if len(stage.meshes) > before: stage.placed += 1
        return out

    def _bound(self, name, args, given):
        """The arguments by their names, or None when the call itself has to say what is wrong with them."""
        try:
            given = asked(name).bind(*args, **given).arguments
        except TypeError:
            return None
        for k, p in asked(name).parameters.items():
            if p.kind is p.VAR_KEYWORD and k in given: given = {**{q: v for q, v in given.items() if q != k}, **given[k]}
        order = list(asked(name).parameters)
        if "pos" in order and "color" in order[:order.index("pos")] and not isinstance(given.get("color"), (str, type(None))):
            place = given.pop("color")                               # numbers in the color's place are where it stands
            if "pos" in given: given["scale"] = given["pos"]
            given["pos"] = place
        return dict(given)

    def _name(self, name, given):
        """What this call puts here is called this, by the stage or by the call itself."""
        stage = self._stage
        how = getattr(getattr(type(stage), name), "called", None)
        if given.get("name"): return given["name"]
        if callable(how): return how(stage, given)
        own = asked(name).parameters.get("name")
        word = how or (own.default if own else "" if "name" in takes(name) else name)
        if not word: return stage.unnamed()
        if word in sections() and not many(sections()[word]): return word
        return next(q for q in (word, *(f"{word}{k}" for k in range(2, 100000))) if q not in self._names)

    def _laid(self, name, method, args, given, before):
        bound = self._bound(name, args, given)
        if bound is None: return method(*args, **given)
        whose = self._name(name, bound)
        self._names.add(whose)
        rows = [(k, row) for k, row in self._hand.items() if "*" in k and fnmatchcase(whose, k)] if self._hand else []
        if whose in self._hand: rows.append((whose, self._hand[whose]))
        for k, row in rows:
            bound = laid(name, bound, row, k)
            self._met.add(k)
        if holds := next((k for k in ONES if k in takes(name)), None):
            for k, row in (self._hand or {}).items():
                if k.startswith(whose+"."):
                    bound[holds] = merge(bound.get(holds), {k[len(whose)+1:]: row})
                    self._met.add(k)
                    rows.append((k, row))
        out = method(**bound) if rows else method(*args, **given)
        if self._told is not None: self._note(name, whose, bound, before)
        return out

    def _tell(self, name, args, given, before):
        if (bound := self._bound(name, args, given)) is not None: self._note(name, self._name(name, bound), bound, before)

    def _note(self, name, whose, bound, before):
        meshes = self._stage.meshes
        self._told[whose] = dict(call=name, given=bound, keys=list(islice(meshes, before, None)))

    def first(self, name):
        """Say what the shot leaves unsaid: a light or a world of its own."""
        if name in calls() and name in sections() and not many(sections()[name]):
            stage, given = self._stage, laid(name, {}, self._hand[name], name)
            if missing := [k for k, p in asked(name).parameters.items() if p.default is p.empty and p.kind is not p.VAR_KEYWORD and k not in given]:
                from .schema import Problem
                raise Problem("HAND."+name, f"The shot never calls s.{name}, so give {', '.join(missing)} too")
            getattr(stage, name)(**given)
            stage.unsaid = stage.sky
            self._met.add(name)
            if self._told is not None: self._note(name, name, given, len(stage.meshes))

    def left(self):
        """The rows that met nothing at this moment."""
        return {*self._hand}-self._met

    def unknown(self, name):
        from .schema import Problem
        known = sorted(self._names)
        near = get_close_matches(name, known, 1, .6)
        raise Problem("HAND."+name, f"Nothing in this shot is called {name}. "+(f"Try {near[0]}" if near else "There is "+", ".join(known[:40])))


def at_path(scene, name):
    """Where something of a JSON scene is written, as the dictionary there. What is only said of one copy is made room for."""
    from .schema import Problem
    head, _, rest = name.partition(".")
    if name in sections() and not many(sections()[name]):
        if isinstance(scene.get(name), str): scene[name] = {"like": scene[name]}
        return scene.setdefault(name, {}), name, name
    if rest and head in sections() and many(sections()[head]) and rest in scene.get(head, {}):
        return scene[head][rest], head.removesuffix("s"), name
    node, shape, path = scene, "", "objects"
    for word in re.findall(r"\d+(?:\.\d+)*(?=\.|$)|[^.]+", name):
        if word[0].isdigit() and node is not scene:
            node, path = node.setdefault("except", {}).setdefault(word, {}), path+".except."+word
            continue
        inside = node.setdefault("objects", {}) if "except" in path.split(".")[-2:-1] else node.get("objects", {})
        if word not in inside and "except" not in path:
            near = get_close_matches(word, list(inside), 1, .6)
            raise Problem("HAND."+name, f"Nothing in this scene is called {name}. "+(f"Try {near[0]}" if near else "There is "+", ".join(inside)))
        node = inside.setdefault(word, {})
        path += ("" if path == "objects" else ".objects")+"."+word
        shape = node.get("shape", shape)
    return node, shape or "group", path


def shape_at(scene, name):
    """The kind of a thing, also of one copy, which is only written where it differs."""
    node, shape = scene, "group"
    for word in name.split("."):
        if word.isdigit(): continue
        node = node.get("objects", {}).get(word, {})
        shape = node.get("shape", shape)
    return shape, node


def names_of(scene):
    """The path of every object of a scene, those in groups too."""
    out = []
    def walk(node, before):
        for k, one in node.get("objects", {}).items():
            out.append(before+k)
            walk(one, before+k+".")
    walk(scene, "")
    return out


def written(scene, hand):
    """A JSON scene with what a hand changed written into it."""
    from .ask import props
    from .schema import MATERIAL, Problem
    scene = deepcopy(scene)
    for name, row in hand.items():
        for one in [k for k in names_of(scene) if fnmatchcase(k, name)] if "*" in name else [name]:
            if row is False:
                node, _, _ = at_path(scene, one.rpartition(".")[0])
                node.setdefault("except", {})[one.rpartition(".")[2]] = False
                continue
            node, kind, path = at_path(scene, one)
            objects = path.startswith("objects.")
            whole = shape_at(scene, one)[1] if objects else node
            own = takes(kind, True)
            for k, v in sorted(row.items(), key=lambda q: q[0] not in own):
                if objects and k in MATERIAL and own.get(k, (0, 0))[1] is MATERIAL[k] and "material" in whole or objects and k in MATERIAL and k not in own:
                    paint(scene, one, node, whole, k, v)
                    continue
                arg = None if k in own else within(kind, k, True)
                if arg: k, v = arg, {k: v}
                at = node.get(k, whole.get(k))
                node[k] = merge(at if at is not None else own.get(k, (None,))[0] if isinstance(v, dict) else None, v)
                still(scene, f"{path}.{k}", v)
    return scene


def paint(scene, name, node, whole, k, v):
    """Give one thing another look. A material that others wear too is copied first."""
    old = node.get("material") or whole.get("material") or next(iter(scene["materials"]))
    wearers = re.findall(rf'"material": "{re.escape(old)}"', json.dumps(scene.get("objects", {})))
    if len(wearers) > 1 or node.get("material") != old:
        new = re.sub(r"[^a-z0-9_-]", "-", name.lower())[:44]
        while new in scene["materials"]: new += "x"
        scene["materials"][new] = deepcopy(scene["materials"][old])
        for track, keys in list(scene.get("tracks", {}).items()):
            if track.startswith(f"materials.{old}."): scene["tracks"][f"materials.{new}."+track.split(".", 2)[2]] = deepcopy(keys)
        node["material"], old = new, new
    scene["materials"][old][k] = merge(scene["materials"][old].get(k), v)
    still(scene, f"materials.{old}.{k}", v)


def still(scene, path, value):
    """A hand on something that moves holds it still."""
    said = [path] if not isinstance(value, dict) else [f"{path}.{k}" for k in value]
    for track in [t for t in scene.get("tracks", {}) if any(t == q or t.startswith(q+".") for q in said)]:
        del scene["tracks"][track]
    if not scene.get("tracks", True): del scene["tracks"]


def signed(text, hand):
    """The text of a Python shot with this table in it, in the place of the one it had."""
    lines, tree = text.splitlines(keepends=True), ast.parse(text)
    said = "HAND = "+pprint.pformat(plain(hand), width=110, sort_dicts=False).replace("\n", "\n       ")+"\n"
    if olds := [n for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and any(getattr(q, "id", "") == "HAND" for q in getattr(n, "targets", None) or [n.target])]:
        for one in olds[:0:-1]: del lines[one.lineno-1:one.end_lineno]
        lines[olds[0].lineno-1:olds[0].end_lineno] = [said]
    else:
        start = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))), tree.body[-1])
        at = min([start.lineno, *(d.lineno for d in getattr(start, "decorator_list", ()))])-1
        while at and lines[at-1].lstrip().startswith("#"): at -= 1             # what is said above a function stays with it
        lines[at:at] = [said+"\n\n"]
    out = "".join(lines)
    ast.parse(out)
    return out


def plain(value):
    """A value as it is written in a file, without arrays."""
    if hasattr(value, "tolist"): value = value.tolist()
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return type(value)(plain(v) for v in value)
    return round(value, 6) if isinstance(value, float) else value
