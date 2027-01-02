"""Hair and cloth in files beside a glTF model.

A .glb has no strands and no cloth, so it carries simple ones. Beside it `hair.usda` with `hair.json`, `cloth.json` and
`collision.json` can say what they are. `found` picks the files that belong to a model, `read` checks them against it when
it is brought in and keeps their numbers with it, and `Worn` moves them with Ashen's cloth solver and draws them instead
of the simple ones. They are somebody else's files: only numbers and names are taken from them, no file they name is
opened, and what does not fit leaves the model as its own file has it, with a note. MODELS.md describes them."""
import json
import re
import stat
import sys

import numpy as np
from scipy.spatial import cKDTree

from . import cloth, fabrics, usd_read
from .model import WIDE, vertices
from .once import stamp

NAMES = ("hair.usda", "hair.json", "cloth.json", "collision.json")
VERSIONS = dict(hair=1, cloth=2, collision=1)
MOST = {".json": 8 << 20, ".usda": 64 << 20}                       # bytes
RATE, STEPS, SETTLE, SPAN, LONGEST = 96, 24, 1.5, 2, 600           # the motion is solved SPAN seconds at a time
NEAR = .1                                                          # how far from the model a hair may be rooted, in metres
CUT = .01                                                          # this far in one sample, and far more than around it, is a cut


class Bad(ValueError):
    """What is wrong with a file, in words for the notes."""


# ---- which files ----------------------------------------------------------------------------------
def found(model):
    """The files that belong to a glTF file, as {name: path}, and notes. Files named after it, such as figure.hair.json,
    are its own. Plain names are its own only when no other glTF file is in the folder."""
    folder = model.parent
    own, plain = ({n: p for n in NAMES if (p := folder/(start+n)).is_symlink() or p.exists()} for start in (model.stem+".", ""))
    wears = lambda files: any(n != "collision.json" for n in files)
    if wears(own):
        return own, []
    if not wears(plain):
        return {}, []
    if other := sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".glb", ".gltf") and p.name != model.name):
        return {}, [f"{', '.join(plain)} beside the model are not used, because the folder also holds {other[0][:60]}. "
                    f"Name the files of this model {model.stem}.{next(iter(plain))} and so on"]
    return plain, []


def signature(model):
    """What to remember of them, so that bring reads again when they change. None when there is nothing."""
    files, notes = found(model)
    return [[[p.name, list(stamp(p) or ())] for p in files.values()], notes] if files or notes else None


# ---- what they say --------------------------------------------------------------------------------
def data(files, name):
    if name not in files:
        raise Bad(f"{name} is not there")
    path = files[name]
    real = path.resolve()
    if real.parent != path.parent.resolve():
        raise Bad(f"{path.name} leads to a file outside its folder")
    about = real.stat()
    if not stat.S_ISREG(about.st_mode):
        raise Bad(f"{path.name} is not a plain file")
    if about.st_size > MOST[path.suffix.lower()]:
        raise Bad(f"{path.name} is too large")
    return path.read_bytes()


def document(files, kind):
    name = kind+".json"
    text = data(files, name)
    try:
        spec = json.loads(text.decode("utf-8-sig"))
    except (ValueError, RecursionError) as wrong:
        raise Bad(f"{name} cannot be read ({str(wrong)[:120]})") from None
    if not isinstance(spec, dict) or spec.get("format") != "ashen-sample-"+kind:
        raise Bad(f"{name} is not an ashen-sample-{kind} file")
    version = spec.get("version")
    if type(version) is int and version > VERSIONS[kind]:
        raise Bad(f"{name} is version {version}, newer than this Ashen reads ({VERSIONS[kind]})")
    if version != VERSIONS[kind]:
        raise Bad(f"{name} should be version {VERSIONS[kind]}")
    return spec


def number(spec, key, low, high, where):
    value = spec.get(key)
    if type(value) not in (int, float) or not low <= value <= high:
        raise Bad(f'{where}: "{key}" should be a number from {low:g} to {high:g}')
    return value


def listed(spec, key, kind, most, where):
    value = spec.get(key)
    if not isinstance(value, list) or len(value) > most or not all(type(v) is kind for v in value):
        raise Bad(f'{where}: "{key}" should be a list of at most {most}')
    return value


def point(spec, key, where):
    value = spec.get(key)
    if not isinstance(value, list) or len(value) != 3 or not all(type(v) in (int, float) and abs(v) <= 100 for v in value):
        raise Bad(f'{where}: "{key}" should be three numbers in metres')
    return value


class Body:
    """The model as its file has it at rest, in metres and Ashen's axes."""

    def __init__(self, made):
        self.made, self.parts = made, made.parts
        shown = made.at(0, "none", measuring=True, dressed=False)[0]
        self.points = [vertices(mesh, slice(0, len(getattr(mesh, "rest", mesh).positions), 1)) @ M[:3, :3].T+M[:3, 3]
                       for _, mesh, M in shown]
        self.meshes = [getattr(mesh, "rest", mesh) for _, mesh, _ in shown]
        self.file = np.linalg.inv(made.axes)                          # from Ashen's axes back to those of the file

    def node(self, name, where):
        if not isinstance(name, str) or self.made.nodes.count(name) != 1:
            raise Bad(f"{where}: the model has no node called {str(name)[:60]}")
        return self.made.nodes.index(name)

    def surface(self, name, where):
        """A node and the parts drawn for it."""
        node = self.node(name, where)
        parts = [i for i, q in enumerate(self.parts) if q["node"] == node and "names" not in q]
        if not parts:
            raise Bad(f"{where}: {name[:60]} has no surface of its own in the model")
        return node, parts

    def ours(self, p):
        """Points of the file in Ashen's axes."""
        return p @ self.made.axes[:3, :3].T+self.made.axes[:3, 3]


def shapes(files, body, spec, where):
    """The shapes of collision.json that `spec` names, as rows of joint, end, radius, end, radius."""
    names = listed(spec, "collides_with", str, 64, where)
    if not names:
        return []
    every = {s.get("name"): s for s in listed(document(files, "collision"), "shapes", dict, 256, "collision.json")
             if isinstance(s.get("name"), str)}
    out = []
    for name in names:
        if name not in every:
            raise Bad(f"{where}: collision.json has no shape called {name[:60]}")
        s, here = every[name], f"collision.json, shape {name[:60]}"
        out.append([body.node(s.get("joint"), here), point(s, "a", here), number(s, "radius_a", .001, 1, here),
                    point(s, "b", here), number(s, "radius_b", .001, 1, here)])
    return out


def strands(files, curves):
    """Points, widths and colours of one BasisCurves prim. Only this layer is parsed, so nothing it refers to is opened."""
    text = data(files, "hair.usda")
    if not text.startswith(b"#usda"):
        raise Bad("hair.usda is not text USD")
    layer = usd_read.Layer("hair.usda")
    try:
        usd_read.Text(text.decode("utf-8"), layer, lambda *_: None)
    except (ValueError, RecursionError) as wrong:
        raise Bad(f"hair.usda cannot be read ({str(wrong)[:120]})") from None
    if layer.meta.get("upAxis", "Y") != "Y" or layer.meta.get("metersPerUnit", 1) != 1:
        raise Bad("hair.usda should be in metres with Y up")
    spec = layer.root
    for name in str(curves).strip("/").split("/"):
        spec = spec and spec.kids.get(name)
    if not spec or spec.type != "BasisCurves":
        raise Bad(f"hair.usda has no curves at {str(curves)[:60]}")

    def get(name, required=True):
        prop = spec.props.get(name)
        if prop is None or prop.default is usd_read.MISSING or prop.default is None:
            if required: raise Bad(f"hair.usda has no {name}")
            return None
        return prop.default

    if get("type", False) != "linear" or any(k.startswith("xformOp") for k in spec.props):
        raise Bad("hair.usda should hold linear curves without a transform")
    counts = np.asarray(get("curveVertexCounts"))
    n = len(counts)
    if not 0 < n <= 20000 or not 3 <= counts[0] <= 64 or (counts != counts[0]).any():
        raise Bad("hair.usda should hold 1 to 20000 strands, all of the same 3 to 64 points")
    k = int(counts[0])
    points, widths, color = (np.asarray(get(name), "f4") for name in ("points", "widths", "primvars:displayColor"))
    if points.shape != (n*k, 3) or not (np.abs(points) <= 100).all():
        raise Bad(f"hair.usda should have {n*k} points of three numbers in metres")
    if widths.size not in (1, n, n*k) or not ((widths > 0) & (widths <= .05)).all():
        raise Bad("hair.usda: widths should be above 0 and at most 0.05 m, one for all, each strand or each point")
    widths = widths.reshape(n, k) if widths.size == n*k else np.broadcast_to(widths.reshape(-1, 1), (n, k))
    if color.shape not in ((1, 3), (n, 3)) or not ((color >= 0) & (color <= 1)).all():
        raise Bad("hair.usda: displayColor should be 0 to 1, one for all or for each strand")
    return points.reshape(n, k, 3), np.array(widths), np.array(np.broadcast_to(color, (n, 3)))


def hair(files, body):
    spec, where = document(files, "hair"), "hair.json"
    points, widths, color = strands(files, spec.get("curves"))
    n, k = points.shape[:2]
    node, parts = body.surface(spec.get("replaces_node"), where)
    joints = listed(spec, "root_joint", str, n, where)
    guide = listed(spec, "guide_of_strand", int, n, where)
    if len(joints) != n or len(guide) != n:
        raise Bad(f"hair.json should name one joint for each strand and one guide for each of the {n}")
    if not all(0 <= g < n and guide[g] == g for g in guide) or len(set(guide)) > 2000:
        raise Bad("hair.json: guide_of_strand should name at most 2000 guides, which name themselves")
    pinned = spec.get("pinned_points")
    if type(pinned) is not int or not 1 <= pinned < k:
        raise Bad(f'hair.json: "pinned_points" should be a whole number from 1 to {k-1}')
    numbers = {key: number(spec, word, low, high, where) for key, word, low, high in (
        ("hold", "shape_hold_per_s2", 0, 1e4), ("factor", "shape_hold_tie_factor", 0, 1e3),
        ("bend", "bend_compliance_times_mass_s2", 0, 1), ("damping", "damping_per_s", 0, 100),
        ("friction", "friction", 0, 1), ("margin", "collider_margin_m", 0, .05))}
    index = {name: body.node(name, where) for name in set(joints)}
    # Hair of another figure with the same joint names would hang in the air.
    near = np.concatenate([spread(p, body.meshes[i].corners) for i, p in enumerate(body.points) if i not in parts] or [body.points[parts[0]]])
    if cKDTree(near).query(body.ours(points[:, 0]))[0].max() > NEAR:
        raise Bad("The hair of hair.usda is not on the model: a root is more than 10 cm from its surface")
    arrays = dict(points=points, widths=widths, color=color, joint=np.array([index[j] for j in joints], "i4"), guide=np.array(guide, "i4"))
    return dict(numbers, replaces=node, pinned=pinned, shapes=shapes(files, body, spec, where)), arrays


def spread(points, corners, spacing=.02):
    """Points spread over a surface, its own among them."""
    t = points[np.asarray(corners).reshape(-1, 3)]
    area = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)/2
    rng = np.random.default_rng(0)
    pick = rng.choice(len(t), int(min(2e5, area.sum()/spacing**2))+1, p=area/area.sum()) if area.sum() > 0 else []
    u, v = rng.random((2, len(pick), 1))
    u, v = np.where(u+v > 1, 1-u, u), np.where(u+v > 1, 1-v, v)
    t = t[pick]
    return np.concatenate((points, t[:, 0]+u*(t[:, 1]-t[:, 0])+v*(t[:, 2]-t[:, 0])))


def sheets(files, body):
    rows = listed(document(files, "cloth"), "cloths", dict, 8, "cloth.json")
    if not rows:
        raise Bad("cloth.json has no cloth")
    out, names = [], set()
    for spec in rows:
        name = spec.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or name in names:
            raise Bad("cloth.json: each sheet needs a name of its own, of letters, numbers, - and _")
        names.add(name)
        where = f"cloth.json, sheet {name}"
        _, mesh = body.surface(spec.get("mesh_node"), where)
        node, parts = body.surface(spec.get("replaces_node"), where)
        # Seams and hard edges split points, which the cloth has to hold together.
        corners = [np.asarray(body.meshes[i].corners).reshape(-1, 3) for i in mesh]
        begin = np.cumsum([0]+[len(body.points[i]) for i in mesh])
        all_ = np.concatenate([body.points[i] for i in mesh])
        _, first, where_ = np.unique(np.round(all_*1e5).astype("i8"), axis=0, return_index=True, return_inverse=True)
        points = all_[first]
        tris = where_.reshape(-1)[np.concatenate([c+b for c, b in zip(corners, begin)])]
        tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])]
        if not len(tris) or len(points) > 20000:
            raise Bad(f"{where}: the mesh should have triangles and at most 20000 points")
        topology = spec.get("topology")
        if isinstance(topology, dict) and topology.get("triangle_count", len(tris)) != len(tris):
            raise Bad(f"{where}: triangle_count is not that of the mesh in the model")
        tree, held = cKDTree(points), np.full(len(points), -1, "i4")
        for pin in listed(spec, "pins", dict, len(all_), where):
            distance, i = tree.query(body.ours(np.array(point(pin, "rest_position", where), float)))
            if distance > 5e-4:
                raise Bad(f"{where}: a pin has no point of the mesh at its rest_position")
            if number(pin, "weight", 0, 1, where) >= .5:
                held[i] = body.node(pin.get("joint"), where)
        if (held < 0).all():
            raise Bad(f"{where}: no pin holds it")
        material = spec.get("material") if isinstance(spec.get("material"), dict) else {}
        numbers = {key: number(material, word, low, high, where) for key, word, low, high in (
            ("density", "areal_density_kg_per_m2", .01, 5), ("stretch", "stretch_stiffness_n_per_m", 1, 1e6),
            ("shear", "shear_stiffness_n_per_m", 0, 1e6), ("bend", "bend_stiffness_n_m", 0, 1),
            ("damping", "damping_per_s", 0, 100), ("friction", "friction", 0, 1), ("thickness", "thickness_m", 1e-5, .02))}
        if type(spec.get("self_collision")) is not bool:
            raise Bad(f'{where}: "self_collision" should be true or false')
        # Which point of the simple cloth lends each point its colour.
        shown = np.array([(i, k) for i in parts for k in range(len(body.points[i]))], "i4")
        colored = shown[cKDTree(np.concatenate([body.points[i] for i in parts])).query(points)[1]]
        arrays = dict(points=points @ body.file[:3, :3].T+body.file[:3, 3], tris=tris.astype("u4"), held=held, colored=colored)
        out.append((dict(numbers, name=name, replaces=node, self=spec["self_collision"], shapes=shapes(files, body, spec, where)), arrays))
    return out


def read(model, made, meta, arrays):
    """Check the files beside the file `model` against `made`, the model read from it, and keep what is right in `meta`
    and `arrays`. Returns the notes."""
    files, notes = found(model)
    if not files:
        return notes
    body, worn, used = Body(made), {}, []
    for kind, names, reader in (("hair", NAMES[:2], hair), ("cloth", NAMES[2:3], sheets)):
        if not any(n in files for n in names):
            continue
        try:
            got = reader(files, body)
        except Bad as wrong:
            notes.append(f"The model keeps its simple {kind}: {wrong}")
            continue
        except MemoryError:
            raise
        except Exception as wrong:                                 # a strange file ends in words, whatever it holds
            notes.append(f"The model keeps its simple {kind}: its files cannot be read ({type(wrong).__name__})")
            continue
        if kind == "hair":
            worn[kind], got = got
            arrays.update({f"worn.hair.{k}": v for k, v in got.items()})
        else:
            worn[kind] = [spec for spec, _ in got]
            arrays.update({f"worn.cloth{i}.{k}": v for i, (_, some) in enumerate(got) for k, v in some.items()})
        replaced = [worn[kind]] if kind == "hair" else worn[kind]
        used.append(f"{kind} from {files[names[0]].name} in place of {', '.join(made.nodes[q['replaces']] for q in replaced)}")
    if worn:
        meta["worn"] = worn
        notes.insert(0, "Files beside the model give its "+" and ".join(used))
    return notes


# ---- how they move and look -----------------------------------------------------------------------
def moved(p, M):
    return np.einsum("...ij,...j->...i", M[..., :3, :3], p)+M[..., :3, 3]


def cuts(where, until):
    """The times up to `until` when what the solver follows is somewhere else at once, as when a clip that does not end as
    it began starts over. where(t) gives some of those points."""
    at = np.array([where(i/RATE) for i in range(int(until*RATE)+1)], "f4")
    step = np.linalg.norm(np.diff(at, axis=0), axis=2)
    beside = np.pad(step, ((1, 1), (0, 0)))
    sudden = step-4*np.maximum(beside[:-2], beside[2:])
    out = []
    for i in np.flatnonzero(((step > CUT) & (sudden > 0)).any(1)):
        k, low, high = int(sudden[i].argmax()), i/RATE, (i+1)/RATE
        for _ in range(20):
            half = (low+high)/2
            x = where(half)[k]
            if np.linalg.norm(x-at[i, k]) < np.linalg.norm(x-at[i+1, k]): low = half
            else: high = half
        out.append(high)
    return out


class Strands:
    """The hair: the guides are simulated, and every other strand takes what its guide does beyond its own joint."""

    def __init__(self, spec, arrays, into, size):
        a = lambda k: arrays["worn.hair."+k]
        self.rest = moved(a("points"), into[None, None])
        self.widths, self.color, self.joint, guide = a("widths")*size, a("color"), a("joint"), a("guide")
        self.guides = np.flatnonzero(guide == np.arange(len(guide)))
        self.follows = np.searchsorted(self.guides, guide)
        self.spec, self.shapes, self.margin = spec, spec["shapes"], spec["margin"]
        self.name = "hair"
        self.by = np.repeat(self.joint[self.guides], self.rest.shape[1])         # the joint each particle goes with
        self.held = np.flatnonzero(np.arange(len(self.by)) % self.rest.shape[1] < spec["pinned"])

    def carried(self, M):
        return moved(self.rest, M[self.joint][:, None])

    def solver(self, move):
        spec, rest = self.spec, self.rest[self.guides]
        n, k = rest.shape[:2]
        at = np.arange(n*k).reshape(n, k)
        links = [np.column_stack((at[:, :-s].ravel(), at[:, s:].ravel())) for s in (1, 2, 3) if s < k]
        give = [np.full(len(q), soft) for q, soft in zip(links, (0, spec["bend"], 4*spec["bend"]))]
        first = spec["pinned"]
        free = np.ones((n, k))
        free[:, :first] = 0
        s = np.clip((np.arange(k)-first+1)/(k-first), 0, 1)
        hold = np.tile(spec["hold"]*(1+spec["factor"]*(1-s)**3), (n, 1))
        # The strands are the hair at rest under gravity. Each spring pulls to a target that much higher, to carry the weight.
        lift = np.where((free > 0) & (hold > 0), 9.81/np.maximum(hold, 1e-9), 0)
        joint = self.joint[self.guides]

        def pins(t):
            out = moved(rest, move(t)[joint][:, None])
            out[..., 2] += lift
            return out.reshape(-1, 3)

        sim = cloth.Cloth(rest.reshape(-1, 3), np.concatenate(links), freedom=free.ravel(), give=np.concatenate(give),
                          damping=spec["damping"], grip=spec["friction"], hold=hold.ravel())
        return sim, pins

    def mesh(self, M, solved):
        from .hair import ribbons
        out = self.carried(M)
        if solved is not None:
            out += (solved.reshape(len(self.guides), -1, 3)-out[self.guides])[self.follows]
        return ribbons(out, self.widths, self.color, taper=(1, 1), scale=1.)


class Sheet:
    """One cloth: the mesh of the model, simulated from its pins and drawn with its thickness."""

    def __init__(self, i, spec, arrays, into, size, model):
        a = lambda k: arrays[f"worn.cloth{i}.{k}"]
        self.rest, self.tris, joint = moved(a("points"), into[None]), a("tris"), a("held")
        self.held = np.flatnonzero(joint >= 0)
        self.by = joint[self.held][cKDTree(self.rest[self.held]).query(self.rest)[1]]       # that of the nearest pin
        self.spec, self.shapes, self.name, self.thickness = spec, spec["shapes"], spec["name"], spec["thickness"]*size
        self.margin = spec["thickness"]/2
        self.fabric = cloth.Fabric(self.tris, len(self.rest), rounds=0, thickness=self.thickness)
        self.color, self.finish = colors(model, a("colored"))

    def solver(self, move):
        held = self.held

        def pins(t):
            out = self.rest.copy()
            out[held] = moved(self.rest[held], move(t)[self.by[held]])
            return out

        spec = self.spec
        args = fabrics.fabric({k: spec[k] for k in ("density", "stretch", "bend", "friction")} | dict(shear=max(spec["shear"], 1e-3)),
                              self.rest, self.tris, fixed=np.isin(np.arange(len(self.rest)), held))
        return cloth.Cloth(self.rest, **args, damping=spec["damping"], apart=self.thickness if spec["self"] else 0), pins

    def mesh(self, M, solved):
        return self.fabric.mesh(self.rest if solved is None else solved, self.color, roughness=self.finish[0], metallic=self.finish[1])


def colors(model, colored):
    """The linear colour of the simple cloth at each of these (part, point), and its roughness and metal."""
    out = np.ones((len(colored), 3), "f4")
    for i in np.unique(colored[:, 0]):
        q = model.parts[i]
        mesh, at = model.meshes[q["mesh"], q["paint"]], colored[:, 0] == i
        paint, wrap = mesh.paint, mesh.wrap[colored[at, 1]]
        ink = (wrap[:, 2].copy().view("u1").reshape(-1, 4)[:, :3]/255)**2.2*paint.numbers[:3]
        if (picture := paint.pictures[0]) is not None:
            x, y = (wrap[:, :2] % 1*picture.shape[1::-1]).astype(int).T
            ink *= (picture[y, x, :3]/255)**2.2
        out[at], finish = ink, paint.numbers[4:6]
    return out, [float(v) for v in finish]


class Worn:
    """The hair and cloth of one model. Their motion follows its clip and pose and is solved once for all who ask."""

    def __init__(self, model):
        spec, arrays = model.meta["worn"], model.arrays
        self.model, into = model, model.place @ model.axes
        size = float(np.cbrt(abs(np.linalg.det(into[:3, :3]))))
        self.into, self.size = into, size
        self.things = [Strands(spec["hair"], arrays, into, size)] if "hair" in spec else []
        self.things += [Sheet(i, q, arrays, into, size, model) for i, q in enumerate(spec.get("cloth", ()))]
        replaced = {q["replaces"] for q in [spec.get("hair"), *spec.get("cloth", ())] if q}
        self.hidden = [i for i, q in enumerate(model.parts) if q["node"] in replaced]
        taken = {q["name"] for q in model.parts}
        self.names = []
        for thing in self.things:
            name, k = thing.name, 2
            while name in taken:
                name, k = f"{thing.name}.{k}", k+1
            taken.add(name)
            self.names.append(name)
        self.rest = np.linalg.pinv(model.stand(0, "none")[0])
        self.trouble = None
        self.forget()

    def forget(self):
        """Drop the solved motion."""
        self.kept = {}

    def __getstate__(self):
        return {**vars(self), "kept": {}}

    def capsules(self, thing, M):
        """The shapes a thing can touch, posed, as the cloth solver takes them."""
        rows = []
        for joint, a, ra, b, rb in thing.shapes:
            a, b = (moved(moved(np.array(p, float), self.into), M[joint]) for p in (a, b))
            rows.append((*a, (ra+thing.margin)*self.size, *b, (rb+thing.margin)*self.size))
        return np.array(rows, "f4").reshape(-1, 8)

    def solved(self, t, clip, pose):
        """Where the guides and the sheets are at t, by a function of time for each of them."""
        checking = cloth.recordings.get() is not None               # a check solves single steps, which nothing may keep
        key, until = repr((clip, pose)), min(LONGEST, (int((t+.1)//SPAN)+1)*SPAN)
        if not checking and (got := self.kept.get(key)) and got[0] >= until:
            return got[1]
        joints = {}

        def move(s):
            if s not in joints:
                joints[s] = self.model.stand(s, clip, pose)[0] @ self.rest
            return joints[s]

        out = []
        for thing in self.things:
            out.append(self.recorded(thing, move, until))
        if not checking:
            while len(self.kept) >= 4: del self.kept[next(iter(self.kept))]
            self.kept[key] = until, out
        return out

    def recorded(self, thing, move, until):
        """One thing solved up to `until`. It starts from its rest shape, carried to the opening pose. Where the motion is
        cut, it is carried across the same way, so the jump neither throws it nor leaves it inside the body."""
        sim, pins = thing.solver(move)
        bodies = lambda s: self.capsules(thing, move(s))
        probe = thing.held[::max(1, len(thing.held)//64)]
        jumps = cuts(lambda s: np.concatenate((pins(s).reshape(-1, 3)[probe], bodies(s)[:, :3], bodies(s)[:, 4:7])), until)
        spans = []
        for start, end in zip((0, *jumps), (*jumps, until)):
            by = (move(start) @ np.linalg.pinv(move(start-1e-5)) if start else move(0))[thing.by]
            sim.p[:], sim.v[:] = moved(sim.p, by), np.einsum("nij,nj->ni", by[:, :3, :3], sim.v)
            sim.pins, sim.bodies = np.array(pins(start), "f4"), bodies(start)
            spans.append((start, sim.record(end-start-(1e-5 if end < until else 0), rate=RATE, steps=STEPS,
                                            settle=0 if start else SETTLE, pins=lambda s, a=start: pins(a+s),
                                            bodies=lambda s, a=start: bodies(a+s))))
        return lambda t: next(at(t-start) for start, at in reversed(spans) if t >= start or not start)

    def parts(self, shown, t, clip, pose):
        """The parts of the model with the simple hair and cloth out of sight and the real ones after them. When the solver
        fails, the simple ones stay in sight and it is said once."""
        t = min(LONGEST, max(0., float(t)))
        M = self.model.stand(t, clip, pose)[0] @ self.rest
        try:
            if self.trouble: raise RuntimeError(self.trouble)
            meshes = [thing.mesh(M, at(t)) for thing, at in zip(self.things, self.solved(t, clip, pose))]
        except MemoryError:
            raise
        except Exception as wrong:
            if not self.trouble:
                self.trouble = f"{type(wrong).__name__}: {wrong}"
                print(f"The model keeps its simple hair and cloth, as theirs cannot be moved ({self.trouble})", file=sys.stderr)
            meshes = [thing.mesh(M, None) for thing in self.things]
        out, gone = list(shown), np.diag([WIDE, WIDE, WIDE, 1.])
        for i in () if self.trouble else self.hidden:
            out[i] = (*out[i][:2], gone)
        return out+[(name, mesh, gone if self.trouble else np.eye(4)) for name, mesh in zip(self.names, meshes)]
