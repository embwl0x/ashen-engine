"""Hair as a place to put things: on="amy.hair", on="amy.hair.behind the left ear", on="amy.hair.12 all round".

A spot is found once, on the hair at rest, by a ray from the middle of the head: where the last of the hair lies along it. Its
frame has z out of the hair and y up along the head. What is set there goes down until it touches and a little further, by its
size, and the hair under it gives way: it is pressed below the underside of the thing and lies in its shade. Then the spot goes
wherever the hair around it goes. Nothing is told to the thing itself, so anything can be set into any hair."""
from copy import copy
import re
from weakref import ref

import numpy as np

from .haircut import PLACES
from .once import ByteCache
from .sculpt import Figure, norm

WORDS = {**PLACES, "back":(0,24), "left temple":(128,14), "right temple":(-128,14), "above left ear":(102,17), "above right ear":(-102,17),
         "behind left ear":(66,3), "behind right ear":(-66,3)}
STANDS = "bun", "tail", "braid", "knot", "tie"          # where the hair itself says it is
USUAL = "above left ear"
ROUND = 38, 14                                          # how high a wreath lies, in degrees up from the eyes, and how much higher in front than behind
MIDDLE = np.float32([0, .01, .015])                     # from the joint of a person's eyes to the middle of the skull, in metres on somebody 175 cm tall
DEEP, MOST = (.04, .10), .012                           # how far a thing goes in, in its own sizes, and never more than this many metres
RIM = .008                                              # metres beside a thing over which hair comes back up to where it lay
SHADE = .5                                              # how much of the light a thing keeps from the hair right under it
OVER = .05                                              # share of the hairs that lie over the rim of a thing
FEW = 24
MANY, LEAST = 400, .1                                   # the most things in a row, and how small they get there at least, beside their own size


def fail(why):
    from .schema import Problem
    raise Problem("on", why)


def plain(words):
    return " ".join(w for w in re.sub(r"[_\-](?!\d)", " ", str(words).lower()).split() if w not in ("the", "of", "her", "his", "their", "its", "in", "at", "on"))


def heading(place):
    """The way a pair of degrees points, [round from the back to the left, up from the eyes], as in haircut.pointed()."""
    a, b = np.radians(np.asarray(place, float)).T
    return np.stack((np.sin(a)*np.cos(b), np.cos(a)*np.cos(b), np.sin(b)), -1)


def way(words):
    """The way from the middle of the head that a word or a pair of degrees means, or the word itself where the hair has to say."""
    if words in WORDS: return heading(WORDS[words])
    if words.removeprefix("left ").removeprefix("right ") in STANDS: return words
    if (m := re.fullmatch(r"(-?\d+(?:\.\d+)?)[ ,]+(-?\d+(?:\.\d+)?)", words)): return heading([float(v) for v in m.groups()])
    fail(f"No spot in hair called {words}. Try "+", ".join([*WORDS, *STANDS[:2]])+", or degrees round from the back to the left and up from the eyes, such as 75,20")


def read(words):
    """What was said after hair as (how many or None, the kind of line, the ways it goes through)."""
    said = plain(words) or USUAL
    m = re.fullmatch(r"(?:(\d+|row|wreath)\s+)?(?:(all round)|(from) (.+?)(?: over (.+?))? to (.+)|(round) (.+))", said)
    if not m: return 1, "spot", [way(said)]
    count = int(m[1]) if m[1] and m[1].isdigit() else None
    if count is not None and not 1 <= count <= MANY: fail(f"Set 1 to {MANY} things in a row")
    if m[2]: return count, "ring", []
    if m[3]: return count, "row", [way(q) for q in (m[4], m[5], m[6]) if q]
    return count, "round", [way(m[8])]


class Hair:
    """The hair of one head at rest, or its skin where none grows: points `p` in metres round the middle of the head, the ways
    its own x, y, z go as those of the head. `k` is its size beside somebody 175 cm tall, and `roots` are the points where hairs leave the skin."""
    def __init__(self, p, k, roots=None):
        self.p, self.k, self.made = p.astype("f4"), k, {}
        self.roots = self.p[[] if roots is None else roots]
        self.far = np.linalg.norm(self.p, axis=1)

    def beside(self, q):
        """Which point is nearest to each of a few places."""
        key = q.astype("f4").tobytes()
        if key not in self.made:
            near = np.flatnonzero(((self.p-np.float32(q.mean(0)))**2).sum(1) < (np.ptp(q, axis=0).max()+.06*self.k)**2)
            if not len(near): near = np.arange(len(self.p))
            self.made[key] = near[np.stack([((self.p[near]-one)**2).sum(1).argmin() for one in np.float32(q)])]
        return self.made[key]

    def along(self, d, wide=.012):
        """How far out the last of the hair lies along a ray. A few stray hairs are not the last of it."""
        for wide in np.array([1, 1.7, 3, 6])*wide*self.k:
            t = self.p @ np.float32(d)
            near = np.flatnonzero((t > 0) & (self.far**2-t*t < wide*wide))
            if len(near) >= FEW: return float(np.quantile(t[near], .95))
        return None

    def grown(self, d, wide):
        """The way itself, or where nothing grows along it, as on a forehead, one a little further up in the hair."""
        up = heading(WORDS["crown"])
        for step in range(30):
            q = slerp([d, up], [min(1., np.radians(2*step)/max(np.arccos(np.clip(d @ up, -1, 1)), 1e-3))])[0]
            t = self.p @ np.float32(q)
            if np.count_nonzero((t > 0) & (self.far**2-t*t < (.012*self.k)**2)) < FEW: continue
            return q if not step else slerp([d, up], [min(1., (np.radians(2*step)+.7*wide/.1)/max(np.arccos(np.clip(d @ up, -1, 1)), 1e-3))])[0]
        return d

    def stands(self, words):
        """The way to where the hair stands furthest off the head: a bun, a knot, the middle of a tail or where that is tied."""
        side, x = words.split()[0], self.p[:, 0]
        if words.endswith("tie"): return self.tied(side)
        some = (self.p[:, 2] > -.09*self.k) & (self.far > .118*self.k) & (self.p[:, 1] > -.03*self.k)
        if words.endswith(("tail", "braid")): some |= (self.far > .118*self.k) & (self.p[:, 1] > 0)
        if side in ("left", "right"): some &= (x > .01*self.k) if side == "left" else (x < -.01*self.k)
        some = np.flatnonzero(some)
        if len(some) < FEW: fail(f"No {words} in this hair. Try "+", ".join(WORDS))
        q = self.p[some]
        if words.endswith(("tail", "braid")):                         # halfway down what hangs
            z = q[:, 2]
            return norm(np.median(q[abs(z-np.median(z)) < .02*self.k], axis=0).astype(float))
        out = q/self.far[some, None]
        cell = np.floor(out*7).astype(int) @ (400, 20, 1)
        _, at, many = np.unique(cell, return_inverse=True, return_counts=True)
        reach = np.bincount(at, self.far[some])/many
        reach[many < .15*many.max()] = 0
        return norm(q[at == reach.argmax()].mean(0).astype(float))

    def tied(self, side):
        """The way to where the hair is held: nowhere else does so much of it go through so little room."""
        from scipy.ndimage import gaussian_filter
        if ("tie", side) not in self.made:
            i, n = np.floor(self.p/(.012*self.k)).astype(int)+32, 64
            some = ((i >= 0) & (i < n)).all(1)
            if side in ("left", "right"): some &= (self.p[:, 0] > 0) == (side == "left")
            many = np.bincount(i[some] @ (n*n, n, 1), minlength=n**3)
            full = gaussian_filter(many.reshape(n, n, n).astype("f4"), .7)
            if full.max() < 10*np.median(many[many > 0]): fail("This hair is not tied. Try "+", ".join(WORDS))
            self.made["tie", side] = norm(np.array(np.unravel_index(full.argmax(), full.shape))-31.5)
        return self.made["tie", side]

    def falling(self, d, c):
        """Out of the hair where it is tied: away from the head, and as much up as what hangs from there leaves it, so ends of a ribbon
        lie along the tail and not across it."""
        out, k = norm(d*[1, 1, 0]), self.k
        q = self.p[(abs(self.p @ np.float32(np.cross(out, [0, 0, 1]))) < .012*k) & (self.p[:, 2] < c[2]-.07*k) & (self.p[:, 2] > c[2]-.12*k)]
        lean = np.quantile((q @ out-c @ out)/(c[2]-q[:, 2]), .98) if len(q) > FEW else 0
        return norm(out+[0, 0, np.clip(lean, .1, 1.2)])

    def frame(self, d, wide=.02):
        """The surface along a ray: its axes and its place. `wide` is how far round it counts, as wide as what goes there."""
        tied = isinstance(d, str) and d.endswith("tie")
        if isinstance(d, str): d = self.stands(d)
        key = tuple(np.round(d, 6)), round(wide, 4), tied
        if key in self.made: return self.made[key]
        d = self.grown(np.asarray(d, float), wide)
        t = self.along(d)
        if t is None: return None
        n, c, wide = d, t*d, wide*self.k
        near = self.p[np.linalg.norm(self.p-np.float32(c), axis=1) < 2.2*wide].astype(float)
        for _ in range(3):
            R = axes(n)
            q = (near-c) @ R
            q = q[(np.hypot(q[:, 0], q[:, 1]) < wide) & (q[:, 2] > -wide)]
            top = highest(q, wide/5)
            if len(top) < 6: break
            w = np.exp(-(top[:, 0]**2+top[:, 1]**2)/(.6*wide)**2)
            for _ in range(2):                                        # what lies far under the rest is a gap between locks
                a = np.linalg.lstsq(np.c_[top[:, :2], np.ones(len(top))]*w[:, None], top[:, 2]*w, rcond=None)[0]
                w = np.exp(-(top[:, 0]**2+top[:, 1]**2)/(.6*wide)**2)*np.exp(-(np.minimum(top[:, 2]-top[:, :2] @ a[:2]-a[2], 0)/(.25*wide))**2)
            new = norm(R @ [-a[0], -a[1], 1.])
            if new @ d < .35: break
            c, n = c+R[:, 2]*np.clip(a[2], -wide, wide), new
        if tied: n = self.falling(d, c)
        self.made[key] = axes(n), c
        return self.made[key]


def axes(n):
    """z out of the hair, y up along the head. On the very top y goes to the back, so that what faces -y looks ahead."""
    z = norm(np.asarray(n, float))
    y = np.array([0, .12, 1.])
    y = norm(y-z*(y @ z))
    return np.stack((np.cross(y, z), y, z), 1)


def highest(q, cell):
    """The top of a cloud of points in each square of a grid, as places."""
    i = np.floor(q[:, :2]/cell).astype(int)
    key = (i[:, 0]+4096)*8192+i[:, 1]+4096
    order = np.lexsort((q[:, 2], key))
    key, q = key[order], q[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    many = np.diff(np.r_[first, len(key)])
    keep = many >= 3
    return q[(first+(.92*(many-1)).astype(int))[keep]]


def slerp(ways, u):
    """Along a line over the head through some ways, evenly."""
    q = np.asarray(ways, float)
    steps = []
    for a, b in zip(q[:-1], q[1:]):
        w = np.arccos(np.clip(a @ b, -1, 1))
        if w > 3.1: fail("Say what the row goes over, such as from left over top to right")
        v = np.linspace(0, 1, 40)[:, None]
        steps.append((np.sin((1-v)*w)*a+np.sin(v*w)*b)/max(np.sin(w), 1e-9) if w > 1e-6 else np.repeat(a[None], 40, 0))
    line = np.concatenate(steps)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return norm(np.stack([np.interp(np.asarray(u)*s[-1], s, line[:, j]) for j in range(3)], 1))


def around(d, wide=24):
    """A ring of ways round one."""
    R, a = axes(d), np.linspace(0, 2*np.pi, 121)[:, None]
    return norm(np.cos(np.radians(wide))*R[:, 2]+np.sin(np.radians(wide))*(np.sin(a)*R[:, 0]+np.cos(a)*R[:, 1]))


def spots(hair, words, size=None, seed=0):
    """Where on this hair things go: axes and places at rest, and how large each is. In a row or a wreath each is turned, leant and
    sized a little differently, and none takes the room of the next. `size` is how wide one is, in metres."""
    count, kind, ways = read(words)
    wide = np.clip((size or .04)/2, .012, .05)/hair.k
    if kind == "spot":
        if (one := hair.frame(ways[0], wide)) is None: return None
        return one[0][None], one[1][None], np.ones(1)
    ways = [hair.stands(d) if isinstance(d, str) else d for d in ways]
    if kind == "row": line = slerp(ways, np.linspace(0, 1, 121))
    elif kind == "round": line = around(ways[0])
    else:
        a = np.linspace(0, 360, 121)-180                               # begins and ends in front
        line = heading(np.stack((a, ROUND[0]-ROUND[1]*np.cos(np.radians(a))), -1))
    far = [hair.along(d, .02) for d in line]
    if all(t is None for t in far): return None
    far = np.interp(np.arange(len(far)), [i for i, t in enumerate(far) if t is not None], [t for t in far if t is not None])
    far = np.convolve(np.pad(far, 6, "wrap" if kind != "row" else "edge"), np.hanning(15)[1:-1]/np.hanning(15).sum(), "valid")
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line*far[:, None], axis=0), axis=1))]
    closed, told, size = kind != "row", size, size or .04
    if count is None: count = min(MANY, max(3 if closed else 2, int(s[-1]/(.98*size))+(not closed)))
    gap = s[-1]/max(1, count-(not closed))
    if told and count > 1 and gap < LEAST*size:
        fail(f"{count} things {100*size:.1f} cm wide have no room in a row {100*s[-1]:.1f} cm long. Set fewer of them, make them smaller or the row longer")
    at = s[-1]*(np.arange(count)+.5*closed)/max(1, count-(not closed)) if count > 1 else s[-1:]/2
    line = norm(np.stack([np.interp(at, s, line[:, j]) for j in range(3)], 1))
    dice = np.random.default_rng(seed)
    much = np.clip(gap/size, LEAST, 1) if count > 1 else 1
    sizes = much*(1-.16*dice.random(count))
    spin, tilt = np.radians(dice.uniform(-28, 28, count)), np.radians(dice.uniform(-9, 9, (count, 2)))
    out = []
    for d, a, (b, c), z in zip(line, spin, tilt, sizes):
        one = hair.frame(d, np.clip(.5*size*z, .012, .05)/hair.k)
        if one is None: continue
        R = one[0] @ turned(b, c) @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        out.append((R, one[1], z))
    if not out: return None
    R, T, z = zip(*out)
    return np.array(R), np.array(T), np.array(z)


def turned(b, c):
    return np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])


# ---------------------------------------------------------------- whose hair

class Combed:
    """The hair of a built person, bent by the head, the chest and the wind."""
    def __init__(self, mesh):
        self.mesh, self.worn = mesh, mesh.strands
        self.turn, self.shift = np.asarray(mesh.turn, float), np.asarray(mesh.shift, float)
        self.k = mesh.head_scale                                       # not from the turn, which is a hair's breadth off in each frame
        rest = self.worn.hair_rest
        if "set" not in rest.__dict__: rest.__dict__["set"] = Hair(self.home(.5*(rest.positions[::2]+rest.positions[1::2])), 1., rooted(rest)[::2])
        self.hair = Sized(rest.__dict__["set"], self.k)

    def home(self, p):
        from .hair import EYES
        return p-np.float32([0, 0, .01*EYES])-MIDDLE

    def now(self, p):
        """Where places on the hair at rest are at this moment, in the mesh of the person."""
        from .hair import EYES
        q = (p/self.k+MIDDLE+[0, 0, .01*EYES]).astype("f4")
        rest = self.worn.hair_rest
        i = 2*self.hair.whole.beside(p/self.k)
        few = Figure(q, rest.normals[i], rest.surface[i], np.zeros(0, "u4"))
        few.out, few.box, few.alive, few.each = few.normals, rest.box, rest.alive, len(q)      # one thing sits in one lock
        return self.worn.finer(few).positions @ self.turn.T+self.shift

    def pressed(self, sets):
        """The person with the hair under these things pressed."""
        from .hair import EYES
        from .once import once
        lift = MIDDLE+np.float32([0, 0, .01*EYES])
        sets = tuple(one.within(1/self.k, lift) for one in sets)
        mesh, (key, style, color, far) = copy(self.mesh), self.mesh.grown
        rest = once(laid, key, style, color, far, sets)
        new = mesh.strands = self.worn.finer(rest)
        if hasattr(mesh, "body"):
            for k in ("positions", "normals", "tips"): mesh.__dict__.pop(k, None)
            first = len(mesh.body.positions)
        else:                                                         # one mesh for all of the person, where the renderer takes no parts
            first = len(mesh.positions)-len(rest.positions)
            mesh.positions = np.concatenate((mesh.positions[:first], (new.positions @ self.turn.T+self.shift).astype("f4")))
        mesh.surface = np.concatenate((mesh.surface[:first], np.column_stack((rest.surface[:, :3], mesh.surface[first:, 3:]))))
        if hasattr(mesh, "closer"):
            mesh.pieces, mesh.closer = list(mesh.pieces), dict(mesh.closer)
            j = next(j for j, q in enumerate(mesh.pieces) if q is self.worn)
            mesh.pieces[j] = new
            eyes, dots, _ = mesh.closer[j]
            mesh.closer[j] = eyes, dots, (once, laid, key, style, color, 0, sets)
        return mesh


class Sized:
    """Hair measured on one person, for somebody of another height."""
    def __init__(self, whole, k): self.whole, self.k = whole, k
    @property
    def p(self): return self.whole.p*np.float32(self.k)
    @property
    def roots(self): return self.whole.roots*np.float32(self.k)
    def along(self, d, wide=.012): return None if (t := self.whole.along(d, wide)) is None else t*self.k
    def stands(self, words): return self.whole.stands(words)
    def frame(self, d, wide=.02): return None if (one := self.whole.frame(d, wide)) is None else (one[0], one[1]*self.k)


class Bare:
    """A head without hair, or one that this shot only knows from outside: the points it has now, by the axes and the eyes of the head."""
    def __init__(self, p, R, eyes, k):
        q = (p-eyes) @ R/k-MIDDLE
        self.hair, self.R, self.eyes, self.k = Sized(Hair(q[(np.abs(q) < .22).all(1) & (q[:, 2] > -.16)], 1.), k), R, eyes, k

    def now(self, p): return (p+MIDDLE*self.k) @ self.R.T+self.eyes

    pressed = None


class Bound:
    """The head of a sculpture or of a figure from pictures: what its head bone holds, hair and all, and the hair that hangs from it."""
    def __init__(self, parts, headed, eye=None):
        self.parts, self.headed, self.eye = parts, headed, eye
        first = parts[0].rest
        self.painted = getattr(first, "worn", None) is not None and not getattr(parts[0], "lit", False) or first.surface is not None and len(first.surface) and first.surface[0, 5] == -8 and first.surface[0, 3] < .5
        if "set" not in first.__dict__: first.__dict__["set"] = self.gathered()
        self.mid, self.own, self.hair = first.__dict__["set"]

    def gathered(self):
        (a, b), neck, eyes = self.headed
        own, strands = [], [getattr(m.rest, "alive", None) == 11 for m in self.parts]
        for j, m in enumerate(self.parts):
            q = m.bind
            on = ((q["bone"] >= a) & (q["bone"] < b))*q["weight"].astype("f4")
            i = np.flatnonzero((on.sum(1) > .5*65535) | (strands[j] & (m.rest.positions[:, 2] > neck[2]-.5)))
            own.append(np.column_stack((np.full(len(i), j), i)))
        own = np.concatenate(own)
        p = np.concatenate([m.rest.positions[own[own[:, 0] == j, 1]] for j, m in enumerate(self.parts)]).astype("f4")
        if eyes is None:                                              # a creature or a mask: as far below its top as eyes lie on a person
            eyes = np.array([np.median(p[:, 0]), 0, np.quantile(p[:, 2], .995)-.6*(np.quantile(p[:, 2], .995)-neck[2])])
        level = p[abs(p[:, 2]-eyes[2]-.015) < .02]
        k = np.clip(np.quantile(abs(level[:, 0]-eyes[0]), .85)/.078, .2, 8) if len(level) > FEW else 1.
        front = np.quantile(level[:, 1], .02) if len(level) > FEW else eyes[1]-.02
        mid = np.array([eyes[0], front+.095*k, eyes[2]+.015*k])
        for m in own: m.setflags(write=False)
        roots = [rooted(m.rest)[own[own[:, 0] == j, 1]] if strands[j] else np.zeros((own[:, 0] == j).sum(), bool) for j, m in enumerate(self.parts)]
        return mid, own, Hair(p-mid.astype("f4"), k, np.concatenate(roots))

    def now(self, p):
        """Where places at rest are at this moment, held by what is beside them."""
        from .bones import bent
        own, out = self.own[self.hair.beside(p)], np.empty((len(p), 3))
        for j, m in enumerate(self.parts):
            if len(at := np.flatnonzero(own[:, 0] == j)):
                bind = m.bind[own[at, 1]].copy(); bind["own"] = bind["own"][0]
                out[at] = bent((p[at]+self.mid).astype("f4"), bind, self.seen(m))
        return out

    def seen(self, mesh):
        """Its bones, and how far a figure from pictures leans to the camera of this moment."""
        if self.eye is None or not getattr(mesh, "lean", None): return mesh.bones
        lean, R, T = mesh.lean
        return np.concatenate((mesh.bones[:mesh.kept], lean.rows(R, T, self.eye)))

    def pressed(self, sets):
        """For each part its mesh with the hair under these things pressed. A figure keeps its points: each that gives way is a row of
        how far and how dark, as a smile is, and its pictures stay as they are."""
        sets, out = [one.within(1, self.mid) for one in sets], []
        for j, m in enumerate(self.parts):
            rest = m.rest
            if getattr(rest, "worn", None) is None and getattr(rest, "alive", None) != 11: out.append(m); continue
            known = rest.__dict__.setdefault("pressed", {})
            name = tuple(one.name for one in sets)
            if getattr(rest, "worn", None) is not None:
                if name not in known:
                    known[name] = new = rows(rest, sets, self.own[self.own[:, 0] == j, 1])
                    for k in [k for k, v in known.items() if v is not new and v[0] == new[0]]: del known[k]
                m = copy(m)
                m.amounts = [*getattr(m, "amounts", ()), known[name]]
                m.room = next(q for q in rest.rooms if q.first == known[name][0]).taken()
            else:
                if name not in known:
                    if len(known) > 5: del known[next(iter(known))]
                    known[name] = Laid(rest, sets)
                m = copy(m)
                m.rest = known[name]
                m.__dict__.pop("made", None)
            out.append(m)
        return out


class Laid(Figure):
    """The strands of a sculpture with things set into them, at every distance."""
    def __init__(self, whole, sets):
        i, p, light = give(whole.positions, whole.corners, sets, strands=rooted(whole))
        self.whole, self.sets, self.alive, self.corners = whole, sets, whole.alive, whole.corners
        self.positions, self.surface = whole.positions.copy(), whole.surface.copy()
        self.normals, self.bind = whole.normals, whole.bind
        self.positions[i] = p
        self.surface[i, :3] *= light[:, None]
        for a in (self.positions, self.surface): a.setflags(write=False)
        self.box = None

    def seen(self, dot):
        few = self.whole.seen(dot)
        if few is self.whole: return self
        made = self.__dict__.setdefault("made", {})
        if id(few) not in made:
            few.bind = getattr(few, "bind", None) if hasattr(few, "bind") else self.whole.tie(few.own)
            made[id(few)] = Laid(few, self.sets)
        return made[id(few)]


class Guest:
    """What a mesh and its copies hold as long as they need their rows."""


class Room:
    """Where in the table of a figure the rows of one arrangement lie."""
    def __init__(self, first, long): self.first, self.long, self.guest = first, long, lambda: None
    def __reduce__(self): return Room, (self.first, self.long)          # nobody goes along to another process

    def taken(self):
        if (guest := self.guest()) is None: self.guest = ref(guest := Guest())
        return guest


def rows(rest, sets, own):
    """The points of a figure that give way, as rows for the table its face has, and where in it they lie."""
    from .muscles import CHANGE
    i, p, light = give(rest.positions, rest.corners, sets, some=own)
    new = np.zeros(len(i), CHANGE)
    new["at"], new["p"] = i, p-rest.positions[i]
    new["n"][:, 0] = np.log(light)
    had = np.zeros(0, CHANGE) if rest.looks is None else rest.looks
    # Something that moves in the hair needs other rows at each moment. They take the room of the first of a few before them that
    # nobody is drawn with any more, for everybody made from the same pictures shares this table.
    kept = rest.__dict__.setdefault("rooms", [])
    room = next((kept.pop(i) for i, q in enumerate(kept[:-3]) if q.long >= len(new) and q.guest() is None), None) or Room(len(had), int(1.3*len(new))+1)
    kept.append(room)
    first = room.first
    table = np.zeros(max(len(had), first+room.long), CHANGE)
    table[:len(had)] = had
    table[first:first+len(new)] = new
    table.setflags(write=False)
    rest.looks = table
    return first, len(new), 1.


def laid(key, style, color, far, sets):
    """The hair of a person, near or far, with things set into it. Made once for all frames in which they sit there."""
    from .act import strands
    from .once import once
    hair = once(strands, key, style, color, far)
    i, p, light = give(hair.positions, hair.corners, sets, strands=rooted(hair))
    out = copy(hair)
    for k in ("set", "pressed"): out.__dict__.pop(k, None)
    out.positions, out.surface = hair.positions.copy(), hair.surface.copy()
    out.positions[i] = p
    out.surface[i, :3] *= light[:, None]
    return out


# ---------------------------------------------------------------- what is set into it

class Thing:
    """How something looks to the hair it lies on: for each square of a grid across it, how high its underside lies above where it stands."""
    def __init__(self, p, t):
        self.name = hash((np.round(p, 5).tobytes(), t.tobytes()))
        self.size = float(2*np.quantile(np.hypot(p[:, 0], p[:, 1]), .98)) if len(p) else 0.
        self.high = float(p[:, 2].max()) if len(p) else 0.
        self.cell = c = float(np.clip(self.size/64, .0008, .008))
        q = sampled(p, t, c)
        self.low = np.floor(q[:, :2].min(0)/c).astype(int)-int(np.ceil(RIM/c))-1
        self.n = np.floor(q[:, :2].max(0)/c).astype(int)+int(np.ceil(RIM/c))+2-self.low
        if self.n.max() > 2048: fail("This is far too wide to set into hair. Give it a scale")
        i = np.floor(q[:, :2]/c).astype(int)-self.low
        flat = i[:, 0]*self.n[1]+i[:, 1]
        order = np.lexsort((q[:, 2], flat))
        flat, z = flat[order], q[order, 2]
        first = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
        self.under = np.full(self.n.prod(), np.inf)
        self.under[flat[first]] = np.maximum(z[first], 0)               # a stem goes in between the hairs and moves none
        self.under = self.under.reshape(self.n)
        self.over = np.maximum.reduceat(z, first)
        self.over = np.bincount(flat[first], self.over, self.n.prod()).reshape(self.n), np.bincount(flat[first], minlength=self.n.prod()).reshape(self.n).astype(float)

    def open(self, q):
        """How much light comes down to places in this thing from outside: less the deeper they lie between what is round them."""
        from scipy.ndimage import gaussian_filter
        high, there = (gaussian_filter(a, max(1, .07*self.size/self.cell), mode="constant") for a in self.over)
        i = tuple(np.clip(np.floor(q[:, :2]/self.cell).astype(int)-self.low, 0, self.n-1).T)
        return 1-.62*smooth(.03, .30, (high[i]/np.maximum(there[i], 1e-6)-q[:, 2])/self.size)


def sampled(p, t, cell):
    """Places all over a surface, no further apart than half a cell."""
    a, b, c = (p[t[:, j]] for j in range(3))
    long = np.maximum(np.linalg.norm(b-a, axis=1), np.linalg.norm(c-a, axis=1))
    k = np.clip(np.ceil(2*long/cell), 1, 64).astype(int)
    out = [p]
    for n in np.unique(k):
        if n == 1: continue
        some = k == n
        u, v = np.meshgrid(np.arange(n+1)/n, np.arange(n+1)/n)
        ok = u+v < 1+1e-6
        u, v = u[ok][:, None, None], v[ok][:, None, None]
        out.append((a[some]*(1-u-v)+b[some]*u+c[some]*v).reshape(-1, 3))
    return np.concatenate(out)


def smooth(a, b, x):
    x = np.clip((x-a)/(b-a), 0, 1)
    return x*x*(3-2*x)


LIGHT = norm(np.array([-.25, .5, 1.]))                  # where the light of its pictures comes from for what somebody wears, in the axes of the spot
carried = ByteCache(64 << 20)


def painted(mesh, material, thing, R, T):
    """A thing in the hair of a figure that carries the light of its pictures. It is seen by the same light, whatever that of the scene,
    so that goes into its colours, as it is in those of the hair. R and T say how it stands on its spot."""
    from .bring import PICTURE
    p, n = np.asarray(mesh.positions, float).reshape(-1, 3), np.asarray(mesh.normals, float).reshape(-1, 3)
    look = getattr(mesh, "surface", None)
    key = id(mesh.positions), thing.name, material.color, material.roughness, material.metallic, np.round(R, 4).tobytes(), np.round(T, 5).tobytes()
    if (kept := carried.get(key)) and kept[0] is mesh.positions: return kept[1]
    if look is None: look = np.tile(np.float32([*material.linear_rgb(), material.roughness, material.metallic, 0]), (len(p), 1))
    n = norm(n @ np.linalg.inv(R))
    d = n @ LIGHT
    rough, metal = np.clip(look[:, 3], .08, 1), look[:, 4]
    light = (.30+.74*np.clip((d+.25)/1.25, 0, 1))*thing.open(p @ R.T+T)
    shine = (1-rough)**2*np.maximum(d, 0)**(2/rough**2)
    new = np.zeros((len(p), 6), "f4")
    # Metal shows what is round it: the light, and a dark ground under a bright sky.
    new[:, :3] = look[:, :3]*(light*(1-metal)+metal*(.22+.5*smooth(-.1, .25, n[:, 1])+.9*smooth(.7, .97, d)))[:, None]+(.55*shine*(1-metal))[:, None]
    new[:, 5] = PICTURE
    np.clip(new[:, :3], 0, 1, new[:, :3])
    t = getattr(mesh, "corners", None)
    out = Figure(mesh.positions, mesh.normals, new, np.arange(len(p), dtype="u4") if t is None else t)
    if hasattr(mesh, "variety"): out.variety = mesh.variety
    new.setflags(write=False)
    carried.put(key, (mesh.positions, out))
    return out


class Set:
    """One thing where it sits in hair at rest: its frame, and how low the hair under it has to lie."""
    def __init__(self, R, T, scale, thing, seed):
        from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_erosion
        self.R, self.T, self.seed, self.reach = np.round(R, 6), np.round(T, 6), seed, 1.
        self.low, self.cell = thing.low, thing.cell*scale
        k = min(int(np.ceil(RIM/self.cell)), int(thing.n.max()))        # nothing of it reaches further than its grid
        x = np.hypot(*np.meshgrid(np.arange(-k, k+1), np.arange(-k, k+1)))*self.cell
        under = np.where(np.isfinite(thing.under), thing.under*scale, 9.)
        # Beside the thing the hair may lie higher the further off it is.
        limit = grey_erosion(under, structure=-(1.1*x+20*np.maximum(x-RIM, 0)), mode="constant", cval=9.)
        self.limit = np.minimum(limit, 9.).astype("f4")
        there = np.isfinite(thing.under)
        self.cover = gaussian_filter(there.astype("f4"), max(1, .1*thing.size*scale/self.cell), mode="constant")
        self.off = (distance_transform_edt(~there)*self.cell).astype("f4")
        self.high, self.size = thing.high*scale, thing.size*scale
        for a in (self.R, self.T, self.limit, self.cover, self.off): a.setflags(write=False)

    @property
    def name(self): return self.seed, self.reach, self.cell, self.high, self.size, *(a.tobytes() for a in (self.R, self.T, self.low, self.limit, self.cover, self.off))

    def within(self, k, shift):
        """The same in the measure of the hair itself."""
        out = copy(self)
        out.T, out.reach = np.round(self.T*k+shift, 6), self.reach/k
        out.T.setflags(write=False)
        return out

    def local(self, p): return ((p-self.T) @ self.R)*self.reach

    def look(self, q, grid, outside):
        """A grid at some places, in between its squares, too."""
        at = q[:, :2]/self.cell-self.low-.5
        n = np.array(grid.shape)
        ok = ((at >= 0) & (at < n-1)).all(1)
        out = np.full(len(q), outside, "f4")
        i = at[ok].astype(int)
        f = at[ok]-i
        out[ok] = sum(w*grid[i[:, 0]+a, i[:, 1]+b] for a, u in ((0, 1-f[:, 0]), (1, f[:, 0])) for b, v in ((0, 1-f[:, 1]), (1, f[:, 1])) for w in [u*v])
        return out


def rooted(mesh):
    """Which point of a mesh of single hairs is the first of one, at its root. A hair is a strip of pairs, each joined to the next."""
    t = mesh.corners.reshape(-1, 3)
    t = t[t[:, 1] == t[:, 0]+1]
    first, later = np.zeros((2, len(mesh.positions)), bool)
    first[t[:, 0]] = True
    later[t[:, 2]] = True
    return first & ~later


def give(p, corners, sets, some=None, strands=None):
    """How hair gives way to what is set into it: which points move, where to, and how much light is left there. A strand crosses a
    thing between two of its points, too, so both of them make room for all that lies between."""
    t = corners.reshape(-1, 3)
    at, light = p.copy(), np.ones(len(p), "f4")
    moved = np.zeros(len(p), bool)
    if strands is not None:                                            # which hair each point is of, from which are the first of one
        hair = np.cumsum(strands)
        root = p[strands]
    for one in sets:
        far = (np.linalg.norm(np.array(one.limit.shape)*one.cell)+.02+one.high)/one.reach
        near = np.zeros(len(p), bool)
        if some is None: near = ((p-np.float32(one.T))**2).sum(1) < far*far
        else: near[some] = ((p[some]-np.float32(one.T))**2).sum(1) < far*far
        if not near.any(): continue
        i = np.flatnonzero(near)
        index = np.full(len(p), -1)
        index[i] = np.arange(len(i))
        q = one.local(at[i]).astype("f4")
        free = np.zeros(len(i), bool)
        if strands is not None:                                        # a few hairs lie over the rim
            free = np.random.default_rng(one.seed+7).random(hair[-1]+1)[hair[i]] < OVER
        if strands is not None: edges = np.stack((index[i], index[np.minimum(i+2, len(p)-1)]), 1)[hair[np.minimum(i+2, len(p)-1)] == hair[i]]
        else:
            edges = index[t[near[t].all(1)]]
            edges = np.unique(np.sort(np.concatenate((edges[:, :2], edges[:, 1:], edges[:, ::2])), axis=1), axis=0)
        edges = edges[(edges >= 0).all(1)]
        deep = down(one, q, free)
        for u in (.25, .5, .75):
            a, b = edges.T
            d = down(one, q[a]*(1-u)+q[b]*u, free[a])
            np.maximum.at(deep, a, d)
            np.maximum.at(deep, b, d)
        if strands is not None and (deep > 0).any():                   # and never down into the scalp, so that no skin shows
            from scipy.spatial import cKDTree
            floor = one.local(root[((root-np.float32(one.T))**2).sum(1) < (1.2*far)**2])
            if len(floor):
                j = np.flatnonzero(deep > 0)
                gap, k = cKDTree(floor).query(q[j])
                skin = np.where(gap < .03, floor[k, 2]+.0008, -9)
                deep[j] = np.minimum(deep[j], np.maximum(q[j, 2]-skin, 0))
        q[:, 2] -= deep
        go = deep > 1e-5
        at[i[go]] = (q[go]/one.reach) @ one.R.T.astype("f4")+one.T.astype("f4")
        # Under it is less light, and the most right where it lies on.
        gap = np.maximum(one.look(q, one.limit, 9.)-q[:, 2], 0)
        dim = 1-SHADE*np.clip(1.6*one.look(q, one.cover, 0.), 0, 1)*np.exp(-gap/max(.12*one.size, .004))
        light[i] *= dim
        moved[i[go | (dim < .99)]] = True
    i = np.flatnonzero(moved)
    return i, at[i], light[i]


def down(one, q, free):
    """How far places in the frame of a thing have to go down so as to lie under it. What lay higher still does."""
    limit = one.look(q, one.limit, 9.)-.0006
    over = q[:, 2]-(limit-.003)
    out = np.where(over > 0, over-.0025*(1-np.exp(-np.maximum(over, 0)/.0025)), 0)
    out[q[:, 2] > one.high+max(.02, .5*one.size)] = 0                  # hair that passes well above it, as a bun over the nape
    off = one.look(q, one.off, 1.)
    return np.where(free & (limit > .0004) & (over < .006) & (off > -1), .3*out, out)


def seated(hair, R, T, z, thing, most):
    """How far along its own way out each one goes, so that it touches the hair and sits a little in it, at `most` this far."""
    out = []
    for r, t, s in zip(R, T, z):
        size = thing.size*s
        near = hair.p[((hair.p-np.float32(t))**2).sum(1) < (.75*size+.02)**2]
        top = highest((near-t) @ r, max(.0015, size/24))
        if len(top) < 6: out.append(0.); continue
        i = np.floor(top[:, :2]/(s*thing.cell)).astype(int)-thing.low
        ok = ((i >= 0) & (i < thing.n)).all(1)
        gap = thing.under[tuple(i[ok].T)]*s-top[ok, 2]
        off = np.hypot(*top[ok, :2].T)
        gap, off = gap[np.isfinite(gap)], off[np.isfinite(gap)]
        if len(gap) < 4: out.append(0.); continue
        touch = np.quantile(gap, .05)
        rim = np.median(gap[off >= np.quantile(off, .65)])-touch
        z = -touch-min(np.clip(rim, DEEP[0]*size, DEEP[1]*size), most, .6*thing.high*s+.001)
        q = (hair.roots[((hair.roots-np.float32(t))**2).sum(1) < (.75*size+.02)**2]-t) @ r
        i = np.floor(q[:, :2]/(s*thing.cell)).astype(int)-thing.low
        ok = ((i >= 0) & (i < thing.n)).all(1)
        skin = q[ok, 2]-thing.under[tuple(i[ok].T)]*s                  # and there has to be room for the hair between it and the skin
        out.append(max(z, min(skin.max(initial=-1)+.0025*hair.k, -touch)))
    return np.array(out)


def fitted(was, now, F, T):
    """The turn and the place that hair takes something with, from where a few places round it were and are."""
    a, b = was.mean(0), now.mean(0)
    U, S, V = np.linalg.svd((was-a).T @ (now-b))
    flip = np.diag([1, 1, np.sign(np.linalg.det(U @ V)) or 1])
    Q = V.T @ flip @ U.T
    return Q @ F, b+Q @ (T-a)


def riding(host, R, T, size):
    """Frames on the hair at rest, where it is now: each goes with the hair as wide round it as it is itself."""
    out = []
    for r, t in zip(R, T):
        a = np.linspace(0, 2*np.pi, 9)[:-1]
        ring = np.stack((np.cos(a), np.sin(a), 0*a), 1)*max(.4*size, .006)
        was = np.concatenate((ring, .5*ring, [[0, 0, 0]], [[0, 0, -.006]])) @ r.T+t
        out.append(fitted(was, host.now(was), r, t))
    return (np.array(q) for q in zip(*out))


def head(objects, eye=None):
    """Whose hair it is, from the drawings of somebody: a built person, a sculpture in its parts or a figure from pictures."""
    first = objects[0].mesh
    if getattr(first, "strands", None) is not None: return Combed(first)
    parts = [o.mesh for o in objects if getattr(o.mesh, "headed", None)]
    if parts: return Bound(parts, parts[0].headed, eye)
    joints, frames = getattr(first, "joints", None) or {}, getattr(first, "frames", None) or {}
    if "eyes" in joints and "head" in frames:
        return Bare(first.positions, np.asarray(frames["head"], float), joints["eyes"], getattr(first, "head_scale", 1.))
    raise ValueError("There is no head here that hair could grow on. Put things on a person, a sculpture with a bone called head or a figure from pictures")


def place(host, words, thing=None, seed=0):
    """Frames of the spots that the words mean on this head now, in its mesh, and what they do to the hair. Without a `thing` only
    where they are. One who has no hair there gets it on the skin."""
    hair, known = host.hair, getattr(host.hair, "whole", host.hair).made
    key = plain(words), round(hair.k, 6), seed, thing and thing.name
    if key not in known:
        found = spots(hair, words, thing and thing.size, seed)
        sets = []
        if found and thing:
            R, T, z = found
            T = T+R[:, :, 2]*seated(hair, R, T, z, thing, MOST if host.pressed else .0005)[:, None]
            found = R, T, z
            sets = [Set(r, t, s, thing, seed+i) for i, (r, t, s) in enumerate(zip(R, T, z))]
        if len(known) > 4000: known.clear()
        known[key] = found, sets
    found, sets = known[key]
    if found is None: return None, sets
    R, T, z = found
    R, T = riding(host, R, T, thing.size if thing else .04)
    return (R*z[:, None, None], T), sets


# ---------------------------------------------------------------- how to say it

MEANT = {**{w:"clip" for w in ("hairclip","barrette","slide","hairslide","claw","grip","hairgrip")}, **{w:"pin" for w in ("hairpin","pearl","bead","jewel","gem","stick")},
         **{w:"bow" for w in ("ribbon","hairbow","scrunchie")}, **{w:"sprig" for w in ("leaf","twig","ivy","laurel")}, **{w:"feather" for w in ("quill","plume")},
         **{w:"wreath" for w in ("wreath","garland","crown","circlet","tiara","diadem","halo")}, **{w:"" for w in ("ornament","accessory","decoration","jewelry","jewellery","thing","anything","something","object","hat","cap","hairband","headband","lamp")}}
ALONE = "hairclip barrette hairslide hairgrip hairpin hairbow garland wreath tiara diadem circlet hat hairband headband".split()


def asked(question):
    """Which small thing a question wants in somebody's hair, "" where any will do, or None where it asks for something else."""
    from .ornament import KINDS
    names = {**MEANT, **{k:form for form, kinds in KINDS.items() for k in (form, *kinds)}}
    said = re.findall(r"[a-z]+", question.lower())
    said += [w[:-3]+"y" if w.endswith("ies") else w[:-1] for w in said if w.endswith("s")]
    found = [w for w in said if w in names]
    if not found or not ({"hair", "head"} & set(said) or set(ALONE) & set(said) or "crown" in said and names[found[0]] == "flower"): return None
    if "wreath" in [names[w] for w in found]: return "wreath"
    return next((w if names[w] not in KINDS or w in KINDS[names[w]] else names[w] for w in found if names[w]), "")


def guide(what=""):
    """How to put things into hair, with a shot in each language for the one that was asked for."""
    from .ornament import KINDS, example
    form = next((f for f, kinds in KINDS.items() if what in kinds or what == f), "flower")
    kind = what if what in KINDS[form] else next(iter(KINDS[form]))
    if what == "wreath": kind = "daisy"
    on = "amy.hair"+(".all round" if what == "wreath" else ".back" if form in ("bow", "comb") else "")
    line = f's.{form}("{kind}", on="{on}")'
    back = on.endswith(".back")
    eye = (.5, 1.4, 1.8) if back else (.7, -1.2, 1.75)
    more = "" if what == "wreath" else f'\n    s.pin(on="amy.hair.5 from left over top to right")'
    return dict(about="Anything goes into anybody's hair with on=\"NAME.hair\": a flower, a box, s.sculpt, s.model, s.lamp, text or a group. It sinks in a little, the hair makes room and shades under it, and it goes along "
                      "with the head. NAME is a person, a sculpture or a figure from pictures. Without hair it sits on the skin.",
        example=line,
        where={"usual":"on=\"amy.hair\" is above the left ear", "words":[*WORDS, *STANDS], "degrees":"on=\"amy.hair.75,20\" is 75 round from the back to the left and 20 up from the eyes",
               "several":["amy.hair.12 all round", "amy.hair.5 from left temple over top to right temple", "amy.hair.8 round the bun", "amy.hair.wreath all round sets as many as fit"]},
        axes="z points out of the hair and y up along the head. pos moves it from the spot, rot turns it, scale sizes it. What stands on a floor stands on the hair. Text lies flat with rot=(-90,0,0), a model or a sculpture inside with s.group(on=\"amy.hair\", rot=(-90,0,0)).",
        shapes={form: list(kinds) for form, kinds in KINDS.items()},
        own=f's.{form}({example(form, kind)}, on="{on}"). Describe s.{form} for its fields',
        hat='A hat with a brim is worn: s.person(wear="hat"). A small one of your own goes on="amy.hair.high"',
        python=f'DURATION = 2\ndef build(s, t):\n    s.camera({eye}, (0, 0, 1.6), 24)\n    s.light(time=15)\n    s.person(name="amy", who="a woman", hair={{"length":35}})\n    {line}{more}',
        json=dict(version="1", duration=2, light=dict(time=15), camera=dict(eye=eye, target=(0, 0, 1.6), fov=24), materials=dict(plain=dict(color="#ffffff")),
                  objects=dict(amy=dict(shape="person", person=dict(who="a woman", hair=dict(length=35))), one=dict(shape=form, kind=kind, on=on))))
