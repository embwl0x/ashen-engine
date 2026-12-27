"""Shapes a sculpture can take, such as a smile: where its points go and how their colour changes. Several add up, each by
its amount, before the bones bend what comes of them.

A shape has the words a sculpture has, `shift` and `push`, measured from the finished sculpture. `tint` colours an egg like
that of a push. `moves` brings many places at once, from a file or as lists: `at` and `move` in centimetres, and if wanted a
`colour` that multiplies, the `side` of the lips a place counts for and the `reach` it has."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .clay import Clay, Skin
from .crew import hands
from .faces import ease
from .schema import Problem

SHAPE = 'A shape looks like {"smile": {"shift": {"left mouth corner": [0.3, 0, 0.4]}, "push": {"cheek": {"at": [4, -8, 152], "size": 2, "move": [0, -0.2, 0.3], "mirror": true}}, "tint": {"cheek": {"at": [4, -8, 152], "size": 2, "color": "#c0584a", "strength": 0.3, "mirror": true}}}}, or {"smile": {"moves": "/path/smile.npz"}} with at and move'
NEAR = 8                                                                 # places that share a point


class Moves:
    """A field that many places span. A point goes with the places nearest to it, and past their reach it stays."""

    def __init__(self, said):
        try:
            if isinstance(said, str):
                with np.load(Path(said).expanduser(), allow_pickle=False) as file: said = {k: file[k] for k in file.files}
            odd = set(said)-{"at", "move", "colour", "side", "reach"}; self.at = np.asarray(said["at"], float); n = len(self.at)
            self.move = np.asarray(said.get("move", np.zeros((n, 3))), float); self.colour = np.asarray(said["colour"], float) if "colour" in said else None
            self.side = np.asarray(said.get("side", np.zeros(n)), int); self.reach = np.broadcast_to(np.asarray(said.get("reach", 1.), float), n)
            if odd or not n or not self.at.shape == self.move.shape == (n, 3) or self.side.shape != (n,) or not np.isin(self.side, (0, 1, 2)).all(): raise ValueError
            if self.colour is not None and (self.colour.shape != (n, 3) or not np.isfinite(self.colour).all() or self.colour.min() < 0): raise ValueError
            if not all(np.isfinite(a).all() for a in (self.at, self.move, self.reach)) or self.reach.min() <= 0: raise ValueError
        except (OSError, KeyError, TypeError, ValueError, AttributeError): raise Problem("set.shapes", "moves needs `at` and `move`, a row [x, y, z] in centimetres for each place. `colour` has a row of three factors, `side` 0, 1 for the upper lip or 2 for the lower one, and `reach` centimetres above 0. A file is an .npz with these names") from None
        self.both = not self.side.any()

    def near(self, p):
        """Which of many points are within reach."""
        far = self.reach.max(); return ((p > self.at.min(0)-far) & (p < self.at.max(0)+far)).all(1)

    def one(self, p, side):
        """The step and the factor less one at points on one side of the lips."""
        mine = np.flatnonzero((self.side == 0) | (self.side == side)); k = min(NEAR, len(mine)); step, tone = np.zeros((len(p), 3)), np.zeros((len(p), 3))
        if not k or not len(p): return step, tone
        d, i = cKDTree(self.at[mine]).query(p, k, workers=hands()); d, i = d.reshape(len(p), k), mine[i.reshape(len(p), k)]
        w = np.maximum(1-d/(d[:, -1:]+1e-6), 1e-9)**2; w /= w.sum(1, keepdims=True); hold = ease(1, .4, d[:, 0]/(w*self.reach[i]).sum(1))[:, None]
        step = hold*np.einsum("nk,nkj->nj", w, self.move[i])
        return step, tone if self.colour is None else hold*(np.einsum("nk,nkj->nj", w, self.colour[i])-1)

    def __call__(self, p, upper):
        """`upper` is how much each point belongs to the upper lip."""
        if self.both: return self.one(p, 0)
        a, b = self.one(p, 1), self.one(p, 2); return tuple(u*upper[:, None]+v*(1-upper[:, None]) for u, v in zip(a, b))


def upper(mouth, p):
    """How much points belong above a mouth. Its lips part sharply, and past the corners one side runs into the other."""
    u, _, z = ((np.asarray(p, float)-mouth.at) @ mouth.turn/mouth.size).T; wide = .015+.6*ease(1., 1.8, np.abs(u)); return ease(-wide, wide, z-mouth.middle(np.clip(u, -1, 1)))


def facing(p, corners):
    """The way each point of a solid faces, from its triangles."""
    f = corners.reshape(-1, 3); a, b, c = (p[f[:, k]] for k in range(3)); n = np.cross(b-a, c-a)
    out = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(p)) for k in range(3)], 1); return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def change(p, normals, look, corners, move, moves, above, hair=False, tints=(), coloured=False):
    """What one shape does to one part: which points it changes, their steps in centimetres, and what is added to their normals and colours."""
    p = np.asarray(p, float); on = np.arange(len(p))
    def go(q, up):
        step = move(q)-q if move else np.zeros_like(q); tone = np.zeros_like(q)
        if moves: near = np.flatnonzero(moves.near(q)); s, t = moves(q[near], up[near]); step[near] += s; tone[near] = t
        return step, tone
    step, tone = go(p, above); colour = look[:, :3]*tone if coloured else np.zeros_like(p)
    for hold, ink, much in tints if coloured else (): w = np.clip(hold(p), 0, 1)[:, None]*much; colour += w*(ink-look[:, :3])
    moved = np.abs(step).max(1) > 1e-3; step[~moved] = 0; turned = np.zeros_like(p)
    if moved.any():
        if hair:                                                         # its normal is the way it runs
            k = np.flatnonzero(moved); e = .02; v = normals[k]+(go(p[k]+normals[k]*e, above[k])[0]-step[k])/e; turned[k] = v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)-normals[k]
        else:
            f = corners.reshape(-1, 3); f = f[moved[f].any(1)]; use, f = np.unique(f, return_inverse=True); f = f.reshape(-1, 3); was, now = facing(p[use], f), facing(p[use]+step[use], f)
            whole = np.zeros(len(p), bool); whole[use] = True; whole &= moved; k = whole[use]; turned[use[k]] = (now-was)[k]
    at = np.flatnonzero(moved | (np.abs(colour).max(1) > 1e-4)); return at, step[at].astype("f4"), turned[at].astype("f4"), colour[at].astype("f4")


class Formed(Skin):
    """A part while shapes change it. `base` is the part as it was made, which its pores and its openness go by."""

    def __init__(self, base, changes):
        """`changes` are (points, steps in metres, normals, colours), already times their amounts."""
        self.__dict__.update({k: v for k, v in base.__dict__.items() if k not in ("made", "open")}); self.base, self.changes = base, changes; p, n, s = base.positions.copy(), base.normals.copy(), base.surface
        if any(c.any() for *_, c in changes): s = s.copy()
        for at, step, turn, colour in changes:
            p[at] += step; n[at] += turn
            if s is not base.surface: s[at, :3] += colour
        some = np.unique(np.concatenate([q[0] for q in changes])) if changes else np.zeros(0, int); n[some] /= np.maximum(np.linalg.norm(n[some], axis=1, keepdims=True), 1e-9)
        if s is not base.surface: s[some, :3] = np.clip(s[some, :3], 0, 1)
        for a in (p, n, s): a.setflags(write=False)
        self.positions, self.normals, self.surface, self.still = p, n, s, getattr(base, "still", base.positions); self.ends = p.min(0), p.max(0)

    def seen(self, dot):
        b = self.base.seen(dot) if isinstance(self.base, Skin) else self.base
        if b is self.base: return self
        if not hasattr(b, "bind") and "tie" in self.__dict__: b.bind = self.tie(b.own)
        kept = self.base.__dict__.setdefault("fits", {}); picked = []
        for q in self.changes:
            key = id(b), q[0].ctypes.data                                # the places of a shape stay the same arrays from pose to pose
            if key not in kept: i = np.minimum(np.searchsorted(q[0], b.own), len(q[0])-1); k = np.flatnonzero(q[0][i] == b.own); kept[key] = q[0], k, i[k]
            _, k, i = kept[key]; picked.append((k, *(a[i] for a in q[1:])))
        return Formed(b, picked)


class Shapes:
    """The shapes of one sculpture. Each is worked out when it is first asked for."""

    def __init__(self, sculpture): self.of, self.known = sculpture, {}

    def named(self, name):
        own = self.of.doc.get("shapes") or {}
        if name not in own: raise ValueError(f"No shape called {name}. "+("Here: "+", ".join(own) if own else 'This sculpture has none. Give it some with set: {"shapes": {"smile": {"shift": {"left mouth corner": [0.3, 0, 0.4]}}}}'))
        if name not in self.known: self.known[name] = self.worked(own[name])
        return self.known[name]

    def worked(self, q):
        from . import human, match as match_, sculpture as S
        made = self.of; doc = made.doc; parts = doc["parts"]; m = human.settled({**human.MEASURES, **doc.get("measures", {})}); lead = S.main(doc, made.made); shift = None; out = {}
        if q.get("shift"):
            home = S.places(doc, made.made, m); check(q, home); home = {k: made.push(v)[0] if made.push else v for k, v in home.items()}; shift = match_.shifted(made.meshes[lead].raw[::3].astype(float), home, q["shift"])
        move = match_.Mover(shift, S.pushes(q)); moves = Moves(q["moves"]) if q.get("moves") else None; tints = []
        for n, t in (q.get("tint") or {}).items():                       # how much a push that lifts by next to nothing lifts is how much it holds
            egg = S.pushes({"push": {n: {**{k: v for k, v in t.items() if k in ("at", "size", "soft", "mirror")}, "move": [0, 0, 1e-3]}}}); tints.append((lambda p, egg=egg: (egg(p)-p)[:, 2]*1e3, np.asarray(Clay.tint(t["color"]), float), float(t.get("strength", 1.))))
        mouths = [S.mouth(S.expand(doc)[0], n, m) for n, p in parts.items() if S.has(p, "mouth")] if moves and not moves.both else []
        for n, f in made.meshes.items():
            p = parts.get(n, {})
            if S.has(p, "eye") or S.has(p, "mouth") or p.get("from") == "teeth" or p.get("grow") == "hair": continue      # eyes, teeth and the hair of the head stay
            raw = f.raw.astype(float); hair = f.alive == 11 if hasattr(f, "alive") else False; above = upper(mouths[0], made.made[n][0]) if mouths else np.full(len(raw), .5)
            at, *rest = change(raw, f.normals, f.surface, f.corners, move if move else None, moves, above, hair, tints, not p.get("grow"))
            if p.get("whole") and len(at): a = raw.mean(0); step = rest[0].sum(0)/len(raw); at, rest = np.arange(len(raw)), [np.tile(step, (len(raw), 1)).astype("f4"), np.zeros((len(raw), 3), "f4"), np.zeros((len(raw), 3), "f4")]      # a hard thing goes along in one piece
            if len(at): out[n] = at, rest[0]*np.float32(.01), *rest[1:]
        return out

    def formed(self, amounts):
        """The parts that change, for amounts by name."""
        todo = {}
        for name, much in amounts.items():
            for n, (at, *rest) in self.named(name).items():
                if much: todo.setdefault(n, []).append((at, *(a*np.float32(much) for a in rest)))
        return {n: Formed(self.of.meshes[n], q) for n, q in todo.items()}


def check(q, home=None):
    """Whether a shape can be read."""
    from . import sculpture as S
    if not isinstance(q, dict) or not q or set(q)-{"shift", "push", "tint", "moves"}: raise Problem("set.shapes", SHAPE)
    try:
        for k, v in (q.get("shift") or {}).items():
            if np.shape(v) != (3,) or not np.isfinite(np.asarray(v, float)).all(): raise ValueError
            if home is not None and k not in home: raise Problem("set.shapes", f"No place called {k}. There are: {', '.join(home) or 'none, name some with spots'}")
        for v in (q.get("tint") or {}).values(): Clay.tint(v["color"]); S.pushes({"push": {"tint": {k: a for k, a in v.items() if k in ("at", "size", "soft")}}}); float(v.get("strength", 1.))
        S.pushes(q)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        if isinstance(e, Problem): raise
        raise Problem("set.shapes", SHAPE) from None
    if q.get("moves"): Moves(q["moves"])
