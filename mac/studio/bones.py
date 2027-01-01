"""Bones: what makes a figure move, whether it was sculpted or came from a picture.

A skeleton is a set of named limbs. A limb is a line of joints that grows on another limb, and the
one that grows on nothing is the trunk. Every point of a body follows the bones it lies along, so
skin, clothes, hair, horns and eyes all move by the same rule."""
from copy import copy
import ctypes as ct
from functools import partial
from hashlib import sha256
import json
from threading import Lock

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from ashen_core import Mesh
from . import bounds
from .capture import revised
from .clay import _at, _native
from .curtain import ending, moved, strayed
from .moves import Mover, across, steered
from .steps import Leg
from .sculpt import rotate
from .threads import batches, together

FACE = ("eye", "lid", "face", "brow")              # bones a face has, that no body shares
SPAN = 6                                         # samples between two joints
BIND = np.dtype([("weight", "u2", 4), ("bone", "u2", 4), ("middle", "f4", 3), ("loose", "f4"), ("fall", "f2"), ("own", "u2")])      # CoreBind in Core.metal
MARK = 7777.                                     # what tells the GPU that the last of the bones is no bone, coreLean in Core.metal
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


class Joints(dict):
    """Each named end travels with the axes of its stretch of bone."""


class Limb:
    """One line of circles in the world: x to the right, -y towards the viewer, z up."""

    def __init__(self, name, part, points, radii):
        self.name, self.on, self.flat, self.kind = name, part.get("on"), float(part.get("flat", 1)), part.get("as"); self.of = part.get("of"); self.goes = float(part.get("goes", part.get("shut", 46) if self.kind == "lid" else 1))      # degrees a lid turns to close, and how much of a glance an eye takes
        self.joints, self.radii = points, radii
        s = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(points, axis=0), axis=1), 1e-6))] if len(points) > 1 else np.zeros(1)
        if len(points) > 1:
            u = np.concatenate([np.linspace(a, b, SPAN, endpoint=False) for a, b in zip(s[:-1], s[1:])]+[s[-1:]])
            from scipy.interpolate import PchipInterpolator
            self.line, self.wide = PchipInterpolator(s, points)(u), PchipInterpolator(s, radii)(u)
        else:
            self.line, self.wide = np.repeat(points, 2, 0)+[[0, 0, 0], [0, 0, 1e-5]], np.repeat(radii, 2)
        self.stretch = np.array([1, 1/self.flat, 1]); self.reach = max(radii[0], .75*max(radii[:2]))   # how far around its first joint it runs into its parent

    def near(self, p):
        """Distance to the surface and how far along the line, in joints, each point is."""
        p, a, r = np.ascontiguousarray(p, "f4"), (self.line*self.stretch).astype("f4"), self.wide.astype("f4"); v = np.diff(a, axis=0); d, along = np.empty(len(p), "f4"), np.empty(len(p), "f4")
        line = np.column_stack((a[:-1], v, r[:-1], np.diff(r), np.float32([1/max(float(q @ q), 1e-12) for q in v]))); stretch = self.stretch.astype("f4")
        _native().ashen_limb_near(_at(line), len(line), ct.c_float(SPAN), _at(p), ct.c_int64(len(p)), _at(stretch), _at(d), _at(along))
        return d*np.float32(min(1, self.flat*1.2)), along


# The share of a turn that each of n stretches takes. A body breathes and sways by the same turns in every pose that looks
# back over the same moments, so each is worked out once. The key is the whole of what goes in, so no other turn can get it.
_shares = {}


def shared_out(turn, n):
    turn = np.asarray(turn, float)
    key = n, turn.shape, turn.tobytes()
    if (got := _shares.get(key)) is None:
        if len(_shares) >= 40_000: _shares.clear()        # about 65 MB
        got = _shares[key] = Rotation.from_rotvec(Rotation.from_matrix(turn).as_rotvec()/n).as_matrix()
        got.flags.writeable = False
    return got


class Samples(dict):
    """Motions used in the last two frames stay, however many there are."""

    def __init__(self): self.lock, self.times = Lock(), ()

    def read(self, key, t, ticks, span, make):
        with self.lock:
            if not self.times or self.times[-1] != t: self.times = (*self.times[-1:], t)
            _, known = self.pop(key, (None, {})); self[key] = t, known
            while len(self) > 64 and (self[old := next(iter(self))][0] not in self.times or len(self) > 2048): del self[old]
            got = [known.get(k) for k in ticks]      # another pose may drop these while we work
        if all(v is not None for v in got): return got
        for i, k in enumerate(ticks):
            if got[i] is None: got[i] = make(k)
        with self.lock:
            known.update(zip(ticks, got))
            for k in list(known):
                if abs(k-ticks[0]) > span: del known[k]
        return got


class Skeleton:
    """Limbs and how they hang together. `height` is in the units of the limbs."""
    risen = ()
    whole_arms = False      # whether its sleeves are whole on the side to the body too, so that a raised arm may turn it to the light

    def string(self, limbs, height):
        """Tie the limbs into one skeleton."""
        self.limbs, self.height = limbs, height; self.named = {l.name: i for i, l in enumerate(limbs)}
        self.up = [self.named[l.on] if l.on else -1 for l in limbs]
        self.order = sorted(range(len(limbs)), key=self.depth); self.start = np.cumsum([0]+[max(1, len(l.joints)-1) for l in limbs]); return self

    @property
    def headed(self):
        """The bones of the head, first and last, where it begins and where its eyes are, at rest. None without a head."""
        if (i := self.named.get("head")) is None: return None
        eyes = [l.joints[0] for l in self.limbs if "eye" in l.name and l.kind != "lid"]
        return (int(self.start[i]), int(self.start[i+1])), self.limbs[i].joints[0], np.mean(eyes, 0) if eyes else None

    def bare(self, skin=True):
        """The bones without the body on them, which is all a move needs and little to hand to another process."""
        if "soled" in self.__dict__: self.mover                             # the soles are read off the body here
        s = Skeleton(); s._solid = self.solid if skin else None; s.__dict__.update({k: v for k, v in self.__dict__.items() if k in ("limbs", "height", "named", "up", "order", "start", "stance", "palms", "hand_triangles", "risen", "ulnas", "whole_arms", "_soles")})
        if getattr(self, "drape", None): s.drape = copy(self.drape); s.drape.s, s.drape.runs = s, {}      # what hangs of it moves with it
        return s

    def __getstate__(self):
        """What it finds out as it moves stays here: it is soon made again, and it may grow while it is being packed."""
        if "skinned" in self.__dict__ or "_making" in self.__dict__: self.solid                      # the skin stays here, and what came of it goes along
        if "soled" in self.__dict__: self.mover                             # and so do the soles
        return {k: v for k, v in self.__dict__.copy().items() if k not in ("_mover", "_grown", "_sockets", "_ways", "_seen", "_making", "skinned", "soled", "long")}

    def depth(self, i):
        d = 0
        while self.up[i] >= 0:
            i, d = self.up[i], d+1
            if d > len(self.up): raise ValueError("The parts go round in a circle. Check 'on'")
        return d

    def held(self, i):
        """The stretch of the parent that part i grows from."""
        l, q = self.limbs[i], self.limbs[self.up[i]]
        if l.kind == "finger": return max(0, len(q.joints)-2)
        return int(np.clip(np.floor(q.near(l.joints[:1])[1][0]), 0, max(0, len(q.joints)-2)))

    def turns(self, pose):
        """Every stretch of every line, as a rotation and a shift of the resting body. A pose turns joints by degrees or matrices."""
        R, T = np.zeros((self.start[-1], 3, 3)), np.zeros((self.start[-1], 3)); left = {k: v if np.ndim(v) == 2 else rotate(*v).astype(float) for k, v in (pose or {}).items()}
        for i in self.order:
            l = self.limbs[i]; n = max(1, len(l.joints)-1); spread = left.pop(l.name+".*", None)
            if spread is not None: spread = shared_out(spread, n)
            r, t = (R[b], T[b]) if self.up[i] >= 0 and (b := self.start[self.up[i]]+self.grown[i]) >= 0 else (np.eye(3), np.zeros(3))
            for k in range(n):
                q = left.pop(l.name+(f".{k}" if k else ""), None); q = spread if q is None else q if spread is None else spread @ q
                if q is not None: j = l.joints[k]; r, t = r @ q, t+r @ (j-q @ j)
                R[self.start[i]+k], T[self.start[i]+k] = r, t
        if left:
            raise ValueError(f"No joint called {', '.join(map(repr, left))}. Joints: "+", ".join(f"{l.name}"+(f", {l.name}.1 to .{len(l.joints)-2}" if len(l.joints) > 2 else "") for l in self.limbs))
        return R, T

    def faced(self, R, T, turns):
        """The same bones with those of the face turned and shifted anew, on whatever the head does."""
        R, T = R.copy(), T.copy()
        for i in self.order:
            l = self.limbs[i]
            if l.kind not in FACE: continue
            b, k = self.start[self.up[i]]+self.grown[i], self.start[i]
            if l.name in turns: q, j = turns[l.name], l.joints[0]; R[k], T[k] = R[b] @ q[:, :3], T[b]+R[b] @ (j-q[:, :3] @ j+(q[:, 3] if q.shape[1] > 3 else 0))
            elif self.limbs[self.up[i]].kind in FACE: R[k], T[k] = R[b], T[b]
        return R, T

    @property
    def grown(self):
        if not hasattr(self, "_grown"): self._grown = [self.held(i) if self.up[i] >= 0 else 0 for i in range(len(self.limbs))]
        return self._grown

    @property
    def sockets(self):
        """For every bone that turns in a socket, as an eye and its lids do, the bone that holds it and one, for others nothing."""
        if not hasattr(self, "_sockets"):
            self._sockets = np.zeros(self.start[-1], "f4")
            for i, l in enumerate(self.limbs):
                if l.kind in ("eye", "lid") and self.up[i] >= 0: self._sockets[self.start[i]:self.start[i+1]] = self.start[self.up[i]]+self.grown[i]+1
        return self._sockets

    @property
    def hips(self):
        """Where each leg begins: its first bone, the bone that holds it, the joint, and the way down to the knee."""
        return [(self.start[i], self.start[self.up[i]]+self.grown[i], l.joints[0], l.joints[1]-l.joints[0]) for i, l in enumerate(self.limbs) if "leg" in l.name and len(l.joints) > 1 and self.up[i] >= 0]

    def loosened(self, R, T):
        """The bones, and for each leg one more that swings with the thigh and does not twist with it. The flesh at the hip goes with that one, and the twist comes in further down."""
        new = []
        for b, up, a, v in self.hips:
            v = v/max(np.linalg.norm(v), 1e-9); q = Rotation.from_matrix(R[up].T @ R[b]).as_quat(); twist = 2*np.arctan2(q[:3] @ v, q[3]); r = R[b] @ Rotation.from_rotvec(-twist*v).as_matrix(); new.append((r, R[b] @ a+T[b]-r @ a))
        return (np.concatenate((R, [r for r, _ in new])), np.concatenate((T, [t for _, t in new]))) if new else (R, T)

    def untwisted(self, p):
        """How much of each thigh's hold on a point goes to the bone that does not twist."""
        u = np.clip(np.stack([(p-a) @ v/(v @ v)/.8 for _, _, a, v in self.hips], 1), 0, 1) if self.hips else np.zeros((len(p), 0)); return 1-u*u*(3-2*u)

    def alive(self, t, much=1.):
        """Breath and the small drift of a body that is awake. Limbs that carry it stay put."""
        out = {}
        for i, l in enumerate(self.limbs):
            if l.on and l.joints[-1][2] < .12*self.height or l.kind in ("finger", *FACE): continue
            rng = np.random.default_rng(int(sha256(l.name.encode()).hexdigest()[:8], 16)); a, b = rng.uniform(0, 6.28, 2); size = (.5 if not l.on else 1.6)*much
            out[l.name+".*"] = rotate(*size*np.array([np.sin(1.9*t+a), .5*np.sin(1.1*t+b), .8*np.sin(.8*t+a+b)])).astype(float)
        return out

    def soles(self, legs):
        """The points of the shoes that `legs` stand on, by the name of the leg, when the sculpture asked for rigid soles. Found once and kept."""
        if "_soles" not in self.__dict__:
            if getattr(self, "soled", None) is None: return {}
            self._soles = self.soled(legs)
        return self._soles

    @property
    def mover(self):
        if not hasattr(self, "_mover"): self._mover = Mover(self)
        return self._mover

    @property
    def solid(self):
        """Its own body, as its arms have to go round it. Nothing until it has a skin."""
        if "_solid" not in self.__dict__:
            if getattr(self, "skinned", None) is None: return None
            with self.__dict__.setdefault("_making", Lock()):
                if "_solid" not in self.__dict__:
                    q = bounds.solid(self, *self.skinned())
                    if q and (stance := getattr(self, "stance", None)) and "turns" in stance: stance["turns"] = bounds.hung(self, q, stance["turns"])
                    self._solid = q
        return self._solid

    def standing(self, t, do=(), pose=None, life=0., heading=None, went=None, frame=None, again=False):
        """Where every bone is at time t: turns and shifts in its own frame, and where the whole of it has gone. Its arms go round its body.
        `again` says that the same moment will be asked for with another pose, as `trailing` does."""
        do = revised(do)      # all that is remembered of poses is told which file it was
        solid = self.solid; R, T = self.placed(t, do, pose, life, heading, went, again)      # what it wears says how its arms hang, so that comes first
        if not solid: return R, T
        if not (do or life or isinstance(pose, (list, tuple))): return bounds.kept(self, solid, R, T)
        ticks, share = bounds.evened(t); key = json.dumps([do, pose, life], default=lambda v: np.asarray(v).tolist()), heading

        def way(k):
            at = k/bounds.TICK
            return bounds.ways(self, solid, *((R, T) if at == t else self.placed(at, do, pose, life, heading, None, again)))
        got = self.__dict__.setdefault("_ways", Samples()).read(key, t if frame is None else frame, ticks, 100, way)
        return bounds.kept(self, solid, R, T, (got, share))

    def placed(self, t, do, pose, life, heading, went=None, again=False):
        """Where its moves and poses alone would have every bone."""
        if isinstance(pose, (list, tuple)):
            a, b, u = between_poses(pose, t); do, way = steered(do, pose)
            def stands(k): q, g, f = self.turned(t, do, k.get("pose"), life, heading, went); return q, g, f+(k.get("heading", 0) if way is None else way)
            made = self.mover.blend(stands(a), stands(b), u, *(k and (stands(k), long) for k, long in past_poses(pose, a, b)), gap=b["at"]-a["at"]-a.get("hold", 0)) if b else stands(a)
        else: made = self.turned(t, do, pose, life, heading, went, again)
        total, go, face = made; R, T = self.turns(total); F = rotate(0, 0, face).astype(float); return F @ R, (T+go) @ F.T

    def turned(self, t, do, pose, life, heading, went=None, again=False):
        """Every joint's turn in one pose, how far the body has gone and which way it faces."""
        put = {k: v for k, v in (pose or {}).items() if isinstance(v, dict)}; total, go, face, travel, led = self.mover.again(do, t, heading, life) if again and not put else self.mover.moved(do, t, heading, life, put)
        total = dict(total)
        if went is not None: went[:] = travel
        for k, v in (pose or {}).items():
            if k in put: continue
            v = v if np.ndim(v) == 2 else rotate(*v).astype(float); total[k] = total[k] @ v if k in total else v
        return self.aimed(total, go, put, travel, led), go, face

    def aimed(self, total, go, put, travel, led):
        """The joints with every hand where it was put. An arm that goes up takes its shoulder along, so each hand aims as much short of its point as its own shoulder will carry it."""
        out = self.mover.hands(dict(total), go, put, travel, led) if put else total; reach = [k for k, q in put.items() if "at" in q and k in self.risen]; was = 0.
        for _ in range(4 if reach else 0):
            R, T = self.turns(out); up = (self.shoulders(R, T)[0]-T)[[self.start[self.named[k]] for k in reach]]
            if np.abs(up-was).max() < 5e-4: break
            was = up; out = self.mover.hands(dict(total), go, {**put, **{k: {**put[k], "at": np.asarray(put[k]["at"], float)-100*v} for k, v in zip(reach, up)}}, travel, led)
        return out

    def breath(self, t, life=1.):
        """How much every bone's surroundings swell with a breath, as a share of their thickness."""
        out = np.zeros(self.start[-1]); i = self.order[0]; a, b = self.start[i], self.start[i+1]; out[a+(b-a > 1):b] = .011*life*(.5+.5*np.sin(1.9*t)); return out

    def trailing(self, t, do=(), pose=None, life=0., heading=None, wind=None, carry=None, went=None):
        """How far whatever hangs loose lags behind each bone, for short, middling and long things, and the air each bone feels.
        A thing swings on its bone like a weight on a spring, and only a change of pace shows. `wind` blows in the figure's own
        frame, in metres a second. `carry` tells where a scene that moves the figure has it at any time, as a turn and a place."""
        do = revised(do); carry = getattr(carry, "scene", carry); carry = carry if carry and carry.moves else None; key = json.dumps([do, pose, life]), heading, carry
        n = int(np.floor(t*60)); f = t*60-n
        w = np.c_[SWINGS*f, np.zeros(3)]+np.c_[np.zeros(3), SWINGS*(1-f)]; v = np.r_[DRAG*f, 0]+np.r_[0, DRAG*(1-f)]      # the newest sample comes first, and gains as t nears it

        def placed(k):
            if k >= 0: return carry(k/60)
            (R, a), (_, b) = carry(0.), carry(-k/60); return R, 2*np.asarray(a)-b      # it was already on its way when the scene began

        def matrix(k):
            R, T = self.standing(k/60, do, pose, life, heading, frame=t, again=True)
            if carry: C, c = placed(k); R, T = C @ R, T @ C.T+c
            return np.concatenate((R, T[:, :, None]), 2)
        past = np.stack(self.__dict__.setdefault("_seen", Samples()).read(key, t, range(n+1, n+1-w.shape[1], -1), 240, matrix))
        R, T = self.standing(t, do, pose, life, heading, went); now = np.concatenate((R, T[:, :, None]), 2); mid = np.c_[self.round[:, :, :3].mean(1), np.ones(len(R))]
        if carry: C, c = carry(t); C = np.linalg.inv(C); past = np.einsum("ij,kbjl->kbil", C, past); past[..., 3] -= C @ c
        speed = np.einsum("k,kbij,bj->bi", v, past, mid); return np.tensordot(w, past, 1)-now, (0. if wind is None else np.asarray(wind, float))-speed, R, T

    @property
    def round(self):
        """The body around every bone at rest: its two ends and how thick it is there. What is too small to hold hair off counts for nothing."""
        if not hasattr(self, "_round"):
            out, flat = np.zeros((self.start[-1], 2, 4), "f4"), np.zeros(self.start[-1], "f4")
            for i, l in enumerate(self.limbs):
                j, r = (l.joints, l.radii) if len(l.joints) > 1 else (np.repeat(l.joints, 2, 0), np.repeat(l.radii, 2)); a = self.start[i]
                for e in (0, 1): out[a:a+len(j)-1, e] = np.c_[j[e:len(j)-1+e], r[e:len(j)-1+e]]
                if l.kind == "ulna" and hasattr(self, "hand_triangles"): continue
                if l.kind not in ("finger", "wing", *FACE): flat[a:a+len(j)-1] = 1/l.flat
            self._round, self.flat = out, flat
        return self._round

    def beyond(self, b, p):
        """How far out of the body around bone b points at rest are."""
        return around(np.concatenate((np.zeros((1, 15, 4), "f4"), self.round[b][None], np.full((1, 1, 4), self.flat[b])), 1), p[None])[1][0, :, 0]

    def told(self, t, R, T, late=None, swell=None, air=None, life=0.):
        """Bones as the GPU reads them, with all that hanging things need."""
        out = told(R, T, late, swell); out[:, 15:17] = self.round; out[:, 17, 0] = self.flat; out[:, 14, 3] = t; out[:, 17, 1] = .35*life; out[:, 17, 3] = self.sockets
        if air is not None: out[:, 14, :3] = air
        return out

    def shoulders(self, R, T):
        """Lift a joined arm and all its children after forward kinematics."""
        broad = {}
        T = np.array(T); C = R[self.start[self.order[0]+1]-1]
        for l in self.limbs:
            if l.name not in self.risen: continue
            i = self.named[l.name]; s = slice(self.start[i], self.start[i+1]); a = l.joints[1]-l.joints[0]; d = C.T @ R[s.start] @ a; high, was = (np.degrees(np.arccos(np.clip(-v[2]/np.linalg.norm(v), -1, 1))) for v in (d, a))
            out = 1-(d[1]**2+min(d[0]*np.sign(a[0]), 0)**2)/(d @ d); rise = self.height*(.035*smooth(30., 165., high) if self.whole_arms else .017*smooth(45., 150., high))*(.4+.6*out); T[s] += C @ self.risen[l.name]*rise; up_ = smooth(4., 60., high-was)*out; broad[s.start] = (.075 if self.whole_arms else .048)*self.height*up_, rise, up_
        # Correcting the upper arm after forward kinematics also moves its children.
        for i, child in enumerate(self.limbs):
            if child.kind in ("finger", "ulna") and child.on in self.risen:
                parent = self.start[self.up[i]]
                T[self.start[i]:self.start[i+1]] += C @ self.risen[child.on]*broad[parent][1]
        return T, broad

    def places(self, R, T):
        """Where the joints are, by name."""
        out = Joints()
        out.frames = {}
        for i,l in enumerate(self.limbs):
            for k,p in enumerate(l.joints):
                key = l.name+(f".{k}" if k else "")
                b = self.start[i]+min(k,max(0,len(l.joints)-2))
                out[key],out.frames[key] = R[b]@p+T[b],R[b]
        return out


def between_poses(poses, t):
    """The two poses time t lies between, and how far along it is. Each one is there `at` its second and stays for `hold`."""
    own = sorted(poses, key=lambda q: q["at"]); k = sum(q["at"] <= t for q in own)
    if k == 0: return own[0], None, 0.
    left = own[k-1]["at"]+own[k-1].get("hold", 0)
    if k == len(own) or t <= left: return own[k-1], None, 0.
    return own[k-1], own[k], (t-left)/max(own[k]["at"]-left, 1e-6)


def past_poses(poses, a, b):
    """The poses before a and after b where the figure goes through a and through b without a stop, each with how long the way there takes beside the one from a to b."""
    own = sorted(poses, key=lambda q: q["at"]); i, j = (next(n for n, q in enumerate(own) if q is k) for k in (a, b)); long = lambda n: max(own[n]["at"]-own[n-1]["at"]-own[n-1].get("hold", 0), 1e-6)
    return (own[i-1], long(i)/long(j)) if i and not a.get("hold") else (None, 1.), (own[j+1], long(j+1)/long(j)) if j+1 < len(own) and not b.get("hold") else (None, 1.)


def swing(beat=1.5, loss=.42, long=90):
    """The way a weight on a spring answers its hand, sampled at 60 a second. It keeps up with a steady pace."""
    x = np.arange(long)/60; o = 2*np.pi*beat; d = o*np.sqrt(1-loss**2); h = np.exp(-loss*o*x)*(2*loss*o*np.cos(d*x)+o*(1-2*loss**2)/np.sqrt(1-loss**2)*np.sin(d*x)); e = np.exp(-loss*o*x)
    A = np.array([[e.sum(), (e*x).sum()], [(e*x).sum(), (e*x*x).sum()]]); a, b = np.linalg.solve(A, [1-h.sum()/60, -(h*x).sum()/60]); return h/60+e*(a+b*x)


def pace(over=.15, long=90):
    """How fast something goes, from where it was, sampled at 60 a second and evened out over a moment."""
    g = np.exp(-np.arange(long-1)/60/over); g /= g.sum(); return 60*(np.r_[g, 0]-np.r_[0, g])


SWINGS, DRAG = np.stack([swing(*q) for q in ((2.3, .36), (1.4, .32), (.95, .3))]), pace()      # a thing 7 cm long, one of 21 and one of 64


def blown(wind, t):
    """How a wind that changes moves what hangs. It leans over a moment later, and swings back past where it hung."""
    return np.tensordot(SWINGS[1], [wind(t-k/60) for k in range(SWINGS.shape[1])], 1)


# ---- which bones move which points --------------------------------------------------------
def spreads(start, ups, limbs, own, axes, places, label, flow, inside, rounds, reach, b):
    """How far the hold of bone b runs through the flesh round it: the box it stays in and how strong it is there."""
    limb = int(np.searchsorted(start, b, "right")-1); kin = {limb}; up = limb
    for _ in range(2):
        up = ups[up] if up >= 0 else -1
        if up >= 0: kin.add(up)
    for i in own:
        j = ups[i]
        if j == limb or j >= 0 and ups[j] == limb: kin.add(int(i))
    at = np.argwhere(places == b); a, z = np.maximum(at.min(0)-reach, 0), np.minimum(at.max(0)+reach+1, places.shape); box = tuple(slice(i, j) for i, j in zip(a, z))
    open_ = np.isin(label[box], [k for k, i in enumerate(own) if int(i) in kin]); l = limbs[limb]
    if l.on: q = np.stack(np.meshgrid(*(axes[k][a[k]:z[k]] for k in range(3)), indexing="ij"), -1); open_ |= inside[box] & (np.linalg.norm(q-l.joints[0], axis=-1) < 2*l.reach)
    ends = [np.flatnonzero(open_.any(k))[[0, -1]] for k in ((1, 2), (0, 2), (0, 1))]; tight = tuple(slice(i, j+1) for i, j in ends); open_ = open_[tight]      # nothing gets out of what is open
    box = tuple(slice(b.start+t.start, b.start+t.stop) for b, t in zip(box, tight)); w, f = np.ascontiguousarray(places[box] == b, "f4"), np.ascontiguousarray(flow[box]*open_, "f4"); dims = np.array(w.shape, "i8")
    _native().ashen_clay_spread(_at(w), _at(f), _at(dims), rounds)
    return box, w


class Binding:
    """How much of every bone there is at every place in and around a body.

    `solid` says how far points are from the body, less than nothing inside. Each place belongs to the limb
    it lies on, and at a joint the two sides run into each other through the flesh, never across a gap. Limbs
    too thin for the grid share out what their parent has there on a finer one."""

    def __init__(self, skeleton, solid, lo, hi, cells=190, limbs=None, sheet=False):
        self.s = skeleton; use = [i for i, l in enumerate(skeleton.limbs) if l.kind not in FACE and (limbs is None or i in limbs)]; self.sheet = [i for i in use if skeleton.limbs[i].kind != "body" or not skeleton.limbs[i].on] if sheet else []; self.wings = [i for i in use if skeleton.limbs[i].kind == "wing"]; size = float(np.max(hi-lo)); h = size/cells; thick = np.array([np.median(l.wide) for l in skeleton.limbs]); self.levels = []
        thin = {i for i in use if skeleton.limbs[i].on and skeleton.limbs[i].kind != "wing" and thick[i] < 1.7*h}; big = [i for i in use if i not in thin]
        pad = 4*h; self.levels.append(self.level(big, solid, lo-pad, hi+pad, h)); groups = {}
        for i in sorted(thin, key=skeleton.depth):
            if skeleton.up[i] not in thin: groups.setdefault(skeleton.up[i], []).append(i)
        for top, some in groups.items():                                # thin limbs that start close together share a grid
            while some:
                first = some.pop(0); near = [i for i in some if np.linalg.norm(skeleton.limbs[i].joints[0]-skeleton.limbs[first].joints[0]) < 14*thick[first]]; some = [i for i in some if i not in near]; own = [first, *near]
                own += [i for i in thin if skeleton.up[i] in own]; q = np.concatenate([skeleton.limbs[i].line for i in own]); w = max(thick[i] for i in own); f = max(np.median([thick[i] for i in own])/3.6, np.ptp(q, 0).max()/150)
                self.levels.append((top, *self.level([top, *own], solid, q.min(0)-3.5*w, q.max(0)+3.5*w, f)))

    def level(self, own, solid, lo, hi, h):
        s = self.s; mid = np.round(lo/h)*h; n = np.ceil((hi-mid)/h).astype(int)+1; axes = [mid[k]+h*np.arange(n[k]) for k in range(3)]; grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype("f4")
        d = solid(grid, 3*h).reshape(n); inside = d < 0; inside |= (d < .87*h) & ~binary_dilation(inside)       # a sheet thinner than the grid still counts
        P = grid[inside.ravel()]; far = np.empty((len(own), len(P)), "f4"); along = np.empty_like(far)
        for k in range(len(own)): far[k], along[k] = s.limbs[own[k]].near(P)
        who = far.argmin(0); u = along[who, np.arange(len(P))]; own = np.array(own); count = np.array([max(1, len(s.limbs[i].joints)-1) for i in own])
        bone = s.start[own[who]]+np.minimum(np.floor(u).astype(int), count[who]-1); wide = np.array([np.interp(u[who == k], np.arange(len(s.limbs[i].wide))/SPAN, s.limbs[i].wide).astype("f4") if (who == k).any() else 0 for k, i in enumerate(own)], object); r = np.empty(len(P), "f4")
        for k in range(len(own)): r[who == k] = wide[k]
        spread = np.zeros(n, "f4"); spread[inside] = np.clip(.52*r*np.array([min(1, s.limbs[i].flat*1.1) for i in own])[who], .8*h, None); rounds = int(np.clip(np.ceil(3.2*(spread.max()/h)**2), 6, 260)); flow = np.minimum(spread**2/(2*h*h*rounds), .166).astype("f4")
        label = np.full(n, -1); label[inside] = who; names = np.unique(bone); out = {}
        places = np.full(n, -1); places[inside] = bone; index = distance_transform_edt(~inside, return_distances=False, return_indices=True)

        reach = int(3.2*spread.max()/h)+2; alike = partial(spreads, s.start, s.up, s.limbs, own, axes, places, label, flow, inside, rounds, reach)
        for b, (box, w) in zip(names, together(alike, names)): full = np.zeros(n, "f4"); full[box] = w; out[int(b)] = full
        total = np.maximum(sum(out.values()), 1e-6); soft = ~inside

        def beyond(b): w = (out[b]/total)[tuple(index)]; g = gaussian_filter(w, 1.); return b, np.where(soft, g, w).astype("f4")      # cloth and hair outside follow the flesh nearest to them
        return dict(together(beyond, names)), mid, h

    @staticmethod
    def sample(level, p, bones=None):
        fields, lo, h = level; at = ((p-lo)/h).T; return {b: map_coordinates(f, at, order=1, mode="nearest", output="f4", prefilter=False) for b, f in fields.items() if bones is None or b in bones}

    def weights(self, p):
        """The four bones that move each point the most, and how they share it."""
        W = np.zeros((len(p), self.s.start[-1]), "f4")

        def some(c):
            q, w = p[c], W[c]
            for b, v in self.sample(self.levels[0], q).items(): w[:, b] = v
            for top, *level in self.levels[1:]:
                held = np.arange(self.s.start[top], self.s.start[top+1]); have = w[:, held].sum(1); lo, h = level[1], level[2]; n = np.array(next(iter(level[0].values())).shape); near = np.flatnonzero((have > .001) & ((q > lo+h) & (q < lo+h*(n-2))).all(1))
                if not len(near): continue
                got = self.sample(level, q[near]); mine = sum(v for b, v in got.items() if b in held); other = sum(v for b, v in got.items() if b not in held); edge = smooth(0, 3*h, np.minimum(q[near]-lo-h, lo+h*(n-2)-q[near]).min(1)); all_ = np.maximum(mine+other, 1e-6)
                keep_ = 1-edge*other/all_
                for b in held: w[near, b] *= keep_
                for b, v in got.items():
                    if b not in held: w[near, b] += have[near]*edge*v/all_
            for own in [self.sheet] if self.sheet else [[i] for i in self.wings]:      # the skin of a wing goes with the bone that is as far out as it is
                held = np.concatenate([np.arange(self.s.start[i], self.s.start[i+1]) for i in own]); have = w[:, held].sum(1); some_ = np.flatnonzero(have > .001)
                if not len(some_) or len(held) < 2: continue
                v = q[some_]; limbs = [self.s.limbs[i] for i in own]; out = {l.name: outward(l.joints, v) for l in limbs if l.kind == "wing"}; past = np.clip(np.max([u/U[1] for U, u in out.values()], 0), 0, 9); k = []
                for l in limbs:
                    if l.kind == "wing": U, u = out[l.name]; far = np.maximum(np.maximum(U[:-1]-u[:, None], u[:, None]-np.r_[U[1:-1], np.inf]), 0)/(U[-1]/(len(U)-1)); k.append(np.exp(-far/.4)); continue
                    a, b = l.joints[:-1], l.joints[1:]; d = np.linalg.norm(v[:, None]-(a+b)/2, axis=2); near = np.exp(-(d-d.min(1, keepdims=True))/(.5*np.linalg.norm(b-a, axis=1).mean())); k.append(near/near.sum(1, keepdims=True)*np.exp(-past/.4)[:, None])
                k = np.concatenate(k, 1); w[np.ix_(some_, held)] = have[some_, None]*k/np.maximum(k.sum(1, keepdims=True), 1e-12)
        together(some, batches(len(p), 30000)); return W

    def separate(self, p, weights):
        """Keep sampled thigh fields from reaching across the gap.

        The outer grid cells are smoothed, so a sample between close legs
        can include the other leg. Transfer only that share before keeping
        the four strongest bones. Above the fork and on its centre line keep
        the shared hold. At the fork, where the two are one flesh, the change
        from leg to leg is spread wider than below it, so that a step does not
        crease it. Worn cloth is left as it evened out, so that a skirt over
        both legs stays in one piece.
        """
        s = self.s
        if not all(name in s.named for name in ("left_leg", "right_leg")):
            return weights
        left, right = (s.named[name] for name in ("left_leg", "right_leg"))
        a, b = (s.limbs[i].joints[0] for i in (left, right))
        half = (a-b)*.5
        radius = np.linalg.norm(half)
        if radius == 0: return weights
        v = (p-(a+b)*.5)/radius
        x = v @ (half/radius)
        depth = -v[:,2]
        ids = np.flatnonzero((depth>.68) & (depth<6.) & (abs(x)<1.9) & (abs(v[:,1])<2.))
        if not len(ids): return weights
        u = depth[ids]
        strip = .065+.235*(1.-smooth(1.0,1.8,u))        # half its width, in half-widths between the hips
        fraction = smooth(.68,1.30,u)*smooth(0.,1.,abs(x[ids])/strip)*(1.-smooth(5.,6.,u))
        near = np.where(x[ids]>0, s.start[left], s.start[right])
        far = np.where(x[ids]>0, s.start[right], s.start[left])
        take = (weights[ids,far]*fraction).astype("f4")
        out = weights.copy()
        out[ids,far] -= take
        out[ids,near] += take
        return out

    def bind(self, p, W=None, loose=0., whole=None, middle=None, fall=0., own=.5, bends=None):
        """Everything the GPU needs to move these points. `whole` numbers pieces that are too hard to bend,
        except those marked in `bends`, or those with a joint inside where nothing is marked.
        What is `loose` swings, `fall` below what holds it, and `own` sets each lock apart from the next, from 0 to 1."""
        s = self.s; W = self.weights(p) if W is None else W
        if whole is not None:
            n = whole.max()+1; size = np.maximum(np.bincount(whole, minlength=n), 1); mean = np.stack([np.bincount(whole, W[:, b], n) for b in range(W.shape[1])], 1)/size[:, None]; stiff = ~(self.jointed(p, whole, n, mean) if bends is None else bends); some = stiff[whole]; W = W.copy(); W[some] = mean[whole[some]]
        if W.shape[1] < 4: W = np.pad(W, ((0, 0), (0, 4-W.shape[1])))
        A, B = self.ends(); out = np.zeros(len(p), BIND); middle = None if middle is None else np.broadcast_to(middle, p.shape)

        def some(c):
            q, v = p[c], W[c]; top = np.argpartition(-v, 3, axis=1)[:, :4]; w = np.take_along_axis(v, top, 1); w = w-np.partition(v, -5, axis=1)[:, -5:-4] if v.shape[1] > 4 else w; w[w < .002] = 0;   # what the fifth has is taken off the four, so none ever drops out at once
            w /= np.maximum(w.sum(1, keepdims=True), 1e-6); top = np.minimum(top, len(A)-1); out["bone"][c] = top; out["weight"][c] = np.round(w*65535); m = np.zeros((len(q), 3), "f4")
            for k in range(4):                                           # the middle of the limb beside each point
                a, v = A[top[:, k]], (B-A)[top[:, k]]; u = np.clip(((q-a)*v).sum(1)/np.maximum((v*v).sum(1), 1e-9), 0, 1)[:, None]; m += w[:, k:k+1]*(a+u*v)
            out["middle"][c] = m if middle is None else np.where(np.isfinite(middle[c]), middle[c], m)
        together(some, batches(len(p), 30000)); out["loose"] = loose; out["fall"] = fall; out["own"] = np.round(np.multiply(own, 65535)); return out

    def ends(self):
        A, B = [], []
        for l in self.s.limbs:
            j = l.joints if len(l.joints) > 1 else np.repeat(l.joints, 2, 0); A.append(j[:-1]); B.append(j[1:])
        return np.concatenate(A).astype("f4"), np.concatenate(B).astype("f4")

    def jointed(self, p, whole, n, mean):
        """Whether a joint lies well inside a piece, with a good share of it on either side."""
        out = np.zeros(n, bool)
        for i, l in enumerate(self.s.limbs):
            for k in range(1, len(l.joints)-1): a = self.s.start[i]+k; out |= (mean[:, a-1] > .2) & (mean[:, a] > .2)
        return out


TIP, BESIDE, LONG = .6, 0., .45                 # how far in from the middle of an elbow the skin turns, in halves of its thickness: over the tip of the bone and beside it. And how far along the arm the tip goes


def hinge_lines(s, move):
    """The elbow of each arm and the folds above each ankle."""
    legs = {leg.name: leg for leg in move.walkers}
    for name in move.arms+move.legs:
        i = s.named[name]; l = s.limbs[i]
        if len(l.joints) < 3: continue
        yield i, [1.] if name in move.arms else np.diff((legs.get(name) or Leg(l, move.ahead, move.side)).fold)


def hinge_span(j, k, count):
    """Leave the next joint its own stretch, even on a short, many-jointed leg."""
    v = np.diff(j[k-1:k+2], axis=0); length = np.linalg.norm(v, axis=1)
    if length.min() < 1e-8: return
    a, c = v/length[:, None]
    if a @ c < -.95: return
    limit = min(length[0]*(.5 if k > 1 else .75), length[1]*(.5 if k < count else .75))
    return (a+c)/np.linalg.norm(a+c), c-a, limit


def hinges(s, p, bind, skin):
    """Give each hinge the section of its own limb. Do this before splitting off twist."""
    move = Mover(s)      # the hands and stance need not have been fitted yet
    owner = np.take_along_axis(bind["bone"], bind["weight"].argmax(1)[:, None], 1)[:, 0]
    hands = [b for i, l in enumerate(s.limbs) if l.kind in ("finger", "ulna") or l.name in move.arms
             for b in range(s.start[i]+(2 if l.name in move.arms else 0), s.start[i+1])]
    if hands: skin = skin & ~((bind["weight"] > 0) & np.isin(bind["bone"], hands)).any(1)
    for i, folds in hinge_lines(s, move):
        l = s.limbs[i]; j = l.joints
        for k, fold in enumerate(folds, 1):
            b = s.start[i]+k
            ids = np.flatnonzero(skin & ((owner == b-1) | (owner == b)))
            if not len(ids) or not (span := hinge_span(j, k, len(folds))): continue
            along, turn, limit = span
            way = turn if np.linalg.norm(turn) > .1 else fold*move.ahead
            inside = across(along, way, [0, 0, 1], move.side)
            x, y, z = np.array([along, inside, np.cross(along, inside)]) @ (p[ids]-j[k]).T
            ring = (np.abs(x) < .25*l.radii[k]) & (np.hypot(y, z) < 2*l.radii[k])
            if ring.sum() < 8: continue
            low, high = np.percentile(np.c_[y[ring], z[ring]], [2, 98], axis=0)
            r, wide = (high-low)/2
            if min(r, wide) < 1e-8: continue
            inner = smooth(low[0], high[0], y)
            reach = min(1.8*r, limit)      # spread further, an arm bends like a hose, and shorter it cuts into itself
            far = (np.hypot(y, z)-np.abs(x)*np.linalg.norm(turn))/max(r, wide)
            m = (np.abs(x) < reach) & (far < 2)
            ids, x, inner = ids[m], x[m], inner[m]
            width = reach*(1-inner/5)
            t = smooth(-width, width, x)
            # Moving the pivot has no effect until the two bones disagree.
            u, side = x/r, (z[m]-(high[1]+low[1])/2)/wide
            back = np.exp(-4*(u*u+side*side))*(1-inner)
            crease = np.exp(-36*u*u-2*side*side)*inner
            pivot = j[k]+(.5*x*(1-inner))[:, None]*along+(r*(2*back+crease)/10)[:, None]*inside
            # Ease back into the original weights and centres at either end and at attachments.
            bone, w = bind["bone"][ids], bind["weight"][ids]/65535.
            pair = (bone == b-1) | (bone == b)
            share = smooth(.5, 1, (w*pair).sum(1))*smooth(1, .8, np.abs(x)/reach)*smooth(2, 1.5, far[m])
            use = share > 0
            ids, share, t, pivot = ids[use], share[use, None], t[use], pivot[use]
            old = np.c_[(w*(bone == b-1)).sum(1), (w*(bone == b)).sum(1), w*~pair]
            new = old[use]*(1-share); new[:, :2] += np.c_[1-t, t]*share
            top = np.argsort(-new, axis=1, kind="stable")[:, :4]
            new = np.take_along_axis(new, top, 1); new /= new.sum(1, keepdims=True)
            quant = np.rint(65535*new).astype(int)
            quant[np.arange(len(ids)), new.argmax(1)] += 65535-quant.sum(1)
            bind["bone"][ids] = np.take_along_axis(np.c_[np.broadcast_to([b-1, b], (len(ids), 2)), bone[use]], top, 1)
            bind["weight"][ids] = quant
            bind["middle"][ids] += share*(pivot-bind["middle"][ids])
    return bind


def pointed(s, p, bind, skin, shape=None):
    """The same binding with a bone at the tip of every elbow. What lies over the tip of a bent elbow goes out further than what
    lies beside it. If all of it goes out alike, there is a ball at the end of the arm. `shape` says which of the points tell how
    thick the arm is, where some only lie on it."""
    move = Mover(s); out = bind
    for i, _ in hinge_lines(s, move):
        l = s.limbs[i]; j = l.joints
        if l.name not in move.arms or not (span := hinge_span(j, 1, 1)): continue
        along, turn, _ = span; inside = across(along, turn if np.linalg.norm(turn) > .1 else move.ahead, [0, 0, 1], move.side); own = np.r_[s.start[i]:s.start[i+1], [s.start[k] for k, q in enumerate(s.limbs) if q.kind == "ulna" and q.on == l.name]]
        ids = np.flatnonzero(skin & (np.linalg.norm(p-j[1], axis=1) < 3*l.radii[1])); ids = ids[(bind["weight"][ids]*np.isin(bind["bone"][ids], own)).sum(1) > 60000]
        if len(ids) < 50: continue
        x, y, z = np.array([along, inside, np.cross(along, inside)]) @ (p[ids]-j[1]).T; ring = (np.abs(x) < .25*l.radii[1]) & (True if shape is None else shape[ids])
        if ring.sum() < 8: continue
        low, high = np.percentile(np.c_[y[ring], z[ring]], [2, 98], axis=0); r, wide = (high-low)/2; side = (z-(high[1]+low[1])/2)/wide; much = smooth(high[0]-.6*r, low[0]+.3*r, y)*np.exp(-(x/(LONG*r))**2)
        if out is bind: out = bind.copy()
        now = (out["middle"][ids]-j[1]) @ inside; out["middle"][ids] += ((r*(BESIDE+(TIP-BESIDE)*np.exp(-(side/.5)**2))-now)*much)[:, None]*inside
    return out


def outward(joints, p):
    """How far out along a wing its joints and some points are. Where they lie front to back does not count."""
    way = joints[-1]-joints[0]; side = way*[1, 0, 1]; way = side if np.linalg.norm(side) > .5*np.linalg.norm(way) else way; way = way/max(np.linalg.norm(way), 1e-9); U = np.maximum.accumulate((joints-joints[0])@way)
    return U+np.arange(len(U))*1e-4*U[-1], (p-joints[0])@way


def lumps(corners, count, places=None):
    """Which separate piece every point belongs to. With their places, points in the same one are joined, as along a sharp edge."""
    t = np.asarray(corners).reshape(-1, 3); a, b = np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]]
    if places is not None: order = np.lexsort(np.asarray(places).T); same = (np.diff(np.asarray(places)[order], axis=0) == 0).all(1); a, b = np.r_[a, order[:-1][same]], np.r_[b, order[1:][same]]
    return connected_components(coo_matrix((np.ones(len(a), "u1"), (a, b)), (count, count)), directed=False)[1]


# ---- a mesh in a pose ---------------------------------------------------------------------
def told(R, T, late=None, swell=None):
    """Bones as the GPU reads them, CoreBone in Core.metal."""
    out = np.zeros((len(R), 18, 4), "f4"); out[:, :3, :3], out[:, :3, 3] = R, T; out[:, 3] = Rotation.from_matrix(R).as_quat()
    if late is not None: out[:, 4:13] = late.transpose(1, 0, 2, 3).reshape(-1, 9, 4)
    if swell is not None: out[:, 13, 0] = swell
    return out


def leaned(p, bones):
    """coreLean in Core.metal: points at rest shifted for the side a camera sees, and the bones without the rows that say how far."""
    if len(bones) < 2 or bones[-1, 0, 0] != MARK: return p, bones
    box = bones[-1].ravel(); n = box[1:4].astype(int); kept = len(bones)-1-int(box[8]); shift = bones[kept:-1].reshape(-1, 3); at = np.clip((p-box[4:7])*box[7], 0, n-1.001); i = at.astype(int); f = at-i; out = np.zeros_like(at)
    for c in range(8): o = np.array([c & 1, c >> 1 & 1, c >> 2]); j = i+o; out += np.where(o, f, 1-f).prod(1, keepdims=True)*shift[(j[:, 0]*n[1]+j[:, 1])*n[2]+j[:, 2]]
    return p+out, bones[:kept]


def bent(p, bind, bones):
    """What the GPU does, for a few points."""
    w = bind["weight"]/np.float32(65535); B = bones[bind["bone"]]; seat = np.where(w > 0, B[:, :, 17, 3], 0).max(1).astype(int); held = np.flatnonzero(seat); at = p; p, kept = leaned(p, bones); p = np.where((seat > 0)[:, None], at, p) if len(held) else p; c = bind["middle"]; q = 0
    for k in range(4): one = B[:, k, 3]*w[:, k:k+1]; q = q+np.where((q*one).sum(1, keepdims=True) < 0, -one, one)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    turned = lambda q, v: v+q[:, 3:]*(t := 2*np.cross(q[:, :3], v))+np.cross(q[:, :3], t); s = 1+(w*B[:, :, 13, 0]).sum(1, keepdims=True); M = np.einsum("nk,nkij->nij", w, B[:, :, :3]); out = np.einsum("nij,nj->ni", M[:, :, :3], c)+M[:, :, 3]+turned(q, p-c)*s
    if len(held): H = bones[seat[held]-1, :3]; rest = np.einsum("nji,nj->ni", H[:, :, :3], out[held]-H[:, :, 3]); out[held] += np.einsum("nij,nj->ni", H[:, :, :3], leaned(rest, bones)[0]-rest)      # what turns in a socket leans as the place it has come to
    bones = kept
    if len(m := np.flatnonzero((bind["loose"] > 0) & (bind["fall"] > 0))):
        flow = ending(bones); flows = np.zeros(len(m), bool); down = turned(q[m], np.tile(np.float32([0, 0, -1]), (len(m), 1)))
        if flow is not None: only = int(flow[-1, 16, 2]); flows = ((bind["bone"][m]+1 == only)*w[m]).sum(1) > .5 if only else ~flows; k = m[flows]; out[k] = moved(flow, p[k], bind["own"][k]/65535, smooth(0, .2, bind["loose"][k]), out[k])
        out[m] = hung(p[m], bind[m], bones, out[m], down, flows)
    return out


def around(b, p):
    """coreRound in Core.metal, for bones by points: the way out of the body around each bone, and how far out they are."""
    flat = np.ones((len(b), 1, 3), "f4"); flat[:, 0, 1] = b[:, 17, 0]; u = b[:, None, 15, :3]*flat; v = b[:, None, 16, :3]*flat-u; q = p*flat-u; t = np.clip((q*v).sum(2, keepdims=True)/np.maximum((v*v).sum(2, keepdims=True), 1e-12), 0, 1); d = q-t*v; far = np.sqrt((d*d).sum(2, keepdims=True)); n = d*flat
    return n/np.maximum(np.sqrt((n*n).sum(2, keepdims=True)), 1e-7), (far-(b[:, None, 15, 3:]*(1-t)+b[:, None, 16, 3:]*t))/b[:, None, 17, :1]


def hung(p, bind, bones, place, rest, flows):
    """coreHang in Core.metal: where something that hangs is. What `flows` its curtain has taken along already."""
    size = lambda v: np.linalg.norm(v, axis=1, keepdims=True); w = bind["weight"]/np.float32(65535); B = bones[bind["bone"]]; fall, own, much = (x.astype("f4")[:, None] for x in (bind["fall"], bind["own"]/65535, bind["loose"])); down = np.float32([0, 0, -1])
    beat = np.clip(np.log2(np.maximum(fall*(.75+.6*own), 1e-4)/.07)/1.6, 0, 2); low = np.minimum(beat.astype(int), 1); each = np.einsum("nk,nkbij,nj->nbi", w, B[:, :, 4:13].reshape(*B.shape[:2], 3, 3, 4), np.c_[p-fall*down, np.ones(len(p))]); at = np.arange(len(p)); lag = each[at, low[:, 0]]*(1-beat+low)+each[at, low[:, 0]+1]*(beat-low)
    air = np.einsum("nk,nkj->nj", w, B[:, :, 14]); lag[flows], air[flows, :3] = 0, 0; stir = (w*B[:, :, 17, 1]).sum(1, keepdims=True); wind, t = air[:, :3], air[:, 3:]-.35*np.sqrt(fall); speed = size(wind); q = place-.6*wind*t; a = np.float32([1.7, 2.3, 1.9])*(t*(1+.15*speed))+own*np.float32([6.28, 3.1, 4.7]); (x, y, z), (i, j, k) = q.T, a.T
    waves = np.stack((np.sin(i+3.1*y+2*z)+.6*np.sin(2.1*j+5*x), np.sin(j+2.7*z+3*x)+.6*np.sin(1.7*k+5*y), .5*np.sin(k+2.9*x+3*y)), 1)/1.6; wind = wind*(1+.4*waves[:, 1:2])+(stir+.3*speed)*waves; wind = wind*size(wind)/10*fall/(fall+.07)
    way = np.where(flows[:, None], rest, rest*(1-much)+down*much)+much*(lag/fall+wind)+down*1e-4; lean = fall*(way/size(way)-rest); some = bones[bones[:, 17, 0] > 0]

    def beside(b, p): n, far = around(b, (p-b[:, None, :3, 3]) @ b[:, :3, :3]); return n @ b[:, :3, :3].transpose(0, 2, 1), far
    if len(some):
        n, far = beside(some, place); far = far-some[:, None, 17, 2:3]; out = (np.exp(-np.maximum(far, 0)/.03)*n).sum(0); out /= np.maximum(size(out), 1e-10); into = np.maximum(-(lean*out).sum(1, keepdims=True)-.4*np.maximum(far.min(0), 0), 0); long = np.maximum(size(lean), 1e-9)
        lean = (lean+into*out)*(1-.7*np.clip(into/long, 0, 1))
    place = place+lean
    if len(some):
        for k in np.flatnonzero(beside(some, place)[1].min((1, 2)) < .15+some[:, 17, 2]):  # those far from every point push nothing
            b = some[k:k+1]; over = b[0, 17, 2]; (n,), (now,) = beside(b, place); place = place+np.maximum(np.minimum(around(b, p[None])[1][0], over)-now, 0)*(now < over)*n
    return place


def split(bind, much, bones, first):
    """A binding in which part of what some bones hold goes to bones of its own, from `first` on."""
    out = bind.copy(); W, B = out["weight"].astype(int), out["bone"].astype(int)
    for j, b in enumerate(bones):
        i, k = np.nonzero((B == b) & (W > 0)); part = np.round(W[i, k]*much[i, j]).astype(int); has = (B[i] == first+j) & (W[i] > 0); there = has.any(1)      # where that bone already holds a point, it holds it more
        W[i[there], k[there]] -= part[there]; W[i[there], has[there].argmax(1)] += part[there]; i, k, part = i[~there], k[~there], part[~there]
        rest = W[i].copy(); rest[np.arange(len(i)), k] = 1 << 20; least = rest.argmin(1); small = W[i, least]; ok = part > small      # a fifth hold has no room, so the smallest goes to the thigh
        i, k, part, least, small = i[ok], k[ok], part[ok], least[ok], small[ok]; W[i, k] += small-part; W[i, least], B[i, least] = part, first+j
    out["weight"], out["bone"] = W, B; return out


def outer(p, bind, count, ways=26):
    """A few points of a mesh that show how far it reaches in any pose."""
    rng = np.random.default_rng(4); d = rng.normal(size=(ways, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); most = bind["bone"][np.arange(len(p)), bind["weight"].argmax(1)]; order = np.argsort(most, kind="stable"); at = np.searchsorted(most[order], np.arange(count+1)); keep = []
    for b in range(count):
        own = order[at[b]:at[b+1]]
        if len(own): own = own[::max(1, len(own)//20000)]; keep.append(own[(p[own] @ d.T).argmax(0)])
    return np.unique(np.concatenate(keep))


_THINNED = {}


def thinned(rows, own, amounts):
    """The rows that move points before the bones do, and the runs of them in `amounts`, for a mesh of fewer points: `own` says
    which point of the full mesh each of its points is. A run that lost all its points is left out."""
    runs = tuple((first, count) for first, count, _ in amounts); key = id(rows), id(own)
    got = _THINNED.get(key)
    if got is None or got[0] is not rows or got[1] is not own:
        back = np.full(max(int(own.max(initial=0)), int(rows["at"].max(initial=0)))+1, -1); back[own] = np.arange(len(own))
        at = back[rows["at"]]; kept = rows[at >= 0].copy(); kept["at"] = at[at >= 0]
        if len(_THINNED) >= 256: _THINNED.clear()
        got = _THINNED[key] = rows, own, kept, np.concatenate(([0], np.cumsum(at >= 0)))
    kept, before = got[2], got[3]
    return kept, [(int(before[first]), int(before[first+count]-before[first]), much) for (first, count), (_, _, much) in zip(runs, amounts) if before[first+count] > before[first]]


class Bent(Mesh):
    """A mesh at rest and the bones that bend it. Only the bones travel, and the GPU does the rest."""

    def __init__(self, rest, bind, bones, some):
        """`some` are the points that show how far it reaches. Without `bind`, they come with their places on the bones, and `rest` knows the others."""
        self.rest, self.bones, self.corners = rest, bones, rest.corners; p, b = (rest.positions[some], bind[some]) if bind is not None else some; self.reach = self.positions = bent(p, b, bones).astype("f4")
        if (flow := ending(leaned(p[:0], bones)[1])) is not None: self.reach = self.positions = np.concatenate((self.positions, strayed(flow).astype("f4")))
        if bind is not None: self.bind = bind
        if hasattr(rest, "alive"): self.alive = rest.alive

    def __getattr__(self, k):
        if k != "bind" or "rest" not in self.__dict__: raise AttributeError(k)
        return self.rest.bind

    @property
    def ends(self): return self.positions.min(0), self.positions.max(0)

    def seen(self, dot):
        """The same pose in as many points as a picture shows that has `dot` metres of it in one dot."""
        rest = self.rest.seen(dot) if hasattr(self.rest, "seen") else self.rest
        if rest is self.rest: return self
        if not hasattr(rest, "bind"): rest.bind = self.rest.tie(rest.own)
        made = self.__dict__.setdefault("made", {})
        if id(rest) not in made:
            out = copy(self); del out.made; out.rest, out.corners = rest, rest.corners; made[id(rest)] = out
            if amounts := getattr(self, "amounts", None): rest.looks, out.amounts = thinned(self.rest.looks, rest.own, amounts)
        return made[id(rest)]
