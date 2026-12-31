"""A body is solid, to itself as well. Wherever a move or a pose sends an arm, it goes round the trunk, the legs and the head
and round all that is strapped to them, never through.

The solid is the figure's own skin at rest: how far every place round it lies outside, and which bones hold it there. A point of
an arm is taken back to rest by each of these bones, so the solid bends with the body. Where an arm comes too close, it swings
about its shoulder, no further than it has to. That takes nothing but the pose, so it is the same whenever a moment is asked for.
"""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .sculpt import rotate
from .threads import batches, together

ROOM = 32 << 20                                # bytes for the field and the cells each bone can touch
MANY = 160                                     # points that feel for it on each arm
CELL, ROUND, WAY = .0085, .06, 4.              # of the mesh span: how fine the solid is kept, and how far round the body. And over how many cells the way out is evened, so it leads out of all that lies there and not from one thing into the next
NEAR, HANGS = .012, .008                       # of the mesh span: how close an arm comes about it begins to give way, and how far off it swings by at ease
LAST = .15                                      # radians, the most an arm that moves turns to get the last of it out
DEEP = .008                                    # of the mesh span: what the smooth turn may leave. Chasing the last of it too jerks the arm
HEED, MIND, STEPS, MOST = .2, .05, 8, .08      # how gently an arm gives way, how much it minds, in how many steps, and how far it goes in one
ELBOW = .06                                    # what a turn costs that leaves the hand where it is, beside one that takes it along: an arm gives way with its elbow first
TICK, EVEN = 20, .06                           # how often in a second the way round is looked for, and over how many seconds it is evened
SWING, WIDER = (-24, -12, 0, 12, 24), 26       # degrees an arm at ease is tried ahead and back, and the most it is held out for what hangs at the hips


def solid(s, p, n, bone, weight):
    """What an arm of skeleton `s` may not go into, and the points of each arm that feel for it. None for a figure without arms.

    `bone` and `weight` say what holds each point of its skin. What gives way to a hand is left out of it."""
    many = s.start[-1]; arms = s.mover.arms
    if not arms or s.mover.trunk is None: return None
    root = {}
    for i in s.order: root[i] = i if s.limbs[i].name in arms else root.get(s.up[i])      # the arm a limb belongs to, if any
    main = bone[np.arange(len(bone)), weight.argmax(1)]; stays = main < many
    limb = np.searchsorted(s.start, np.minimum(main, many-1), "right")-1; arm = np.array([-1 if root[i] is None else root[i] for i in range(len(s.limbs))])[limb]
    rng = np.random.default_rng(0); body = np.flatnonzero(stays & (arm < 0))
    if len(body) < 200: return None
    low, high = p[body].min(0).astype(float), p[body].max(0).astype(float); scale = (high-low).max()
    if not scale: return None
    body = body[rng.permutation(len(body))[:45000]]; v, w = p[body].astype(float), n[body].astype(float); tree = cKDTree(v)
    up = np.arange(int(bone.max())+1)
    for i in s.order:                                                # eyes and lids turn in a head that stays as it is
        if s.limbs[i].kind in ("eye", "lid", "face", "brow") and s.up[i] >= 0: up[s.start[i]:s.start[i+1]] = up[s.start[s.up[i]]+s.grown[i]]
    holds = np.unique(up[bone[body]][weight[body] > 0]); holds = holds[holds < many]; which = np.full(len(up), len(holds)); which[holds] = np.arange(len(holds))
    if not len(holds): return None
    share = weight[body]/weight[body].sum(1, keepdims=True)
    held = csr_matrix((share.ravel(), which[up[bone[body]]].ravel(), np.arange(len(body)+1)*bone.shape[1]), shape=(len(body), len(holds)+1))[:, :-1]
    h, wide, near = CELL*scale, ROUND*scale, NEAR*scale; lo = low-wide; room = ROOM//(16+5*len(holds))
    while (size := np.ceil((high+wide-lo)/h).astype(int)+1).prod() > room: h *= max(1.01, (size.prod()/room)**(1/3))
    field = np.empty((size.prod(), 4+len(holds)), "f4"); hold = field[:, 4:]; distance = np.empty(len(field))

    def far(b):
        q = lo+h*np.stack(np.unravel_index(np.arange(b.start, b.stop), size), 1); d, i = tree.query(q, 8); g = 1/(d+.12*h)**2; g /= g.sum(1, keepdims=True); out = (((q[:, None]-v[i])*w[i]).sum(2)*g).sum(1)
        distance[b] = np.where(out < 0, -d[:, 0], d[:, 0])*np.minimum(1, np.abs(out)/np.maximum(.5*d[:, 0], 1e-9))
        weights = csr_matrix((g.ravel(), i.ravel(), np.arange(len(q)+1)*8), shape=(len(q), len(body)))
        hold[b] = (weights @ held).toarray()
    together(far, batches(len(field), min(6000, (1 << 18)//len(holds))))
    d = gaussian_filter(distance.reshape(size), .6).astype("f4"); field[:, 0] = d.ravel(); field[:, 1:4] = np.stack(np.gradient(gaussian_filter(d, WAY), h), -1).reshape(-1, 3)
    for col in hold.T: gaussian_filter(col.reshape(size), 1., output=col.reshape(size))
    hold /= np.maximum(hold.max(-1, keepdims=True), 1e-6)
    # A cell need only be read if one of its corners comes close.
    close = np.empty(hold.shape, bool)
    for k, col in enumerate(hold.T): close[:, k] = minimum_filter(d+6*h*(1-col.reshape(size)), 2, origin=-1).ravel() <= near
    out = SimpleNamespace(lo=lo, h=h, size=size, bones=holds, field=field, close=close, near=near, arms={})
    for a in arms:
        i = s.named[a]; l = s.limbs[i]; m = np.flatnonzero((arm == i) & (main < many))
        if len(l.joints) < 2 or len(m) < 30: continue
        u = l.joints[1]-l.joints[0]; m = m[(main[m] != s.start[i]) | ((p[m]-l.joints[0]) @ u > .8*(u @ u))]
        if len(m) < 30: continue
        m = m[rng.permutation(len(m))[:6000]]; pick = [int(np.argmax(np.linalg.norm(p[m]-l.joints[0], axis=1)))]; away = np.full(len(m), np.inf)      # spread evenly over it
        for _ in range(min(MANY, len(m))-1): away = np.minimum(away, np.linalg.norm(p[m]-p[m[pick[-1]]], axis=1)); pick.append(int(away.argmax()))
        m = m[pick]; at = p[m].astype(float); still = np.repeat(np.eye(3)[None], many, 0), np.zeros((many, 3))
        out.arms[a] = SimpleNamespace(limb=i, p=at, bone=main[m], own=np.array([b for b in range(many) if root[int(np.searchsorted(s.start, b, "right")-1)] == i]), side=np.sign(l.joints[0][0]-s.limbs[s.named[s.mover.trunk]].joints[-1][0])*np.array([1., 0, 0]), spare=np.minimum(felt(out, at, *still)[0]-out.near, 0))      # where its pictures show an arm close to the body it may come as close
    return out if out.arms else None


def felt(q, x, R, T, near=False):
    """How far places lie outside the body and the way out. With near, skip cells beyond reach."""
    if len(x)*len(q.bones) > 200000:
        return tuple(np.concatenate(v) for v in zip(*(felt(q, x[b], R, T, near) for b in batches(len(x), 200000//len(q.bones)))))
    far, out = np.full(len(x), max(1., q.near)), np.zeros((len(x), 3)); g = ((x[None]-T[q.bones][:, None]) @ R[q.bones]-q.lo)/q.h
    b, i = np.nonzero(((g >= 0) & (g < q.size-1)).all(2))            # only what comes near a bone's own surroundings
    if not len(b): return far, out
    g = g[b, i]; k = g.astype(int); row = (k[:, 0]*q.size[1]+k[:, 1])*q.size[2]+k[:, 2]
    if near:
        use = q.close[row, b]
        if not use.any(): return far, out
        g, k, b, i, row = g[use], k[use], b[use], i[use], row[use]
    f = g-k; side = np.stack((1-f, f), 2); got = np.zeros((len(b), 5))
    for a, c, e in np.ndindex(2, 2, 2):
        at = row+(a*q.size[1]+c)*q.size[2]+e; part = (side[:, 0, a]*side[:, 1, c]*side[:, 2, e])[:, None]; got[:, :4] += part*q.field[at, :4]; got[:, 4] += part[:, 0]*q.field[at, 4+b]
    d = got[:, 0]+6*q.h*(1-got[:, 4]); order = np.lexsort((-d, i)); last = np.r_[i[order][1:] != i[order][:-1], True]; m = order[last]; i = i[m]      # the nearest of what the bones say
    way = np.einsum("nij,nj->ni", R[q.bones[b[m]]], got[m, 1:4]); far[i] = d[m]; out[i] = way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9); return far, out


def costs(tip):
    """What it costs an arm to turn about its shoulder each way, when its hand has reached `tip` from there."""
    h = tip/max(np.linalg.norm(tip), 1e-12); return np.eye(3)-(1-ELBOW)*np.outer(h, h)


def shoulder(s, a, R, T):
    """The shoulder and the points of the arm relative to it."""
    first = s.start[a.limb]; J = R[first] @ s.limbs[a.limb].joints[0]+T[first]
    return J, np.einsum("nij,nj->ni", R[a.bone], a.p)+T[a.bone]-J


def turned(R, T, a, J, Q):
    """The same bones with one arm turned about its shoulder."""
    R, T = R.copy(), T.copy(); T[a.own] = (T[a.own]-J) @ Q.T+J; R[a.own] = Q @ R[a.own]; return R, T


def hung(s, q, stance):
    """The turns of a figure at ease, with its arms held out just as far as they need to swing by its own hips and what it wears there."""
    out = {k: v if np.ndim(v) == 2 else rotate(*v).astype(float) for k, v in stance.items()}; R, T = s.turns(out); ahead, side = s.mover.ahead, s.mover.side; wide = np.arange(0, WIDER+1, 2.)
    for name, a in q.arms.items():
        J, arm = shoulder(s, a, R, T); way = np.sign(np.cross(ahead, [0, 0, -1.]) @ a.side) or 1.
        if arm[:, 2].mean() > 0: continue                              # it does not hang
        open_ = lambda x: Rotation.from_rotvec(np.radians(x)*way*ahead).as_matrix(); every = np.stack([Rotation.from_rotvec(np.radians(b)*side).as_matrix() @ open_(x) for x in wide for b in SWING])
        far = (felt(q, (arm @ every.transpose(0, 2, 1)).reshape(-1, 3)+J, R, T)[0].reshape(len(every), -1)-a.spare).min(1).reshape(len(wide), -1).min(1); need = HANGS*q.near/NEAR
        if far[0] >= need: continue
        k = int(np.argmax(far >= need)) if far.max() >= need else int(far.argmax()); x = wide[k] if far[k] < need or not k else float(np.interp(need, far[k-1:k+1], wide[k-1:k+1])); hold = R[s.start[s.up[a.limb]]+s.grown[a.limb]]
        out[name] = hold.T @ open_(x) @ hold @ out.get(name, np.eye(3))
    return out


def ways(s, q, R, T):
    """How each arm turns about its shoulder to stay outside the body, as the trunk sees it."""
    out = np.zeros((len(q.arms), 3))
    for n, a in enumerate(q.arms.values()):
        J, arm = shoulder(s, a, R, T); long = np.linalg.norm(arm, axis=1).max(); turn = np.zeros(3)
        for _ in range(STEPS):
            x = arm @ Rotation.from_rotvec(turn).as_matrix().T; d, way = felt(q, x+J, R, T, near=True); short = np.maximum(q.near+a.spare-d, 0); on = short > 0
            if not on.any() and not turn.any(): break
            w = short[on]/q.near; along = np.cross(x[on], way[on])/long; C = costs(x[0]); go = np.linalg.solve((along*w[:, None]).T @ along+(HEED*w.sum()+MIND)*C, (along*w[:, None]).T @ short[on]/long-MIND*C @ turn)
            size = np.linalg.norm(go); turn = turn+go*(MOST*np.tanh(size/MOST)/max(size, 1e-12))
        out[n] = turn @ R[s.start[s.up[a.limb]]+s.grown[a.limb]]
    return out


def kept(s, q, R, T, about=None, whole=True):
    """The same bones with every arm outside the body. `about` gives what `ways` said round this moment and how much each
    counts: there are often two ways round a thing, and an arm that looks a little back and ahead goes over from one into the other.
    Without `whole` that is all: what little is left inside gives way as cloth does, and the arm never jerks."""
    if about is None: turns = ways(s, q, R, T)
    else: at, share = about; turns = sum(w*k for w, k in zip(share, at))
    for a, turn in zip(q.arms.values(), turns):
        J, arm = shoulder(s, a, R, T)
        Q = Rotation.from_rotvec(R[s.start[s.up[a.limb]]+s.grown[a.limb]] @ turn).as_matrix()
        # Start with the smooth turn. Only points still inside have a say, the deepest most.
        step, smoothly = 0, Q
        for step in range(2*STEPS*whole):
            x = arm @ Q.T; d, way = felt(q, x+J, R, T, near=True); d = d+DEEP*q.near/NEAR; on = d < 0
            if not on.any(): break
            along = np.cross(x[on], way[on]); depth = -d[on]; w = (depth/depth.max())**2
            easy = along @ np.linalg.inv(costs(x[0])); go = (easy*w[:, None]).T @ depth/max(w @ (along*easy).sum(1), 1e-12)
            Q = Rotation.from_rotvec(go*min(1.05, MOST/max(np.linalg.norm(go), 1e-12))).as_matrix() @ Q
        if step and about is not None:                                 # an arm that moves goes only a little further than its smooth turn. Where that is not enough it finds no way out, and would whip round from one picture to the next
            more = Rotation.from_matrix(Q @ smoothly.T).as_rotvec(); size = np.linalg.norm(more); Q = Rotation.from_rotvec(more*(LAST*np.tanh(size/LAST)/max(size, 1e-12))).as_matrix() @ smoothly
        if step or turn.any(): R, T = turned(R, T, a, J, Q)
    return R, T


def evened(t):
    """The ticks round time t and how much each of them counts."""
    k = np.arange(int(np.ceil((t-3*EVEN)*TICK)), int(np.floor((t+3*EVEN)*TICK))+1); w = np.exp(-.5*((k/TICK-t)/EVEN)**2); return k, w/w.sum()


def person(b):
    """The body of a measured person as one limb for each bone, and what is solid of it."""
    if "_solid" not in b.__dict__:
        names = list(b.joints); up = [int(i) for i in b.parent]; ends = {"upperarm_l": "lowerarm_l", "upperarm_r": "lowerarm_r"}
        limbs = [SimpleNamespace(name=k, kind="", joints=np.array([b.joints[k], b.joints[ends[k]]] if k in ends else [b.joints[k]], float)) for k in names]
        s = SimpleNamespace(limbs=limbs, start=np.arange(len(names)+1), up=up, grown=[0]*len(names), order=range(len(names)), named={k: i for i, k in enumerate(names)}, mover=SimpleNamespace(arms=list(ends), trunk="pelvis"))
        bone = np.argsort(-b.weights, 1)[:, :4]; b._solid = s, solid(s, b.points, b.normals, bone, np.take_along_axis(b.weights, bone, 1))
    return b._solid


def eased(b, s, q):
    """How far out from straight down each arm of a person hangs when it just clears their own sides."""
    if "_eased" not in b.__dict__:
        many = len(s.limbs); R, T = np.repeat(np.eye(3)[None], many, 0), np.zeros((many, 3)); out = {}
        for name, a in q.arms.items():
            J, arm = shoulder(s, a, R, T); side = a.side[0]; hang = Rotation.align_vectors([[0, 0, -1.]], [b.joints["hand"+name[-2:]]-J])[0].as_matrix()
            clear = [min(np.percentile(felt(q, arm @ (Rotation.from_euler("xy", [ahead, -side*x], degrees=True).as_matrix() @ hang).T+J, R, T)[0]-a.spare, 2) for ahead in (-15, 0, 15)) for x in range(0, 46, 3)]
            out[name] = np.radians(np.interp(0, np.maximum.accumulate(clear)+1e-9*np.arange(16), np.arange(0, 46, 3)))
        b._eased = out
    return b._eased


def opened(b, s, q, free, R, T):
    """The bones with each arm held out as far as this body needs it to hang, less the higher it is raised."""
    for name, a in q.arms.items():
        J, _ = shoulder(s, a, R, T); chest = R[s.up[a.limb]]; side = a.side[0]
        d = chest.T @ R[a.limb] @ (b.joints["lowerarm"+name[-2:]]-b.joints[name]); d = d/np.linalg.norm(d); low = np.clip(-d[2]/.8, 0, 1); need = eased(b, s, q)[name]
        more = need-np.arctan2(side*d[0], max(-d[2], .2)); more = .5*(more+np.hypot(more, .06))*low*low*(3-2*low)
        R, T = turned(R, T, a, J, Rotation.from_rotvec(chest @ [0, -side*more*free[name[-2:]], 0]).as_matrix())
    return R, T


def beside(b, M, T, free):
    """The bones of a measured body with each arm that has nothing to do hung beside it, not in it. `free` says how little each has to do.
    The field a figure's arms go round is fifty megabytes, too much for each of a crowd. A hanging hand only needs the skin, as its bones carry it."""
    if "_flanks" not in b.__dict__:
        names = list(b.joints); main = b.weights.argmax(1); arms = {}
        trunk = np.flatnonzero(np.isin(main, [i for i, n in enumerate(names) if n.startswith(("pelvis", "spine", "thigh", "calf"))]))
        for side in ("_l", "_r"):
            top, elbow, wrist = (names.index(n+side) for n in ("upperarm", "lowerarm", "hand")); under = [top]
            for i, up in enumerate(b.parent):
                if up in under: under.append(i)
            # The hand and the nearer half of the forearm. An elbow rests against a side.
            E, W = b.joints["lowerarm"+side], b.joints["hand"+side]; along = (b.points-E) @ (W-E)/((W-E) @ (W-E))
            pts = np.flatnonzero(np.isin(main, under[under.index(elbow):]) & ((main != elbow) | (along > .5))); arms[side] = under, wrist, pts[::max(1, len(pts)//60)]
        b._flanks = main, trunk[::max(1, len(trunk)//1500)], arms, names.index("spine_03")
    main, trunk, arms, chest = b._flanks
    # Where next to nothing of the body is there, nothing is in the way.
    if len(trunk) < 12 or not any(q > 0 for q in free.values()): return M, T
    near = .014*b.who["height"]*.01; posed = lambda v, i: np.einsum("nij,nj->ni", M[main[i]], v[i])
    skin, out_of = posed(b.points, trunk)+T[main[trunk]], posed(b.normals, trunk)
    for side, (under, wrist, pts) in arms.items():
        if free[side] <= 0 or not len(pts): continue
        top = under[0]; out = np.sign(b.joints["upperarm"+side][0])
        for _ in range(2):
            J = M[top] @ b.joints["upperarm"+side]+T[top]; x = posed(b.points, pts)+T[main[pts]]
            # How far off the skin, evened over the nearest of it so that nothing jumps as the arm goes by. The last of them counts nothing.
            d = np.sqrt(np.maximum((x*x).sum(1)[:, None]-2*x @ skin.T+(skin*skin).sum(1), 0)); i = np.argpartition(d, 11, 1)[:, :12]; d = np.take_along_axis(d, i, 1)
            last = d.max(1, keepdims=True).clip(1e-9); much = (1-(d/last)**2)**2+1e-9; off = (much*((x[:, None]-skin[i])*out_of[i]).sum(2)).sum(1)/much.sum(1)
            least = d.min(1); u = np.clip((least-.05)/.04, 0, 1); off += (least-off)*u*u*(3-2*u)
            hang = M[chest].T @ (M[wrist] @ b.joints["hand"+side]+T[wrist]-J); low = np.clip(-hang[2]/np.linalg.norm(hang)/.8, 0, 1)      # less the higher it is raised
            # The turn that the points in most need ask for. A push that starts softly and passes softly from one point to the next moves the hand without a jolt.
            short = near-off; asked = .5*(short+np.hypot(short, .02))/np.linalg.norm(x-J, axis=1); more = free[side]*low*low*(3-2*low)*(asked**8).mean()**.125
            Q = Rotation.from_rotvec(M[chest] @ [0, -out*more, 0]).as_matrix(); M, T = M.copy(), T.copy(); T[under] = (T[under]-J) @ Q.T+J; M[under] = Q @ M[under]
    return M, T


def around(b, R, T, free, key, t, at):
    """The bones of a person at second t of a recorded move, with the arms that are free taken round the body. `at` gives the
    bones at another second of it, so the arms go round as evenly as they do on a figure."""
    from .bones import Samples
    if not any(free.values()): return R, T
    s, q = person(b)
    if not q: return R, T
    weight = np.array([free[k[-2:]] for k in q.arms])[:,None]
    def sample(k): return weight*ways(s, q, *opened(b, s, q, free, *at(k/TICK)))
    ticks, share = evened(t)
    got = b.__dict__.setdefault("_ways", Samples()).read(key, t, ticks, 100, sample)
    return kept(s, q, *opened(b, s, q, free, R, T), (got, share), False)
