"""Hair that hangs from a head, as a curtain of strings round it.

There are strings all the way round the head, and each hangs from where the hair there comes free. They have weight, keep their
length, are stiff where they are held, take their neighbours along, feel the air and lie on the body. What they do in a scene is
one table: for each way round the head and each depth, how far the hair there has turned and gone from where head and chest
alone would take it. A hair looks up its place in that table by where it is at rest, so people, crowds, sculptures and figures
from pictures all read the same one. Standing still in calm air the table is empty."""
from __future__ import annotations

import numpy as np

from .cloth import Cloth, between
from .crew import once

WAYS, DOWN = 24, 14                               # strings round the head, and knots down each
RATE, LONG, LEAD, OVER = 60, 120, 120, 24         # looks a second, how many of them one stretch has, how many it begins early, and how many it takes to come over from the one before
SHORT = .07                                       # metres. What hangs less than that stays as it is
THICK = .012                                      # metres from the middle of a lock to its side
LATE = .08                                        # seconds. Some locks are where the others were that long ago
STEPS = 16
WIDTH = 18                                        # rows of four numbers, as wide as a bone: they lie behind the bones of a figure
MARK = 8888.


def smooth(a, b, x): x = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1); return x*x*(3-2*x)


def way(p, axis):
    """Which way from the head places lie, counted in strings."""
    return np.arctan2(p[..., 0]-axis[0], p[..., 1]-axis[1])*(WAYS/(2*np.pi)) % WAYS


def strung(p, begin, axis, much=1., hold=None):
    """The strings of a head from places all over its hair: `begin` is how high the hair there comes free, `much` how free it is and
    `hold` what carries it, a share for each bone. None if nothing hangs."""
    p, begin, much = np.asarray(p, float), np.broadcast_to(begin, len(p)), np.broadcast_to(much, len(p))
    some = np.flatnonzero((much > .05) & (p[:, 2] < begin)); some = some[::max(1, len(some)//200000)]
    if len(some) < 40: return
    p, begin = p[some], begin[some]; low, top = np.quantile(p[:, 2], .004), np.quantile(begin, .98)
    if top-low < SHORT: return
    step = (top-low)/(DOWN-1); a, d = way(p, axis), np.clip((top-p[:, 2])/step, 0, DOWN-1); i, j = np.floor(a).astype(int), np.minimum(d.astype(int), DOWN-2); u, v = a-i, d-j
    share, at, held = np.zeros((WAYS, DOWN)), np.zeros((WAYS, DOWN, 2)), None if hold is None else np.zeros((WAYS, DOWN, hold.shape[1])); start = np.zeros((2, WAYS))
    for x, wx in ((i, 1-u), (i+1, u)):
        np.add.at(start, (0, x % WAYS), wx*begin); np.add.at(start, (1, x % WAYS), wx)
        for y, wy in ((j, 1-v), (j+1, v)):
            w = wx*wy; np.add.at(share, (x % WAYS, y), w); np.add.at(at, (x % WAYS, y), w[:, None]*p[:, :2])
            if held is not None: np.add.at(held, (x % WAYS, y), w[:, None]*hold[some])
    # A few that strayed are no string. It hangs as far down as there is hair one below the other.
    there = share > .06*np.quantile(share[share > 0], .9); first = np.clip(np.ceil((top-start[0]/np.maximum(start[1], 1e-9))/step-.5), 0, DOWN-1).astype(int); last = first.copy(); runs = {}
    for n in range(WAYS):
        run = np.flatnonzero(there[n]); run = run[run >= first[n]]
        if len(run): cut = np.flatnonzero(np.diff(run) > 1); runs[n] = run[:cut[0]+1] if len(cut) else run; last[n] = runs[n][-1]
    alive = (last-first)*step >= SHORT-step/2
    if not alive.any(): return
    x = np.zeros((WAYS, DOWN, 3)); x[..., 2] = top-step*np.arange(DOWN); x[..., :2] = at/np.maximum(share, 1e-9)[..., None]
    for n in range(WAYS):
        if not alive[n]: continue
        for c in (0, 1): x[n, :, c] = np.interp(np.arange(DOWN), runs[n], x[n, runs[n], c])
        # A string is as smooth as the lock it stands for.
        for _ in range(2): x[n, first[n]+1:last[n], :2] = .5*x[n, first[n]+1:last[n], :2]+.25*(x[n, first[n]:last[n]-1, :2]+x[n, first[n]+2:last[n]+1, :2])
    some_hair = start[1] > .02*start[1].max(); far = np.abs((np.arange(WAYS)[:, None]-np.flatnonzero(alive)+WAYS//2) % WAYS-WAYS//2)
    # Between two strings hair goes with both. Where only short hair is, it stays, and where none is, the next string says how the edge of the curtain moves.
    source = np.where(alive, np.arange(WAYS), np.where(some_hair & (far.min(1) > 0), -1, np.flatnonzero(alive)[far.argmin(1)]))
    if held is None: hold = np.ones((WAYS, DOWN, 1))
    else:
        hold = held/np.maximum(held.sum(2, keepdims=True), 1e-9)
        for n in np.flatnonzero(alive): run = runs[n]; hold[n] = np.stack([np.interp(np.arange(DOWN), run, hold[n, run, b]) for b in range(hold.shape[2])], 1)
    return dict(axis=np.asarray(axis, float)[:2], top=float(top), step=float(step), rest=x, first=first, last=last, alive=alive, source=source, hold=hold)


def rounds(a, b, wide, deep, bone):
    """Capsules that fill a limb which is broader than deep: its two ends, and how far it reaches there to the side and to the front."""
    out = []
    many = 1 if np.max(np.divide(wide, deep)) < 1.15 else 5
    for u in np.linspace(-1, 1, many) if many > 1 else (0.,):
        ends = []
        for p, w, d in zip((a, b), wide, deep):
            far = max(w*w-d*d, 0)/w*u; ends += [p[0]+far, p[1], p[2], d*np.sqrt(max(1-far*far/max(w*w-d*d, 1e-12), 0)) if w > d*1.01 else min(w, d)]
        out.append(ends)
    return np.array(out, float), np.full(len(out), bone)


def fitted(c, bodies):
    """Hair is thick, and a string runs down its middle, so it stays that far off the body. Where it lies closer at rest, each piece of
    the body gives way a little."""
    b = bodies.copy(); x = np.concatenate([c["rest"][n, c["first"][n]:c["last"][n]+1] for n in np.flatnonzero(c["alive"])]) 
    for k in range(len(b)):
        a, e = b[k, :3], b[k, 4:7]-b[k, :3]; u = np.clip(((x-a) @ e)/max(e @ e, 1e-12), 0, 1); room = (np.linalg.norm(x-a-u[:, None]*e, axis=1)-(b[k, 3]*(1-u)+b[k, 7]*u)).min()
        b[k, [3, 7]] = np.maximum(b[k, [3, 7]]+np.clip(room-.002, -.03, THICK), .01)
    return b


def cloth(c, x):
    """The strings as threads: those beside each other pull a little, and each is stiff at its root."""
    n = WAYS*DOWN; at = np.arange(n).reshape(WAYS, DOWN); free = np.zeros((WAYS, DOWN), bool)
    for w in np.flatnonzero(c["alive"]): free[w, c["first"][w]+1:c["last"][w]+1] = True
    depth = np.clip((np.arange(DOWN)-c["first"][:, None])*c["step"], 0, None); links, give = [], []
    for w in np.flatnonzero(c["alive"]):
        i = np.arange(c["first"][w], c["last"][w]); links.append(np.c_[at[w, i], at[w, i+1]]); give.append(np.zeros(len(i)))
        i = i[:-1]; links.append(np.c_[at[w, i], at[w, i+2]]); give.append(1/(20+900*np.exp(-depth[w, i+1]/.035)))
    for w in range(WAYS):
        i = np.flatnonzero(free[w] & free[(w+1) % WAYS]); links.append(np.c_[at[w, i], at[(w+1) % WAYS, i]]); give.append(np.full(len(i), 1/60.))
    s = Cloth(c["rest"].reshape(-1, 3), np.concatenate(links), freedom=free.ravel(), give=np.concatenate(give), hold=.5*free.ravel(), damping=.05, grip=.02)
    s.p[:] = x; return s


def stirred(x, t, wind):
    """Wind comes in gusts, and not the same everywhere."""
    speed = np.linalg.norm(wind)
    if speed < 1e-3: return np.broadcast_to(wind, x.shape)
    q = x-.6*wind*t; a = np.array([1.7, 2.3, 1.9])*t*(1+.12*speed); X, Y, Z = q.T
    waves = np.stack((np.sin(a[0]+3.1*Y+2*Z)+.6*np.sin(2.1*a[1]+5*X), np.sin(a[1]+2.7*Z+3*X)+.6*np.sin(1.7*a[2]+5*Y), .5*np.sin(a[2]+2.9*X+3*Y)), 1)/1.6
    return wind*(1+.4*waves[:, 1:2])+.28*speed*waves


def ticked(s, x, bodies, wind, push, t, go):
    """One look further. The air carries hair along, more the faster it blows, and hair rubs against hair."""
    free = s.freedom > 0; v = s.v[free]; off = stirred(s.p[free], t, wind)-v; speed = np.linalg.norm(off, axis=1, keepdims=True)
    v = v+off*(1-np.exp(-(.35+.2*speed)/RATE)); v += (go[free]-v)*(1-np.exp(-.9/RATE)); s.v[free] = v+push[free]/RATE
    s.step(t, 1/RATE, pins=x, bodies=bodies, steps=STEPS)


def settled(rest, first, last, alive, step, bodies):
    """The push that every knot needs to hang at rest as it was combed, and how it hangs then."""
    c = dict(rest=rest, first=first, last=last, alive=alive, step=step); x = rest.reshape(-1, 3).astype("f4"); s = cloth(c, x); b = bodies.astype("f4"); push, none = np.zeros_like(x), np.zeros(3)
    for r in range(60):
        for _ in range(6): ticked(s, x, b, none, push, 0., np.zeros_like(x)); s.v *= .8
        # Only aside: a string that is held up as well weighs nothing and falls over at the first touch.
        push += 8*(x-s.p)*np.float32([1, 1, 0]); size = np.linalg.norm(push, axis=1, keepdims=True); push *= np.minimum(1, 4/np.maximum(size, 1e-9))
    for _ in range(60): ticked(s, x, b, none, push, 0., np.zeros_like(x)); s.v *= .9
    return push.reshape(rest.shape), s.p.reshape(rest.shape).copy()


def ready(c, bodies, bone):
    """The curtain with the body it may lie on: capsules at rest and the bone that carries each."""
    b = fitted(c, bodies); push, hang = once(settled, c["rest"], c["first"], c["last"], c["alive"], c["step"], b)
    return dict(c, bodies=b, bone=np.asarray(bone, int), push=push, hang=hang.astype(float))


def carried(c, x, M, turn=False):
    """Where bones alone take the knots, or only which way with `turn`. M is a place and a turn for each bone, (..., bones, 3, 4)."""
    out = np.einsum("wdb,...bij,wdj->...wdi", c["hold"], M[..., :3], x)
    return out if turn else out+np.einsum("wdb,...bi->...wdi", c["hold"], M[..., 3])


def placed(b, bone, M):
    out = np.empty((len(M), len(b), 8)); out[..., [3, 7]] = b[:, [3, 7]]
    for k in (0, 4): out[..., k:k+3] = np.einsum("fnij,nj->fni", M[:, bone][..., :3], b[:, k:k+3])+M[:, bone][..., 3]
    return out


def before(M, many):
    """Whoever moves when a scene begins was already on his way: as many looks before the first, at the pace and the turn he has there."""
    a, b = M[0, 0], M[2, 0]; turn = b[:, :3] @ a[:, :3].T; yaw = np.arctan2(turn[1, 0]-turn[0, 1], turn[0, 0]+turn[1, 1])/2; go = (b[:, 3]-a[:, 3])*[.5, .5, 0]
    if np.linalg.norm(go)*RATE > 40 or abs(yaw)*RATE > 40: yaw, go = 0., go*0
    k = -np.arange(many, 0, -1); c, s, o = np.cos(k*yaw), np.sin(k*yaw), k*0; R = np.moveaxis(np.array([[c, -s, o], [s, c, o], [o, o, o+1]]), 2, 0)
    out = R[:, None] @ M[:1]; out[..., 3] += (a[:, 3]-R @ a[:, 3]+k[:, None]*go)[:, None]; return out


def jumps(M, rate):
    """Where a script puts somebody elsewhere from one look to the next. Hair comes along then and is not thrown."""
    from .cast.drape import cuts_at
    return cuts_at(M[:, 0, :, 3], M[:, 0, :, :3], np.full(len(M)-1, 1/rate))


def doubled(M):
    """Twice as many looks, each new one on a smooth way between two."""
    cut = np.zeros(len(M)-1, bool); cut[[i for i in jumps(M, RATE/2)]] = True
    a, b = np.concatenate((2*M[:1]-M[1:2], M[:-2])), np.concatenate((M[2:], 2*M[-1:]-M[-2:-1])); before, after = np.r_[False, cut[:-1]], np.r_[cut[1:], False]
    a[before], b[after] = (2*M[:-1]-M[1:])[before], (2*M[1:]-M[:-1])[after]; mid = (9*(M[:-1]+M[1:])-a-b)/16; mid[cut] = M[:-1][cut]
    U, _, V = np.linalg.svd(mid[..., :3]); mid[..., :3] = U @ V; out = np.empty((2*len(M)-1, *M.shape[1:])); out[::2], out[1::2] = M, mid; return out


def stretch(c, M, N, wind, first):
    """The strings at every look of a stretch, in metres of the scene. M is where the bones are that hold the hair, N those of the body, wind the air at each."""
    at = M[0, 0, :, 3].copy(); M, N = M.copy(), N.copy(); M[..., 3] -= at; N[..., 3] -= at
    x, push, bodies = carried(c, c["hang"], M).reshape(len(M), -1, 3).astype("f4"), carried(c, c["push"], M, True).reshape(len(M), -1, 3).astype("f4"), placed(c["bodies"], c["bone"], N).astype("f4")
    cut = jumps(M, RATE); s = cloth(c, x[0]); s.pins, s.bodies = x[0], bodies[0]; out = np.empty_like(x); out[0] = x[0]; s.v[:] = (x[1]-x[0])*RATE*(0 not in cut)
    for i in range(1, len(x)):
        if i-1 in cut:
            R, r = cut[i-1]; s.p[:], s.v[:], s.pins, s.bodies = s.p @ R.T+r, s.v @ R.T, x[i], bodies[i]; ticked(s, x[i], bodies[i], wind[i], push[i], (first+i)/RATE, s.v); out[i] = s.p; continue
        ticked(s, x[i], bodies[i], wind[i], push[i], (first+i)/RATE, (x[i]-x[i-1])*RATE); out[i] = s.p
    return out.reshape(len(x), WAYS, DOWN, 3)+at


def flown(c, k, sample):
    """One stretch, as the hair lies seen from the head. sample(looks) gives M, N and the wind at those looks, all from 0 up."""
    first = k*LONG-LEAD; looks = np.arange(max(0, first), (k+1)*LONG+OVER+2); M, N, wind = sample(looks)
    if first < 0: both = before(np.concatenate((M, N), 1), -first); M, N, wind = np.concatenate((both[:, :M.shape[1]], M)), np.concatenate((both[:, M.shape[1]:], N)), np.concatenate((np.repeat(wind[:1], -first, 0), wind))
    x = stretch(c, M, N, wind, first)[LEAD-3:]; H = M[LEAD-3:, 0]
    return np.einsum("fji,fwdj->fwdi", H[..., :3], x-H[:, None, None, :, 3]).astype("f4")


def hangs(t, run):
    """The strings at a time, seen from the head. run(k) gives a stretch. Each comes over from the one before, so any of them can be made without the rest."""
    at = max(t, 0)*RATE; k = int(at//LONG); look = lambda k: between(run(k), at-k*LONG+3).astype(float); x = look(k); u = (at-k*LONG)/OVER
    return x if not k or u >= 1 else x+(look(k-1)-x)*(1-float(smooth(0, 1, u)))


def table(c, x, base):
    """How far each knot at x has gone from `base`, as a turn and a shift that also hold for the hair round it."""
    out = np.zeros((WAYS, DOWN, 3, 4)); g = [np.gradient(p, axis=1) for p in (base, x)]
    for w in np.flatnonzero(c["alive"]):
        a, e = c["first"][w], c["last"][w]; i = np.arange(a, e+1); d = [np.gradient(p[w, i], axis=0) for p in (base, x)]; u, v = (q/np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9) for q in d)
        # The least turn that takes one way to the other.
        m, cos = np.cross(u, v), (u*v).sum(1); K = np.zeros((len(i), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -m[:, 2], m[:, 1], -m[:, 0]; K -= K.transpose(0, 2, 1); A = K+K @ K/np.maximum(1+cos, .05)[:, None, None]
        out[w, i, :, :3] = A; out[w, i, :, 3] = x[w, i]-base[w, i]-np.einsum("nij,nj->ni", A, base[w, i]); out[w, e+1:] = out[w, e]
        out[w, :a+1] = 0
    s = c["source"]; return np.where((s < 0)[:, None, None, None], 0, out[s])


def told(c, x, was, base):
    """The curtain as the GPU reads it: with the strings at x, some locks still where they `was`, and `base` where head and chest alone take them."""
    out = packed(c, table(c, x, base), table(c, was, base)); both = np.stack((x, was))[:, c["alive"]].reshape(-1, 3); out[0, 2, :3], out[0, 3, :3] = both.min(0), both.max(0); return out


def packed(c, now, ago):
    """Both tables as the GPU reads them, coreFlow in Core.metal: five knots in the width of a bone, whose last row stays empty."""
    cells = np.concatenate((now, ago)).reshape(-1, 12); rows = -(-len(cells)//5); out = np.zeros((rows+1, WIDTH, 4), "f4"); full = np.zeros((rows*5, 12), "f4"); full[:len(cells)] = cells
    out[1:, :15] = full.reshape(rows, 15, 4); out[0, 0] = *c["axis"], c["top"], 1/c["step"]; out[0, 1] = MARK, WAYS, DOWN, rows+1; return out


def moved(rows, rest, own, much, at, n=None):
    """coreFlow in Core.metal: where hair at `rest` goes that head and chest took to `at`, and which way it looks."""
    x0, y0, top, scale = rows[0, 0]; ways, down = rows[0, 1, 1:3].astype(int); cells = rows[1:, :15].reshape(-1, 3, 4)
    a = np.arctan2(rest[:, 0]-x0, rest[:, 1]-y0)*np.float32(ways/(2*np.pi)); d = (top-rest[:, 2])*scale; M = 0; own, much = (np.broadcast_to(np.asarray(v, "f4"), len(rest)) for v in (own, much))
    near = [np.rint(v).astype(int) for v in (a, d)]; share = [np.stack((.5*(.5-f)**2, .75-f*f, .5*(.5+f)**2)) for f in (v-i for v, i in zip((a, d), near))]
    for i in range(3):
        for j in range(3):
            cell = (near[0]+i-1) % ways*down+np.clip(near[1]+j-1, 0, down-1); w = share[0][i]*share[1][j]*much
            M = M+(w*(1-own))[:, None, None]*cells[cell]+(w*own)[:, None, None]*cells[cell+ways*down]
    out = (at+np.einsum("nij,nj->ni", M[:, :, :3], at)+M[:, :, 3]).astype("f4")
    return out if n is None else (out, n+np.einsum("nij,nj->ni", M[:, :, :3], n).astype("f4"))


def strayed(rows):
    """The corners of a box round all the hair the curtain has taken along."""
    lo, hi = rows[0, 2, :3]-.12, rows[0, 3, :3]+.12; return np.where(np.arange(8)[:, None] & [1, 2, 4], lo, hi)
