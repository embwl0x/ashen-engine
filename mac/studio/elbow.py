"""The shape of a bent elbow.

Skin that turns with two bones goes round the outside of a joint in a ball, and in the crook it cuts into itself along
one straight line. A bent arm is two limbs whose outer edges run straight until they meet at the end of a bone. That
end stands out further than the arm is thick, so it pushes out the back of both. Where they press together there is a
soft fold that ends on either side of the arm. This is worked out for a few bends, and a pose takes what lies between."""
from copy import copy

import numpy as np
from scipy.ndimage import gaussian_filter

from .bones import hinge_lines, hinge_span, pointed
from .moves import Mover, across
from .muscles import CHANGE

BENDS = np.radians([0, 35, 65, 92, 118, 145])
WAYS = np.radians([-90, -45, 0, 45, 90])          # round the arm, from the way it already bends at rest. Nothing at either end
BACK, FORE, REACH = .08, -.11, 2.1                # how much the end of the bone pushes out the back of the upper arm and the forearm, in halves of the arm's thickness, and how far that goes
LEAN, NEAR = .09, 1.0                             # how far that end lies over on the forearm's side, whose bone it is, and how far from it an edge still leans that way
CORNER, TIP, TAPER, WITHIN = .85, .925, 1.35, .15 # how softly the end of the bone goes over into the arm, how far out it lies, how much more pointed than round it is across the arm, and how far it lies towards the body's side of it
FOLD, DEEP, FLANK = .42, .35, 1.6                 # how soft the crook is, and how deep a place may lie in it and still come up: in the middle of it and on the sides of the arm, where a fold ends
EVEN, CLOTHED = .8, (1.8, 1.3)                    # how far what was found is evened, along the arm and round it, in places. A sculpture's
                                                   # skin and clothes show every step of it, so there it is evened more
FAR = 10                                           # with clothes the arm is thicker than its bone, so what an elbow moves reaches this many of the bone's radii
AROUND, ALONG = 48, 63                            # places round the arm and along it at which all this is worked out


def smooth(a, b, x):
    x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)


def most(a, b, k):
    """The greater of two, going over from one to the other within k."""
    return np.maximum(a, b)+.25*k*np.maximum(1-np.abs(a-b)/k, 0)**2


def turning(a, b):
    """The shortest turn from one direction to another."""
    v, c = np.cross(a, b), a @ b; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3)+K+K @ K/(1+c)


def filled(values, much, soft):
    """What was measured in some cells, for all of them. The second side goes round."""
    pad = values.shape[1]//2; wrap = lambda q: np.concatenate((q[:, -pad:], q, q[:, :pad]), 1); v, w = wrap(values*much), wrap(much.astype(float)); out = np.zeros_like(v); done = np.zeros_like(v)
    for k in (1, 2, 4, 9):
        a, b = gaussian_filter(v, (soft[0]*k, soft[1]*k), mode="nearest"), gaussian_filter(w, (soft[0]*k, soft[1]*k), mode="nearest"); take = np.clip(b*20, 0, 1)*(1-done); out += take*a/np.maximum(b, 1e-9); done += take
    return (out/np.maximum(done, 1e-9))[:, pad:-pad]


class Tube:
    """How thick a limb is along itself and round itself. `x` runs along `axis` from the elbow, and past the elbow it stays as it is there."""

    def __init__(self, axis, inside, q, long, sign):
        self.axis, self.inside, self.side, self.long, self.sign = axis, inside, np.cross(axis, inside), long, sign; x, r, a = self.seen(q, axis, inside, self.side); m = (x*sign > -.1*long) & (x*sign < long)
        i = np.clip((x[m]*sign/long*24).astype(int), 0, 23); j = (a[m]/(2*np.pi)*32).astype(int) % 32; order = np.lexsort((r[m], i*32+j)); cell = (i*32+j)[order]; first = np.searchsorted(cell, np.arange(768)); many = np.bincount(cell, minlength=768)
        self.map = filled(np.where(many > 0, r[m][order][np.minimum(first+(.85*many).astype(int), len(cell)-1)], 0).reshape(24, 32), np.minimum(many, 8).reshape(24, 32), (1.2, 1.2))

    def seen(self, q, axis, inside, side):
        y, z = q @ inside, q @ side; return q @ axis, np.hypot(y, z), np.arctan2(z, y) % (2*np.pi)

    def thick(self, x, a):
        i = np.clip(x*self.sign/self.long*24-.5, 0, 22.999); j = a/(2*np.pi)*32-.5; i0, j0 = i.astype(int), np.floor(j).astype(int); u, v = i-i0, j-j0; M = self.map
        return (1-u)*((1-v)*M[i0, j0 % 32]+v*M[i0, (j0+1) % 32])+u*((1-v)*M[i0+1, j0 % 32]+v*M[i0+1, (j0+1) % 32])


def worn(s, parts):
    """The elbows of a sculpture of skeleton `s`. All that lies on an arm bends with its skin as one arm, so nothing comes through
    what is over it. `parts` gives for every part its points, what holds them and whether it has a shape of its own, which tells how
    thick the arm is. For every part: which of its points an elbow moves, the middles they turn about, and its `Elbows`, or None."""
    move = Mover(s); arms = []
    for i, _ in hinge_lines(s, move):
        l = s.limbs[i]
        if l.name in move.arms and hinge_span(l.joints, 1, 1): arms.append((l.joints[1], l.radii[1], [*range(s.start[i], s.start[i+1]), *(s.start[k] for k, q in enumerate(s.limbs) if q.kind == "ulna" and q.on == l.name)]))
    picked = []
    for p, bind, solid in parts:                                 # one at a time, so that only the arms of each stay
        take = np.zeros(len(p), bool)
        for joint, r, own in arms:
            near = np.flatnonzero(np.linalg.norm(p-joint, axis=1) < FAR*r); take[near[(bind["weight"][near]*np.isin(bind["bone"][near], own)).sum(1) > .5*65535]] = True
        ids = np.flatnonzero(take); picked.append((ids, p[ids], bind[ids].copy(), solid))
    ends = np.cumsum([0]+[len(q[0]) for q in picked]); found = [None]*len(picked)
    if not ends[-1]: return found
    p, bind = (np.concatenate([q[k] for q in picked]) for k in (1, 2)); shape = np.concatenate([np.full(len(q[0]), q[3]) for q in picked])
    bind = pointed(s, p, bind, np.ones(len(p), bool), shape); elbows = Elbows(s, p, bind, np.ones(len(p), bool), 0, shape, True)
    if not elbows.arms: return found
    for k, (ids, *_) in enumerate(picked):
        if not len(ids): continue
        at = np.full(ends[-1], -1); at[ends[k]:ends[k+1]] = ids; found[k] = ids, bind["middle"][ends[k]:ends[k+1]].copy(), elbows.part(at)
    return found


class Elbows:
    """What every elbow of a figure moves, as rows for `coreAct`, from row `first` on."""

    def __init__(self, s, p, bind, skin, first=0, shape=None, fade=False):
        self.arms, rows = [], []; move = Mover(s)      # `shape` says which of the points tell how thick an arm is, where some only lie on it.
        # With `fade`, what goes only partly with an arm moves partly: cloth over a shoulder would tear where the arm's share ends.
        for i, _ in hinge_lines(s, move):
            l = s.limbs[i]; j = l.joints
            if l.name not in move.arms or not (span := hinge_span(j, 1, 1)): continue
            along, turn, _ = span; inside = across(along, turn if np.linalg.norm(turn) > .1 else move.ahead, [0, 0, 1], move.side); side = np.cross(along, inside); a = s.start[i]
            own = [*range(a, s.start[i+1]), *(s.start[k] for k, q in enumerate(s.limbs) if q.kind == "ulna" and q.on == l.name)]
            at = np.flatnonzero(skin & (np.linalg.norm(p-j[1], axis=1) < (FAR if fade else 6)*l.radii[1])); w = bind["weight"][at]/65535.; mine = (w*np.isin(bind["bone"][at], own)).sum(1); on = mine > (.5 if fade else .9); at, w, mine = at[on], w[on], mine[on]
            sh = (np.ones(len(at), bool) if shape is None else shape[at]) & (mine > .9)
            if sh.sum() < 200: continue
            q = (p[at]-j[1]).astype(float); up, low = (j[1]-j[0])/np.linalg.norm(j[1]-j[0]), (j[2]-j[1])/np.linalg.norm(j[2]-j[1]); t = 1-(w*(bind["bone"][at] == a)).sum(1); seat = bind["middle"][at]-j[1]
            x, y, z = q @ along, q @ inside, q @ side; ring = (np.abs(x) < .3*l.radii[1]) & sh
            if ring.sum() < 30: continue
            pair = [q.joints[0] @ move.side for q in s.limbs if q.name in move.arms]; hand = np.sign(j[0] @ move.side-(np.mean(pair) if len(pair) > 1 else s.limbs[0].joints[-1] @ move.side))
            r = (np.percentile(y[ring], 98)-np.percentile(y[ring], 2))/2; far = 4.6*r; near = (np.abs(x) < far) & sh
            # The arm as a smooth tube: what each place on it holds to, and which way it goes in a bend.
            tubes = [Tube(d, across(d, inside), q[sh], 5*r, g) for d, g in ((up, -1), (low, 1))]; turn_ = np.arctan2(z, y) % (2*np.pi); u = np.clip((x[near]/far*.5+.5)*(ALONG-1)+.5, 0, ALONG-1).astype(int); v = (turn_[near]/(2*np.pi)*AROUND+.5).astype(int) % AROUND; cell = u*AROUND+v; many = np.bincount(cell, minlength=ALONG*AROUND).reshape(ALONG, AROUND)
            mean = lambda f: filled(np.bincount(cell, f[near], ALONG*AROUND).reshape(ALONG, AROUND)/np.maximum(many, 1), np.minimum(many, 4), (.7, .7)); T = mean(t).ravel(); C = np.stack([mean(seat[:, k]).ravel() for k in range(3)], 1)
            X, A = (g.ravel() for g in np.meshgrid(np.linspace(-far, far, ALONG), np.arange(AROUND)*2*np.pi/AROUND, indexing="ij")); way_ = np.cos(A)[:, None]*inside+np.sin(A)[:, None]*side; thick = np.where(X < 0, *(tube.thick(*(lambda g: (g[0], g[2]))(tube.seen(X[:, None]*along+r*way_, tube.axis, tube.inside, tube.side))) for tube in tubes)); P = X[:, None]*along+thick[:, None]*way_
            gu, gv = (x/far*.5+.5)*(ALONG-1), turn_/(2*np.pi)*AROUND; keep = smooth(far, .6*far, np.abs(x))*(smooth(.5, .98, mine) if fade else 1); at, gu, gv, keep = (f[keep > 0] for f in (at, gu, gv, keep)); u0, v0 = np.minimum(gu.astype(int), ALONG-2), np.floor(gv).astype(int); fu, fv = gu-u0, gv-v0; made = {}
            lies = lambda D: sum((wu*wv)[:, None]*D[(u0+du)*AROUND+(v0+dv) % AROUND] for du, wu in ((0, 1-fu), (1, fu)) for dv, wv in ((0, 1-fv), (1, fv)))
            for m, way in enumerate(WAYS[1:-1], 1):
                ahead = np.cos(way)*across(up, inside)+np.sin(way)*across(up, side)
                for n, bend in enumerate(BENDS[1:], 1):
                    D = shaped(P, T, C, tubes, r, up, low, np.cos(bend)*up+np.sin(bend)*across(up, ahead), bend, hand, CLOTHED if fade else EVEN); move_ = lies(D)*keep[:, None]; some = np.abs(move_).max(1) > 2e-4*r
                    row = np.zeros(some.sum(), CHANGE); row["at"], row["p"] = at[some], move_[some]; rows.append(row); made[m, n] = first, len(row); first += len(row)
            self.arms.append((a, up, low, across(up, inside), across(up, side), made))
        self.rows = np.concatenate(rows) if rows else np.zeros(0, CHANGE)

    def part(self, at):
        """The same elbows for some of the points alone: `at` says which of those given these are now, in order, -1 for none."""
        out = copy(self); out.arms, rows, first = [], [], 0
        for a, up, low, inside, side, made in self.arms:
            own = {}
            for k, (start, count) in made.items():
                q = self.rows[start:start+count]; to = at[q["at"]]; q = q[to >= 0].copy(); q["at"] = to[to >= 0]; rows.append(q); own[k] = first, len(q); first += len(q)
            if any(count for _, count in own.values()): out.arms.append((a, up, low, inside, side, own))
        out.rows = np.concatenate(rows) if rows else np.zeros(0, CHANGE); return out

    def now(self, R):
        """Which rows count in a pose, and how much."""
        for a, up, low, inside, side, made in self.arms:
            d = R[a].T @ R[a+1] @ low; bend = np.arccos(np.clip(d @ up, -1, 1)); way = np.arctan2(d @ side, d @ inside)
            n, m = (np.clip(np.interp(v, k, np.arange(len(k))), 0, len(k)-1) for v, k in ((bend, BENDS), (way, WAYS)))
            for (x, y), rows in made.items():
                much = max(0, 1-abs(m-x))*max(0, 1-abs(n-y))
                if much > 1e-3 and rows[1]: yield (*rows, float(much))


def shaped(P, T, C, tubes, r, up, low, to, bend, hand=1., even=EVEN):
    """How far every place P of an arm moves at rest so that it lies right once the forearm points along `to`. T says how much of it goes with the forearm, and C about what."""
    R = turning(low, to); c = .5*np.arccos(np.clip((np.trace(R)-1)/2, -1, 1)); axis = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]]); axis /= max(np.linalg.norm(axis), 1e-9)
    h = np.arctan2(T*np.sin(c), 1-T+T*np.cos(c)); spin = lambda v, a: v*np.cos(a)[:, None]+np.cross(axis, v)*np.sin(a)[:, None]+axis*((v @ axis)*(1-np.cos(a)))[:, None]      # as the bones turn it
    q = (1-T)[:, None]*C+T[:, None]*(C @ R.T)+spin(P-C, 2*h); was = q.copy()
    U, F = tubes; fin, fside = R @ F.inside, R @ F.side; much = float(smooth(np.radians(12), np.radians(85), bend)); inner_u, inner_f = across(up, to), across(to, -up); over = np.cross(up, inner_u)
    push = lambda tube, x: r*much*((BACK if tube is U else FORE)*np.exp(-np.maximum(x*tube.sign/r-REACH, 0)**2)+tube.sign*LEAN*np.exp(-(np.maximum(x*tube.sign, 0)/(NEAR*r))**2))
    angle = lambda tube, v, a, b: np.arctan2(v @ b, v @ a) % (2*np.pi); edge = lambda tube, v, a, b: tube.thick(np.zeros(1), np.array([angle(tube, v, a, b)]))[0]
    ends = [(edge(U, -inner_u, U.inside, U.side)+push(U, 0.), .5*(edge(U, over, U.inside, U.side)+edge(U, -over, U.inside, U.side))), (edge(F, -inner_f, fin, fside)+push(F, 0.), .5*(edge(F, over, fin, fside)+edge(F, -over, fin, fside)))]
    k, soft = CORNER*r*much+1e-6, FOLD*r*much+1e-6; out = -(inner_u+inner_f); out /= np.linalg.norm(out); half = np.cos(bend/2); (ou, wide), (of, _) = ends; mid = .5*(edge(U, over, U.inside, U.side)-edge(U, -over, U.inside, U.side))-hand*WITHIN*wide; flat = .5*(ou+of); tip = np.clip(TIP*flat, 0, .97*flat/half); ball = np.clip((flat-tip*half)/max(1-half, 1e-3), .3*r, .98*flat); at = (flat-ball)/half
    def lies(q):
        z = q @ over-mid; s = np.maximum(1-(z/wide)**2, 0)**(.5+TAPER); one = []
        for tube, d, a, b, inner in ((U, up, U.inside, U.side, inner_u), (F, to, fin, fside, inner_f)):
            x, rad, ang = tube.seen(q, d, a, b); y = q @ inner; outer = smooth(.5, -.6, y/np.maximum(rad, 1e-6)); one.append(rad-tube.thick(x, ang)-outer*push(tube, x))
        fu, ff = -(q @ inner_u)-ou*s, -(q @ inner_f)-of*s; e = q-at*s[:, None]*out; beyond = (e @ up > 0) & (e @ to < 0); round_ = np.where(beyond, np.hypot(e @ up, e @ inner_u)-ball*s, -9*r)
        a, b = most(one[0], np.maximum(ff, round_), k), most(one[1], np.maximum(fu, round_), k); return -most(-a, -b, soft)
    own = sum(much_*(rad-tube.thick(x_, ang)) for tube, much_ in ((U, 1-T), (F, T)) for x_, rad, ang in [tube.seen(P, tube.axis, tube.inside, tube.side)])
    deep = r*(DEEP+(FLANK-DEEP)*smooth(.3, .8, np.abs(q @ over)/(wide)))+9*r*smooth(-.1, .3, q @ out/r); free = smooth(-deep, -.4*deep, lies(q)-own)      # what lies deep in the crook stays there
    for _ in range(7):
        f = lies(q)-own; g = np.stack([lies(q+e)-own-f for e in np.eye(3)*1e-3*r], 1)/(1e-3*r); q = q-(np.clip(f, -.3*r, .3*r)/np.maximum((g*g).sum(1), .25))[:, None]*g
    D = (q-was)*(free*much)[:, None]; D = spin(D, -2*h); grid = D.reshape(ALONG, AROUND, 3); wrap = np.concatenate((grid[:, -6:], grid, grid[:, :6]), 1); return np.stack([gaussian_filter(wrap[..., k], even, mode="nearest") for k in range(3)], -1)[:, 6:-6].reshape(-1, 3)
