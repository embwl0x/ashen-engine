"""What hangs round the legs of a figure, a coat or a skirt, as cloth.

The piece itself says what it is: knots are spread over it along its own surface, so a slit stays a slit, and each is tied to the
ones beside it. Its top edge is held by the hips. Legs push it and never carry it. One run of the cloth serves every moment of a
scene, and each knot moves the points round it as a bone does."""
from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .bones import told
from .cloth import Cloth, between
from .crew import hands, once

KNOTS, RATE, BEFORE = 2400, 60, 150              # knots at most, looks a second, and how many of them it gets to settle before a scene
HEAVY, LIGHT = 2.5, .3                           # kilograms a square metre, a coat that is lined and the cloth of a gown
SOFT, FIRM, CALM = .05, 1e-4, 5.                 # how gently it is drawn to the way it hung in the pictures, how firmly right where it is held, and how soon a swing dies down
FREE, LOOSE = .22, .9                             # the same for a gown, which swings as far as it likes
DARK, SKY = 2.2, .35                              # how much darker it is down in a fold, and lighter where it looks up
DEEP = .034                                       # metres its folds go in and out at the hem


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def spread(web, s, top, most, gap):
    """Places all over a piece, each as far from the others as it gets, first along the edge that is held. Far apart is meant along the cloth."""
    cell, own = np.unique(np.floor(s/(.3*gap)).astype(int), axis=0, return_inverse=True); own = own.ravel(); m = len(cell); one = np.full(m, -1); one[own[::-1]] = np.arange(len(s))[::-1]; edge = np.zeros(m, bool); edge[own[top]] = True; i = np.flatnonzero(top); one[own[i]] = i
    a, b = web.nonzero(); a, b = own[a], own[b]; k = np.flatnonzero(a < b); pair = np.unique(a[k].astype(np.int64)*m+b[k]); a, b = pair//m, pair%m; q = s[one]; long = np.linalg.norm(q[a]-q[b], axis=1)+1e-9; small = csr_matrix((np.r_[long, long], (np.r_[a, b], np.r_[b, a])), (m, m)); knots, far = [], np.full(m, np.inf)
    for some, apart in ((np.flatnonzero(edge), gap), (np.arange(m), .7*gap)):
        while len(knots) < most:
            i = some[np.argmax(np.where(np.isfinite(far[some]), far[some], 1e3))] if knots else some[0]
            if far[i] < apart: break
            knots.append(i); far = np.minimum(far, dijkstra(small, False, i, limit=np.inf if len(knots) < 2 else float(np.nanmax(np.where(np.isfinite(far), far, 0)))+1e-6))
    return one[np.array(knots)]


def folds(x, s, tone, axis, gap):
    """Where a gown lies in folds: how far out or in each knot stands, from -1 down in a fold to 1 on its crest, and how deep they are. Pictures show it. Light runs down a crest and a fold is dark, and what is drawn on the cloth is far finer. A tight skirt has none."""
    W, H = 360, 90; low, high = s[:, 2].min(), s[:, 2].max(); at = lambda q: (np.arctan2(q[:, 0]-axis[0], axis[1]-q[:, 1])/(2*np.pi)*W+W/2, (high-q[:, 2])/(high-low)*(H-1)); u, v = at(s); i, j = u.astype(int) % W, v.round().astype(int).clip(0, H-1); sum_, many = np.zeros((H, W)), np.zeros((H, W)); np.add.at(sum_, (j, i), np.log(tone+.02)); np.add.at(many, (j, i), 1)
    soft = lambda a, *how: gaussian_filter(a, how, mode=("nearest", "wrap")); whole = soft(many, 1, 1)+1e-3; flat = soft(sum_, 1, 1)/whole; around_ = 2*np.pi*np.median(np.linalg.norm(s[s[:, 2] < low+.1*(high-low)][:, :2]-axis, axis=1)); one = .011/around_*W      # as wide on the cloth however wide the hem is
    band = soft(flat, 7, 1.1*one)-soft(flat, 7, 5*one); told = float(band[H//3:].std()); band = band/np.maximum(np.sqrt(soft(band*band, 14, 12*one)), .5*told+1e-6); u, v = at(x)
    return np.clip(map_coordinates(band, [v, u], order=1, mode="nearest"), -1.5, 1.5)/1.25, float(smooth(.02, .07, told))


def made(p, n, f, mine, weights, legs, start, height, most=KNOTS, tone=None):
    """The knots, ties and legs of what hangs. `mine` are its points, `weights` tells which bones hold a place on the hips, `legs` are the limbs under it with the points of each, `tone` how light each point is."""
    at = np.flatnonzero(mine); q, m = p[at], n[at]; name = np.full(len(p), -1); name[at] = np.arange(len(at)); tri = name[f[mine[f].all(1)]]
    axis = np.mean([l.joints[0][:2] for l, _ in legs], 0); outer = ((q[:, :2]-axis)*m[:, :2]).sum(1) > 0; edge = np.unique(np.sort(np.concatenate((tri[:, :2], tri[:, 1:], tri[:, ::2])), 1), axis=0)
    e = edge[outer[edge].all(1)]; long = np.linalg.norm(q[e[:, 0]]-q[e[:, 1]], axis=1); web = csr_matrix((np.r_[long, long], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(q),)*2)
    part = connected_components(web, False)[1]; one = np.flatnonzero(part == np.bincount(part[outer]).argmax()); web = web[one][:, one]; s = q[one]
    if len(s) < 500: return None
    top = s[:, 2] > s[:, 2].max()-.008*height; t = tri[outer[tri].all(1)]; name = np.full(len(q), -1); name[one] = np.arange(len(one)); t = name[t]; t = t[(t >= 0).all(1)]; area = .5*np.linalg.norm(np.cross(s[t[:, 1]]-s[t[:, 0]], s[t[:, 2]]-s[t[:, 0]]), axis=1).sum(); gap = np.sqrt(area/most/.75)
    k = spread(web, s, top, most, gap); n_ = len(k)
    # each point goes with the four knots nearest along the cloth, and what the fifth would have is taken off them
    d, j = np.full((5, len(s)), np.inf, "f4"), np.zeros((5, len(s)), int); a_, b_, far = [], [], []
    for c in np.array_split(np.arange(n_), max(1, n_//160)):
        D = dijkstra(web, False, k[c], limit=4*gap).astype("f4"); x_, y_ = np.nonzero(np.isfinite(D[:, k])); a_.append(c[x_]); b_.append(y_); far.append(D[x_, k[y_]]); D = np.concatenate((d, D)); some = np.argsort(D, 0, kind="stable")[:5]; d, j = np.take_along_axis(D, some, 0), np.take_along_axis(np.concatenate((j, np.broadcast_to(c[:, None], (len(c), len(s))))), some, 0)
    a_, b_, far = (np.concatenate(v) for v in (a_, b_, far)); off = a_ != b_; near = np.full((n_, 4), np.nan); i = np.lexsort((far[off], a_[off])); a_, far = a_[off][i], far[off][i]; first = np.searchsorted(a_, np.arange(n_)); rank = np.arange(len(a_))-first[a_]; u = rank < 4; near[a_[u], rank[u]] = far[u]; gap = float(np.nanmedian(near)); own = np.where(np.isfinite(d[0]), j[0], -1)
    corner = own[t]; corner = corner[(corner >= 0).all(1) & (corner[:, 0] != corner[:, 1]) & (corner[:, 1] != corner[:, 2]) & (corner[:, 0] != corner[:, 2])]; face = corner[np.unique(np.sort(corner, 1), axis=0, return_index=True)[1]]
    beside = np.unique(np.sort(np.concatenate((face[:, :2], face[:, 1:], face[:, ::2])), 1), axis=0); hop = csr_matrix((np.ones(2*len(beside)), (beside.ravel("F"), beside[:, ::-1].ravel("F"))), (n_, n_)); two = triu(hop @ hop, 1).tocsr(); a, b = two.nonzero(); past = np.asarray(hop[a, b]).ravel() == 0; straight = np.linalg.norm(s[k[a]]-s[k[b]], axis=1) > 1.45*gap; a, b = a[past & straight], b[past & straight]
    x = s[k].astype("f4"); held = s[k][:, 2] > s[:, 2].max()-.012*height; form = x; gown = tone is not None and shut(dict(faces=face, knots=x)); drop = s[:, 2].max()-x[:, 2]
    if gown:                                                             # a gown is wider than the way round it: what is left over lies in folds, and opens when she steps out
        wave, much = folds(x, s, tone[at][one], axis, gap); way = x[:, :2]-axis; way = way/np.linalg.norm(way, axis=1, keepdims=True); long = drop.max(); form = x.copy(); form[:, :2] += (way*(DEEP*height/1.7*much*wave*smooth(.08, .85, drop/long))[:, None]).astype("f4")
    link = np.concatenate((beside, np.c_[a, b])); give = np.r_[np.full(len(beside), 2e-7 if not gown else 4e-7), np.full(len(a), 6e-6 if not gown else 2e-5)]; mix = np.random.default_rng(0).permutation(len(link))
    d = np.where(np.isfinite(d), d, 9.); w = np.maximum(1-d[:4]/np.maximum(d[4:], 1e-6), 0)**2; back = cKDTree(s).query(q, workers=hands())[1]; which, share = j[:4].T[back], (w/np.maximum(w.sum(0), 1e-9)).T[back]
    bodies, bone = [], []
    for l, (spots, begin) in legs:                                       # a leg is as wide and as deep as it is, in two rows of capsules
        for c in range(min(3 if s[:, 2].min() < l.joints[2][2]+.02*height else 2, len(l.joints)-1)):      # what hangs to the floor lies on the feet too
            A, B = l.joints[c], l.joints[c+1]; A = A-.35*(B-A) if c == 2 else A; way = (B-A)/np.linalg.norm(B-A); size = np.linalg.norm(B-A); deep = np.array([0, 1., 0])-way*way[1]; deep /= np.linalg.norm(deep); wide = np.cross(way, deep); u = (spots-A) @ way/size; r = []
            for h in (0., .33, .67, 1.):
                v = spots[(np.abs(u-h) < .06) & (np.linalg.norm(spots-A-(u[:, None]*size)*way, axis=1) < .11*height)]-A
                if len(v) < 20: r.append(None); continue
                (x0, x1), (y0, y1) = (np.percentile(v @ e_, (1, 99)) for e_ in (wide, deep)); r.append((A+way*h*size+wide*(x0+x1)/2+deep*(y0+y1)/2, (x1-x0)/2, (y1-y0)/2))
            for g, h in zip(r[:-1], r[1:]):
                if g is None or h is None: continue
                for side in (-1, 1): ends = [(c_+side*max(b_-a_, 0)*deep+side*max(a_-b_, 0)*wide, min(a_, b_)) for c_, a_, b_ in (g, h)]; bodies.append(np.r_[ends[0][0], ends[0][1], ends[1][0], ends[1][1]]); bone.append(begin+c)
    bodies = np.array(bodies, "f4").reshape(-1, 8)
    for b in bodies:                                                      # where it lies close to a leg in the pictures, it lies on it
        v = b[4:7]-b[:3]; u = np.clip((x-b[:3]) @ v/max(v @ v, 1e-9), 0, 1); room = np.linalg.norm(x-b[:3]-u[:, None]*v, axis=1)-(b[3]+(b[7]-b[3])*u); b[[3, 7]] += np.clip(room.min()-.002, -.03, .006)
    out = dict(knots=x, links=link[mix].astype("u4"), give=give[mix].astype("f4"), faces=face.astype("u4"), held=held, hip=weights(x).astype("f4"), bodies=bodies, bone=np.array(bone, int))
    if gown: out.update(form=form, heavy=np.float32(LIGHT), calm=np.float32(LOOSE))
    out["soft"] = (FIRM*((FREE if gown else SOFT)/FIRM)**smooth(0, (.2 if gown else .11)*height, drop)).astype("f4")      # it leaves the hips the way the cloth above comes to them, and swings freely further down
    return dict(out, **once(settled, out)), at, which, share


def of(skeleton, p, n, f, piece, bind, colour=None):
    """The cloth of a figure and its points tied to it, or nothing where nothing hangs round its legs."""
    legs = [l for l in skeleton.limbs if "leg" in l.name]; mine = piece == 1
    if len(legs) != 2 or mine.sum() < 500: return None
    on = np.flatnonzero(piece == 0); d = np.stack([l.near(p[on])[0] for l in legs]); far = d.argmin(0); under = [(l, (p[on[far == i]], skeleton.start[skeleton.named[l.name]])) for i, l in enumerate(legs)]; tree = cKDTree(p[on])

    def hips(x):
        """What the body under each place moves with, so the edge that is held never leaves it."""
        away, i = tree.query(x, 24, workers=hands()); b = bind[on[i]]; w = b["weight"]/65535/(away[..., None]+.004); out = np.zeros((len(x), skeleton.start[-1])); np.add.at(out, (np.arange(len(x))[:, None, None], b["bone"]), w); return out/out.sum(1, keepdims=True)
    got = made(p, n, f, mine, hips, under, skeleton.start, skeleton.height, tone=None if colour is None else colour.sum(1))
    if got is None: return None
    d, at, which, share = got; bind = bind.copy(); bind["bone"][at] = skeleton.start[-1]+which; whole = np.round(share*65535).astype(int); whole[np.arange(len(at)), share.argmax(1)] += 65535-whole.sum(1); bind["weight"][at] = whole; bind["middle"][at] = p[at]
    for k in ("loose", "fall", "own"): bind[k][at] = 0
    return d, bind


def cloth(d, x, pull):
    """The knots, and beside each a place that draws it gently."""
    n = len(x); k = d["knots"][d["faces"]]; wide = .5*np.linalg.norm(np.cross(k[:, 1]-k[:, 0], k[:, 2]-k[:, 0]), axis=1).sum()
    c = Cloth(np.concatenate((x, pull)), np.concatenate((d["links"], np.c_[np.arange(n), n+np.arange(n)])), faces=d["faces"], freedom=np.r_[np.where(d["held"], 0, 1), np.zeros(n)], give=np.r_[d["give"], np.broadcast_to(d.get("soft", SOFT), n)], weight=float(d.get("heavy", HEAVY))*wide/n, damping=.3, grip=.12)
    a, b = d["links"].T; form = d.get("form", d["knots"]); c.rest[:-n] = np.linalg.norm(form[a]-form[b], axis=1); c.rest[-n:] = 0; return c


def unscaled(C):
    """A turn that also stretches, taken apart into both: the turn, and the stretch before it."""
    if np.abs(C.T @ C-np.eye(3)).max() < 1e-9: return C, np.eye(3)
    U, s, V = np.linalg.svd(C); return U @ V, (V.T*s) @ V


def settled(d):
    """Where it has to be drawn to so that, left alone, it hangs as in the pictures, and how it hangs then."""
    x = d.get("form", d["knots"]); pull = x.copy(); c = cloth(d, x, pull)
    for r in range(30 if "form" in d else 14):
        for _ in range(30): c.step(0, 1/RATE, pins=np.concatenate((x, pull)), bodies=d["bodies"], steps=16); c.v *= .8
        off = x-c.p[:len(x)]
        if "form" in d: pull = (pull+1.2*off*np.float32([1, 1, 0])).astype("f4"); continue      # a gown hangs by its own weight, and is only kept as wide as it is
        pull = (pull+.8*off).astype("f4") if r else (pull+np.float32([0, 0, 9.81])*np.broadcast_to(d.get("soft", SOFT), len(x))[:, None]).astype("f4")
    return dict(pull=pull, hang=c.p[:len(x)].copy()) if "form" in d else dict(pull=pull)


class Drape:
    """It in motion: where every knot is at any time of a scene."""

    def __init__(self, d, skeleton):
        self.d, self.s = d, skeleton; hip = d["hip"]*.5; hip[:, skeleton.start[skeleton.order[0]]] += .5; self.worn = dict(d, hip=hip.astype("f4"), shut=shut(d))      # a stride tugs at the edge that is held half as much as at the leg below it
        x = d["knots"].astype(float); n = len(x); self.beside = 1.; link = d["links"][d["give"] < 1e-5]; self.runs = {}; a, b = np.r_[link[:, 0], link[:, 1]], np.r_[link[:, 1], link[:, 0]]; self.pair = a, b; v = x[b]-x[a]; self.wide = v; self.many = n
        face = d["faces"]; self.normal = self.normals(x); G = np.zeros((n, 3, 3)); np.add.at(G, a, v[:, :, None]*v[:, None]); size = np.trace(G, axis1=1, axis2=2)/2; self.size = size; self.beside = np.maximum(np.bincount(a, minlength=n), 1); self.gap = float(np.median(np.linalg.norm(v, axis=1))); self.was = self.bent(np.asarray(d.get("hang", d["knots"]), float)); G += (size[:, None]*self.normal)[:, :, None]*self.normal[:, None]; self.inverse = np.linalg.inv(G+1e-9*np.eye(3))

    def normals(self, x):
        f = self.d["faces"]; m = np.cross(x[f[:, 1]]-x[f[:, 0]], x[f[:, 2]]-x[f[:, 0]]); out = np.zeros_like(x); [np.add.at(out, f[:, i], m) for i in range(3)]; return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    def bones(self, x, wide=False):
        """Every knot as a bone: how the cloth round it has turned, and where it went. `wide` gives also how it is drawn out there, as down the side of a fold."""
        a, b = self.pair; m = self.normals(x); M = np.zeros((self.many, 3, 3)); np.add.at(M, a, (x[b]-x[a])[:, :, None]*self.wide[:, None]); M += (self.size[:, None]*m)[:, :, None]*self.normal[:, None]; A = M @ self.inverse; u, s, v = np.linalg.svd(A); u[:, :, 2] *= np.sign(np.linalg.det(u @ v))[:, None]; R = u @ v; at = lambda q: x-np.einsum("nij,nj->ni", q, self.d["knots"])
        if not wide: return R, at(R)
        A = (u*np.clip(s, .4, 2.5)[:, None]) @ v; return R, A, at(A)

    def bent(self, x):
        """How far out of the middle of those beside it each knot stands, and which way is up from it."""
        a, b = self.pair; m = self.normals(x); mid = np.stack([np.bincount(a, x[b, k], self.many) for k in range(3)], 1)/self.beside[:, None]; out = ((x-mid)*m).sum(1)
        return (np.bincount(a, out[b], self.many)/self.beside+out)/2/self.gap, m

    def told(self, x):
        """Every knot as the GPU reads a bone, with the light of its folds. What they were like in the pictures is in the pictures."""
        if "form" in self.d:                                             # what goes to and fro from knot to knot is no fold
            a, b = self.pair; h = self.d["hang"].astype(float); u, _, v = np.linalg.svd((h-h.mean(0)).T @ (x-x.mean(0))); u[:, 2] *= np.sign(np.linalg.det(u @ v)); h = (h-h.mean(0)) @ (u @ v)+x.mean(0); off = x-h; mean = lambda v: np.stack([np.bincount(a, v[b, k], self.many) for k in range(3)], 1)/self.beside[:, None]; free = .5*(1-self.d["held"])[:, None]
            for much in (1., 1., -1.06): off = off+much*free*(mean(off)-off)
            x = h+off
        gown = "form" in self.d; R, A, T = self.bones(x, True) if gown else (*(q := self.bones(x))[:1], *q); B = told(R, T); out, m = self.bent(x); was, m0 = self.was; B[:, :3, :3] = A; B[:, 17, 1] = np.clip(DARK*(out-was)+SKY*(m[:, 2]-m0[:, 2]), -.9, .45)*(1-self.d["held"]); return B

    def lies(self, R, T):
        """The knots of a figure that only stands there."""
        b = self.s.start[self.s.order[0]]; return self.d.get("hang", self.d["knots"]) @ R[b].T+T[b]

    def run(self, key):
        """Keep recent runs for alternate poses. A changing setting can otherwise leave a whole history per frame."""
        run = self.runs.pop(key, None)
        if run is None: run = dict(frames=[], cloth=None)
        self.runs[key] = run
        if len(self.runs) > 4: self.runs.pop(next(iter(self.runs)))
        return run

    def at(self, t, do=(), pose=None, life=0., heading=None, wind=None, carry=None):
        """The knots at a time, in the figure's own frame. `wind` stays as it is. One that changes, or that a figure turns in, `carry` tells for any time. `life` may be a function of time."""
        air = None if wind is None or carry else tuple(np.asarray(wind, float).round(3))
        run = self.run((json.dumps([do, pose]), life, heading, carry, air))
        last = int(np.floor(t*RATE))+2+BEFORE//2; s = self.s; frames = run["frames"]; goes = carry and carry.moves
        size = max(np.linalg.det(unscaled(carry(u)[0])[1]) for u in (0., np.inf))**(1/3) if goes else 1.      # as large as it is at the start or at the end

        def carried(u): C, c = carry(u); return unscaled(C)[0], np.asarray(c)/size      # the cloth lives in the metres of the figure, and is drawn as large as the figure is

        if goes and not frames: start, origin = carried(0.)

        def stands(k):
            R, T = s.standing(k/RATE, do, pose, life(k/RATE) if callable(life) else life, heading)
            felt = carry.wind(max(k, 0)/RATE).round(3) if carry else air or (0, 0, 0)
            if goes:
                if k >= 0: C, c = carried(k/RATE)
                else: C, c = start, 2*origin-np.asarray(carry(-k/RATE)[1])/size      # only the scene's travel needs extending
                return C @ R, T @ C.T+c, C @ felt
            return R, T, felt
        # Everyone extends the same run in the same pieces, whichever frame came first.
        while len(frames) <= last:
            first = len(frames)-BEFORE//2; end = first+RATE//4 if frames else 3
            more, run["cloth"] = once(fall, self.worn, s.start[s.order[0]], run["cloth"], first, [stands(k) for k in range(first, end)])
            frames.extend(more)
        x = between(frames, t*RATE+BEFORE//2).astype(float)
        if goes: C, c = carried(t); x = (x-c) @ C
        return x


def shut(d):
    """Whether it goes all the way round, so that a leg outside it can only have slipped through. Beside an open coat a leg may well stand."""
    f = d["faces"]; e, many = np.unique(np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])), 1), axis=0, return_counts=True); e = e[many == 1]; n = len(d["knots"])
    return (np.bincount(connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]) > 5).sum() > 1


def around(d, x, bodies):
    """How far the knots must go for the legs to be inside. A quick leg slips through between two knots, so the piece of cloth it reaches is pushed as a whole."""
    if not len(bodies): return np.zeros_like(x)
    f, u = d["faces"], np.linspace(0, 1, 4); past = .15 if d["shut"] else 0.; at = (bodies[:, None, :4]*(1-u)[None, :, None]+bodies[:, None, 4:]*u[None, :, None]).reshape(-1, 4); c, r = at[:, :3], at[:, 3]; was = x; x = x.copy()
    for _ in range(3):
        a, e, g = x[f[:, 0]], x[f[:, 1]]-x[f[:, 0]], x[f[:, 2]]-x[f[:, 0]]; m = np.cross(e, g); big = np.maximum((m*m).sum(1), 1e-12); v = c[:, None]-a; s = (np.cross(v, g)*m).sum(2)/big; t = (np.cross(e, v)*m).sum(2)/big; n = m/np.sqrt(big)[:, None]; out = (v*n).sum(2)
        deep = np.where((s > -.1) & (t > -.1) & (s+t < 1.1) & (out < np.maximum(past, r[:, None])), out+r[:, None], 0).max(0); hit = np.flatnonzero(deep > 1e-4)
        if not len(hit): break
        push = np.zeros((len(x), 3))
        for i in hit[np.argsort(deep[hit])]: push[f[i]] = n[i]*deep[i]
        push[d["held"]] = 0; x += push
    return x-was


def fall(d, h, before, first, poses):
    """The knots for a stretch of motion and the cloth where it leaves off."""
    def placed(R, T):
        M = np.einsum("nb,bij->nij", d["hip"], R); t = d["hip"] @ T; x = np.einsum("nij,nj->ni", M, d["knots"])+t; b = d["bone"]; out = d["bodies"].copy(); out[:, :3] = np.einsum("nij,nj->ni", R[b], out[:, :3])+T[b]; out[:, 4:7] = np.einsum("nij,nj->ni", R[b], out[:, 4:7])+T[b]; return np.concatenate((x, d["pull"] @ R[h].T+T[h])).astype("f4"), out.astype("f4")
    n = len(d["knots"]); frames = np.empty((len(poses), n, 3), "f4"); c = before and before.moving()
    for i, (R, T, wind) in enumerate(poses):
        pins, bodies = placed(R, T)
        if c is None:
            A, a = placed(np.repeat(R[h][None], len(R), 0), np.repeat(T[h][None], len(R), 0)); c = cloth(d, (d.get("hang", d["knots"]) @ R[h].T+T[h]).astype("f4"), A[n:]); c.pins, c.bodies = A, a
            for j in range(BEFORE//2): u = float(smooth(0, 1, (j+1)/(.6*BEFORE//2))); c.step(0, 1/RATE, pins=(A+(pins-A)*u).astype("f4"), bodies=(a+(bodies-a)*u).astype("f4"), steps=20); c.v *= .92
            hip = pins[n:]
        else: hip = c.pins[n:]
        go = (pins[n:]-hip)*RATE
        c.step((first+i)/RATE, 1/RATE, pins=pins, bodies=bodies, wind=wind, steps=20)
        c.v[:n] = go+(c.v[:n]-go)*np.float32(np.exp(-float(d.get("calm", CALM))/RATE)); away = around(d, c.p[:n].astype(float), bodies) if n <= 255 else np.zeros((n, 3)); c.p[:n] += away.astype("f4"); c.v[:n] += (.5*RATE*away).astype("f4"); frames[i] = c.p[:n]
    return frames, c
