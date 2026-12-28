"""Hair grown from its causes: where it is rooted, how a fibre bends, where it is cut and where it is held.

Nobody says how thick a head of hair is. Every hair lies on those rooted between it and where it now is, so height is the
way it has come over the head, times how closely hairs pack. A tail, a braid, a bun and a loc are one thing: a rope, which
is a line through space, the way its hairs run inside it, and as thick as the hair in it."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .crew import hands
from .sculpt import norm, xyz

TAU = 2*np.pi
def ramp(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


class Head:
    """The skin hair lies on: how far out a point is, and which way out is there."""
    def __init__(self, p, n, o): self.p, self.n, self.o, self.tree = p, n, np.asarray(o, float), cKDTree(p)

    def feel(self, q):
        far, i = self.tree.query(q.reshape(-1, 3), 6, workers=hands()); w = 1/(far+.15)**2; w /= w.sum(1, keepdims=True)
        out = norm((self.n[i]*w[..., None]).sum(1)); d = ((q.reshape(-1, 3)-(self.p[i]*w[..., None]).sum(1))*out).sum(1)
        d = np.where(far[:, 0] > 2.5, np.maximum(d, .8*far[:, 0]), d)
        return d.reshape(q.shape[:-1]), out.reshape(q.shape)


def frames(line):
    """Two directions across a line that never spin about it. `line` is (..., K, 3)."""
    t = norm(np.gradient(line, axis=-2)); a = np.empty_like(t); a[..., 0, :] = norm(np.cross(t[..., 0, :], [.31, .5, .81]))
    for k in range(1, t.shape[-2]): a[..., k, :] = norm(a[..., k-1, :]-t[..., k, :]*(a[..., k-1, :]*t[..., k, :]).sum(-1, keepdims=True))
    return a, np.cross(t, a)


def along(path, s):
    """Points at the fractions `s` (n, K) of the paths (n, M, 3), by place along them."""
    M = path.shape[1]; k = np.clip(s, 0, 1)*(M-1); i = np.minimum(k.astype(int), M-2); f = (k-i)[..., None]; row = np.arange(len(path))[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f


def fall(head, r, n, comb, length, K, *, volume, coil, stiff=2.2, hold=9., rng):
    """Hairs laid down from their roots: combed one way, drawn by their weight, resting on the head and on what grows there."""
    p, ds = r.copy(), (length/(K-1))[:, None]; t = norm(comb(r, n)+n*(.35+.5*volume)*(1-.2*coil)); t = norm(t*(1-coil)+n*coil+rng.normal(0, .12+.25*coil, r.shape)); out = [p.copy()]; ran = np.zeros(len(r)); s = np.zeros(len(r))
    keep = np.exp(-ds/stiff)*(1-coil)+coil
    for _ in range(K-1):
        q = p+t*ds; d, m = head.feel(q); s += ds[:, 0]; top = .06+.052*volume*np.minimum(ran, 17)
        on = ramp(3, .2, d-top)[:, None]; ran += ds[:, 0]*on[:, 0]
        want = norm(comb(q, m)*on*np.exp(-s/hold)[:, None]*1.6+np.array([0, 0, -1.])*(.35+ramp(0, 7, s)[:, None])*(1-.93*coil)+1e-6)
        t = norm(t*keep+want*(1-keep)); low = np.maximum(top-d, 0)[:, None]
        t = norm(t-m*np.minimum((t*m).sum(1, keepdims=True), 0)*np.minimum(low*4, 1)); q = q+m*low
        x, y, z = (q-head.o).T; deep = ramp(-13, -19, z); y0 = 1.5; e = np.hypot(x/19, (y-y0)/9.5); push = np.maximum(1/np.maximum(e, .3)-1, 0)*deep      # the shoulders
        q = q+np.stack((x*push*.3, (y-y0+np.sign(y-y0)*.3)*np.minimum(push, 1.5), 0*x), 1); p = q; out.append(p.copy())
    return np.stack(out, 1)


def drawn(head, r, tie, K, volume):
    """Hairs led over the head to where they are held."""
    p, s, out = r.copy(), np.zeros(len(r)), [r.copy()]
    for k in range(1, K):
        go = tie-p; left = np.linalg.norm(go, axis=1, keepdims=True); d, m = head.feel(p); flat = go-m*(go*m).sum(1, keepdims=True)*ramp(1.5, 4, left); step = left/(K-k)*(1.12 if k < K-1 else 1)
        q = p+norm(flat)*np.minimum(step, left); s += step[:, 0]; d, m = head.feel(q); top = (.05+.05*volume*np.minimum(s, 15))
        q = q+m*np.maximum(top-d, 0)[:, None]+m*(-np.maximum(d-top-.15, 0)*ramp(1.5, 5, left[:, 0])*.7)[:, None]; p = q; out.append(p.copy())
    out[-1] = np.broadcast_to(tie, p.shape).copy(); return np.stack(out, 1)


def inside(line, wide, rho, phi, *, lay="loose", pitch=9., turn=0., flat=.8, spread=None):
    """Hairs inside a rope: `line` is where it goes, `wide` how thick it is at each point of it, rho and phi where in it a hair lies."""
    a, b = frames(line); K = len(line); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if lay in ("braid", "twist"):
        many = 3 if lay == "braid" else 2; which = (phi/TAU*many).astype(int) % many; own = (phi*many) % TAU; th = TAU*s[None]/pitch+TAU*which[:, None]/many
        x, y = (np.sin(th), .55*np.sin(2*th)) if lay == "braid" else (.55*np.cos(th), .55*np.sin(th)); size = .62 if lay == "braid" else .56
        spin = own[:, None]+(1.2 if lay == "braid" else 2)*th; x, y = x+size*rho[:, None]*np.cos(spin), y+size*.85*rho[:, None]*np.sin(spin)
    else: spin = phi[:, None]+turn*s[None]; x, y = rho[:, None]*np.cos(spin), flat*rho[:, None]*np.sin(spin)
    return line[None]+(x*wide)[..., None]*a[None]+(y*wide)[..., None]*b[None]


def locks(path, r, side, levels, u, rng):
    """Neighbours gather: first in fine strands, then in locks, more towards their ends."""
    feature = np.column_stack((r, 3*side))
    for many, pull, roam in levels:
        c = rng.choice(len(r), min(many, len(r)), replace=False); own = cKDTree(feature[c]).query(feature, workers=hands())[1]; mid = path[c]
        k = (pull*rng.uniform(.55, 1.25, len(c))).clip(0, .96)[own][:, None, None]*ramp(.05, .85, u); path = mid[own]+(path-mid[own])*(1-k)
        if roam: ph = rng.uniform(0, TAU, (len(c), 3, 1)); f = rng.uniform(.5, 1.4, (len(c), 3, 1)); path = path+(roam*rng.uniform(.3, 1, (len(c), 1, 1))*(np.sin(TAU*f*u.ravel()+ph)-np.sin(ph)).transpose(0, 2, 1)*u)[own]
    return path, own


def shade(path, width):
    """How much light gets down to each point through the hair round it."""
    step = .4; q = path.reshape(-1, 3); low = q.min(0)-2; n = np.ceil((q.max(0)-low)/step).astype(int)+6
    i = ((q-low)/step+.5).astype(int); long = np.linalg.norm(np.gradient(path, axis=1), axis=2).ravel()*width
    F = np.bincount(np.ravel_multi_index(i.T, n), long, n.prod()).reshape(n)/step**3; deep = .5*gaussian_filter(F, 1.)+.5*gaussian_filter(F, 2.8)
    return map_coordinates(deep, ((q-low)/step).T, order=1).reshape(path.shape[:2])


def grow(head, r, n, edge, h, rng, clump=.5, curl=.2, length=20., volume=1., blunt=0., loose=1., wet=0., part=-1.9, sweep=.45, shaved=0., hold=(), rows=0, matted=False):
    """Every hair of a head: its points in cm, how thick it is, its shade, and how far along it a point is."""
    o = head.o; N = len(r); coil = float(ramp(.7, 1.15, curl)); x, y, z = (r-o).T
    def mid(q): return part*np.clip((6-(q[:, 1]-o[1]))/12, 0, 1)
    def comb(q, m):
        X, Y, Z = (q-o).T; side = np.tanh(2.2*(X-mid(q))); front = ramp(1, -7, Y); back = ramp(2.5, 7, Y); top = ramp(1, 8, Z)
        way = np.stack((side*(1.1-.5*back)+.1*X*back, (.25+1.5*sweep*front+.6*back)*top+.25*sweep, -.5-1.2*(1-top)), 1); way -= m*(way*m).sum(1, keepdims=True); return norm(way)
    split = x-mid(r); side = np.sign(split); K = max(int(np.clip(length*(1.3+3.2*coil), 14, 64)), 72 if any(x.get('bun') or x.get('lay') == 'braid' for x in hold) else 0); u = np.linspace(0, 1, K)[None, :, None]; young = (rng.random(N) < .4*ramp(1.4, -.2, edge)+.02*loose)
    # What a curl takes from the length.
    c = np.interp(curl, [0, .25, .6, 1, 1.3], [0, .32, .8, .62, .26]); pitch = np.interp(curl, [0, .25, .6, 1, 1.3], [12, 10, 5.4, 2.2, .85]); left = pitch/np.hypot(TAU*c, pitch)
    rope = np.zeros(N, bool); tied = np.full(N, -1)
    for i, one in enumerate(hold): tied[one["who"](r-o) & (tied < 0)] = i
    G = min(N, 2600); path = np.zeros((N, K, 3)); reach = length*left*(1.6 if blunt else 1.02); free = tied < 0
    if free.any() and not matted:
        f = np.flatnonzero(free); g = f[:G]; guide = fall(head, r[g], n[g], comb, np.full(len(g), reach), 48, volume=volume*(1-.6*wet), coil=coil, rng=rng)
        zz = guide[..., 2]-o[2]; cut = 12.-length; under = zz < cut; first = np.where(under.any(1), under.argmax(1), 47)/47*reach
        own = length*left; long = own*(1-blunt)+np.where(under.any(1), first, reach)*blunt
        fade = shaved*ramp(6.5, -.5, guide[:, 0, 2]-o[2]-1.5*ramp(3, 8, guide[:, 0, 1]-o[1])); long = long*(1-fade)+fade*np.minimum(long, .9)
        feature = lambda q, s: np.column_stack((q, 4*s)); far, k = cKDTree(feature(r[g], side[g])).query(feature(r[f], side[f]), 4, workers=hands()); w = 1/(far+.12)**2; w /= w.sum(1, keepdims=True)
        size = (long[k]*w).sum(1)*rng.uniform(.9-.12*(1-blunt), 1.0, len(f)); size = np.where(young[f], np.minimum(size, rng.uniform(.4, 2.6, len(f))), size); at = size[:, None]*u[None, :, 0, 0][0][None] if False else size[:, None]*u[0, :, 0][None]/reach
        P = sum(along(guide[k[:, j]], at)*w[:, j, None, None] for j in range(4)); P += (r[f]-P[:, 0])[:, None]
        P, lock = locks(P, r[f], side[f], [(max(8, len(f)//14), .35+.4*clump+.3*wet, 0), (max(8, len(f)//(170 if coil < .5 else 90)), .25+.75*clump, .42*loose*(1-.7*blunt)*(1-coil))], u, rng)
        if curl > .02:
            a, b = frames(gaussian_filter(P, (0, 1.5, 0))); many = lock.max()+1; own_ = r[f][rng.integers(0, len(f), many)]; first_ = np.full(many, 0); first_[lock] = np.arange(len(f)); seat = r[f][first_]; w_ = rng.normal(0, .33, (3, 3)); near = sum(np.sin(seat@w_[j]+j) for j in range(3))*1.6; ph = (near*(1-coil)+rng.uniform(0, TAU, many)*coil+rng.normal(0, .45, many))[lock]+rng.normal(0, .16+1.*coil, len(f)); rate = (1+.12*np.sin(seat@w_[0]*1.3)+rng.normal(0, .03+.1*coil, many))[lock]*(1+rng.normal(0, .012+.05*coil, len(f))); hand = np.where(rng.random(many) < .5, -1, 1)[lock]*coil+(1-coil)
            turn = ph[:, None]+hand[:, None]*TAU*size[:, None]*u[0, :, 0]/pitch*rate[:, None]; amp = c*(1-.5*wet)*ramp(0, .35 if coil < .5 else .08, u[0, :, 0])*np.minimum(1, size[:, None]/(1.5*pitch))*rng.uniform(.7, 1.25, len(f))[:, None]
            P = P+(amp*np.cos(turn))[..., None]*a+(amp*(.35+.65*coil)*np.sin(turn))[..., None]*b
        path[f] = P
    if matted:                                                    # locs: every patch of scalp is a rope of its own
        g = rng.choice(N, 125, replace=False); own = cKDTree(np.column_stack((r[g], 3*side[g]))).query(np.column_stack((r, 3*side)), workers=hands())[1]
        guide = fall(head, r[g], n[g], comb, length*rng.uniform(.8, 1.05, len(g)), K, volume=volume*2.3, coil=0, rng=rng, stiff=3.5)
        for i in range(len(g)):
            m = np.flatnonzero(own == i)
            if not len(m): continue
            q = guide[i]+.18*np.cumsum(rng.normal(0, .35, (K, 3)), 0)*ramp(0, .3, u[0]); wide = (.30+.0022*np.sqrt(len(m))*10)*np.interp(u[0, :, 0], [0, .1, .93, 1], [1.1, 1, .92, .35])*(1+.1*np.sin(np.arange(K)*1.7+i))
            P = inside(gaussian_filter(q, (1, 0)), wide, rng.random(len(m))**.3, rng.uniform(0, TAU, len(m)), turn=1.7, flat=1); path[m] = P+(r[m]-P[:, 0])[:, None]*ramp(.1, 0, u); young[m] = False
    for i, one in enumerate(hold):
        m = np.flatnonzero(tied == i)
        if not len(m): continue
        tie = np.asarray(one["at"], float); d, up = head.feel(tie[None]); up = up[0]; K1 = 20 if K > 64 else max(12, K//2); K2 = K-K1+1; g = m[:900]
        guide = drawn(head, r[g], tie, K1, volume*(1-.5*wet)); far, k = cKDTree(r[g]).query(r[m], 4, workers=hands()); w = 1/(far+.12)**2; w /= w.sum(1, keepdims=True); A = np.einsum("njkd,nj->nkd", guide[k], w)
        v = np.linspace(0, 1, K1)[None, :, None]; A += (r[m]-A[:, 0])[:, None]*(1-v); A, _ = locks(A, r[m], side[m]*0, [(len(m)//18, .4, 0), (len(m)//220, .35, .16*loose)], v, rng)
        way = norm(A[:, -1]-A[:, -4]); ex = norm(np.cross(up, [.2, .3, 1])); ey = np.cross(up, ex); phi = np.arctan2(-(way@ey), -(way@ex)) % TAU; phi = (np.argsort(np.argsort(phi+rng.normal(0, .25, len(m))))+.5)/len(m)*TAU; rho = np.sqrt(rng.random(len(m)))
        ring = one.get("wide", 1.05*np.sqrt(len(m)/60000)); lay = one.get("lay", "loose"); s = np.linspace(0, 1, 120)
        if one.get("bun"):
            R = one["bun"]; turns = 2.3; q = tie+up*(.30*R+.85*R*s)[:, None]+(R*(1-.62*s))[:, None]*(np.cos(TAU*turns*s)[:, None]*ex+np.sin(TAU*turns*s)[:, None]*ey); q = np.concatenate((tie+(q[0]-tie)*np.linspace(0, .9, 8)[:, None], q)); wide = R*.40*np.interp(np.linspace(0, 1, len(q)), [0, .12, .8, 1], [.6, 1, .95, .45])
        else:
            q, t = [tie.copy()], norm(up+[0, .2, .15]); st = one.get("length", length)/119
            for _ in range(119):
                t = norm(t+np.array([0, 0, -1.])*st*.42); p = q[-1]+t*st; d, z_ = head.feel(p[None]); p = p+z_[0]*max(0, 1.6*ring-d[0]) if d[0] < 1.6*ring else p; b = p-o; p = p+[0, max(0, 11.2-p[1]+o[1])*ramp(-12, -19, b[2])*.5, 0]; q.append(p)
            q = gaussian_filter(np.array(q), (3, 0)); q[0] = tie; wide = ring*(np.interp(s, [0, .05, .3, .75, 1], [.85, 1.05, 1.9, 1.5, .5]) if lay == "loose" else np.interp(s, [0, .08, .9, .93, 1], [.95, 1.25, .75, .5, .9]))
        B = inside(q, wide, rho, phi, lay=lay, pitch=one.get("pitch", 6.2*ring), turn=one.get("turn", .55 if one.get("bun") else .02)); end = rng.uniform(.8, 1, len(m)) if lay == "loose" and not one.get("bun") else rng.uniform(.93, 1, len(m)); K_ = np.linspace(0, 1, K2)[None]*end[:, None]; B = along(B, K_)
        if lay == "loose" and not one.get("bun"):
            B, lk = locks(B, B[:, K2//3], side[m]*0, [(len(m)//20, .5, 0), (len(m)//250, .55, .8*loose)], np.linspace(0, 1, K2)[None, :, None], rng); a, b = frames(B); ph = rng.uniform(0, TAU, lk.max()+1)[lk]+rng.normal(0, .4, len(m)); turn = ph[:, None]+TAU*K_*length/pitch; am = c*ramp(.1, .6, K_)*.9; B = B+(am*np.cos(turn))[..., None]*a+(am*np.sin(turn))[..., None]*b
        A = A+(B[:, :1]-A[:, -1:])*ramp(.55, 1, v); path[m] = np.concatenate((A, B[:, 1:]), 1); short = m[young[m]]; path[short] = along(path[short], np.linspace(0, 1, K)[None]*rng.uniform(.08, .3, (len(short), 1))); path[short] += n[short][:, None]*u*rng.uniform(.1, .7, (len(short), 1, 1))
    # What strays: a little everywhere, and a few hairs altogether.
    fly = rng.random(N) < .035*loose; ph = rng.uniform(0, TAU, (N, 1, 3)); f = rng.uniform(.5, 2.2, (N, 1, 3)); path = path+(np.sin(TAU*f*u+ph)-np.sin(ph))*(np.where(fly, .5, .05+.05*loose)[:, None, None]*ramp(0, .5, u))*min(1, length/8)
    fine = (.35+.65*ramp(-.3, 2.2, edge))*np.where(young, .62, 1)*np.where(fly, .7, 1)
    return path, fine, u[0, :, 0]
