"""A close sleeve ends in one cut, measured on the arm before its hand goes on."""
import numpy as np
from scipy.spatial import cKDTree

from .bones import smooth


def line(c, t, around, radius, hand, edge):
    """Each narrow strip votes for the place that leaves most cloth above and most skin below.
    A bright thread across one strip cannot pull the whole ring with it."""
    cloth = np.median(c[t < -3], 0); way = hand-cloth
    if np.linalg.norm(way) < max(.005, .5*np.linalg.norm(hand)): return
    share = (c-cloth) @ way/(way @ way)
    near = (t > -5) & (t < 3.35) & (radius > 1.2)
    above = near & (t < -3)
    if above.sum() < 80 or np.percentile(radius[near], 95) > 4 or np.mean(share[above] < .3) < .8: return
    # The cameras have already been brought into register on the two sides of the wrist.
    turn = np.linspace(-np.pi, np.pi, 33); along = np.arange(-5, 3.41, .1)
    votes = np.histogram2d(around[near], t[near], (turn, along), weights=np.clip(.45-share[near], -.4, .4))[0].cumsum(1)
    best = votes.max(1); ok = (best > 3) & (best-votes[:, -1] > 1)
    if ok.sum() < 20: return
    end = along[1:][votes.argmax(1)[ok]]
    if abs(np.median(end)-edge) > 1.2: return
    def waves(a): return np.column_stack((np.ones(len(a)), np.cos(a), np.sin(a), np.cos(2*a), np.sin(2*a)))
    A = waves((turn[1:]+turn[:-1])*.5)[ok]
    def fit(n):
        w = np.ones(len(end))
        for _ in range(5):
            b = np.linalg.lstsq(A[:, :n]*w[:, None], end*w, rcond=None)[0]
            off = abs(A[:, :n] @ b-end); w = 1/np.sqrt(1+(off/.25)**2)
        return b, off
    b, off = fit(3)
    if len(end) >= 26:
        two, err = fit(5)
        if (err < off).sum() >= 20 and np.median(err) < .7*np.median(off): b, off = two, err
    if np.median(off) > .32 or np.linalg.norm(b[1:]) > 1.: return
    # Leave room for the skin to turn under the hand before the cap of the arm.
    tilt = waves(around)[:, 1:len(b)] @ b[1:]
    d = t-b[0]-tilt*np.clip((min(edge+.18, 3.)-b[0])/max(tilt.max(), .01), 0, 1)
    source = (d < -.55) & (d > -1.35) & (share < .25) & (radius > 1.2)
    bare = (d > .45) & (radius > 1.2)
    if source.sum() < 60 or bare.sum() < 40 or np.mean(share[bare] > .55) < .7: return
    return d, source


def unit(v): return v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def ring(f, p, d, axis):
    """Clip triangles to d < 0. Each crossing edge gives exactly one vertex of the new rim."""
    above = d < 0
    count = above[f].sum(1); at = np.flatnonzero((count > 0) & (count < 3))
    if len(at) < 24: return
    tri = f[at]; one = above[tri] == (count[at] == 1)[:, None]
    a, b, c = np.take_along_axis(tri, (one.argmax(1)[:, None]+np.arange(3))%3, 1).T
    edges = np.column_stack((np.tile(a, 2), np.r_[b, c]))
    pair, which, times = np.unique(np.sort(edges, 1), axis=0, return_inverse=True, return_counts=True)
    if not (times == 2).all(): return
    left, right = which.reshape(2, -1)
    i, j = pair.T; w = (d[i]/(d[i]-d[j]))[:, None]
    if (w <= 0).any() or (w >= 1).any(): return
    rim = p[i]+w*(p[j]-p[i])
    x, y = (rim @ axis).T; angle = np.arctan2(y, x)
    order = np.argsort(angle)
    # Sewing in angular order must visit exactly the edges of a single loop.
    after = np.empty_like(order); after[order] = np.roll(order, -1)
    if not ((after[left] == right) | (after[right] == left)).all(): return
    def clipped(ids, border):
        l, r = border[left], border[right]; up = above[a]
        return np.vstack((np.c_[ids[a], l, r][up], np.c_[l, ids[b], ids[c]][~up], np.c_[l, ids[c], r][~up]))
    return rim, pair, w, angle, clipped


def plan(f, p, skin, d, g, wrist, down, u, v):
    """Open both meshes and lace their rims together. Keep all indices outside the wrist."""
    # An arm assembled from panels can have two copies of the same edge.
    _, keep, which = np.unique(p, axis=0, return_index=True, return_inverse=True)
    index = np.full(max(int(f.max()), int(skin.max()))+1, -1, "i4"); index[skin] = keep[which.ravel()]
    at = np.flatnonzero(index[f[:, 0]] >= 0); tri = index[f[at]]
    use = (tri.min(1) >= 0) & (d[tri].max(1) >= 0)
    axis = np.stack((u, -v), 1)
    arm = ring(tri[use], p-wrist, d, axis)
    height = g.start+.35-(g.p-wrist) @ down
    hand = ring(g.f, g.p-wrist, height, axis)
    if not arm or not hand: return
    a, b = arm[3], hand[3]; n, m = len(a), len(b)
    order = np.argsort(np.r_[a, b])
    # At each angular step advance on one side, holding the other fixed.
    i = np.argsort(a)[np.cumsum(order < n)%n]; j = np.argsort(b)[np.cumsum(order >= n)%m]
    i0, j0 = np.roll(i, 1), np.roll(j, 1)
    def sew(top, foot, base, ids):
        faces = [arm[-1](skin, top), hand[-1](ids, base), ids[g.f[(height[g.f] < 0).all(1)]]]
        faces.append(np.c_[foot[i0], np.where(order < n, foot[i], base[j]), base[j0]])
        return faces
    return at[use], arm, hand, sew, skin[index[skin]]


def hem(o, p, k, g, skin, across, down, d, source, rest, planned, wrist):
    """A bare wrist shares one strip of skin. Turn a sleeve over a lip first."""
    _, arm, hand, sew, shared = planned; rim, pair, w, angle, _ = arm
    if (shared != skin).any():
        index = np.arange(len(p), dtype="u4"); index[skin] = shared
        o["f"][:] = index[o["f"]]
    n, m = len(rim), len(hand[0]); colour = o["colour"]; seen = o["seen"]
    top, base = rest[:n], rest[n:n+m]; foot = top; more = []
    for ids, border, (points, edges, share, *_) in ((skin, top, arm), (g.at, base, hand)):
        i, j = ids[edges].T
        p[border] = (points+wrist)*k
        def mix(q): return q[i]+share*(q[j]-q[i])
        o["n"][border] = unit(mix(o["n"])); colour[border] = mix(colour)
        seen[border] = seen[i]; seen["face"][border] = 0; seen["own"][border, 0, 0] = -127
    cloth = np.empty(0, int)
    if source is not None:
        way = unit(across); tree = cKDTree(way[source])
        def dye(q):
            far, near = tree.query(q, 8)
            weight = np.exp(-((far-far[:, :1])/.06)**2)
            return np.einsum("ij,ijk->ik", weight, colour[skin[source]][near])/weight.sum(1, keepdims=True)
        band = (d < 0) & (d > -1.2); high = skin[band]
        colour[high] += (dye(way[band])-colour[high])*smooth(-1.2, -.55, d[band])[:, None]
        i, j = pair.T; out = unit(across[i]+w*(across[j]-across[i]))
        lip, foot = rest[n+m:3*n+m].reshape(2, n)
        normal = o["n"][top]
        p[high] += k*.1*way[band]*smooth(-1.2, -.15, d[band])[:, None]
        p[lip], p[foot] = p[top]+k*(.07*out+.045*down), p[top]+k*(.02*down-.15*out)
        p[top] += k*.1*out
        o["n"][top], o["n"][lip], o["n"][foot] = unit(normal+.25*down), unit(.45*normal+down), normal
        colour[top] = colour[lip] = dye(out); colour[foot] = colour[base[cKDTree(p[base]).query(p[foot])[1]]]
        seen[lip] = seen[top]; seen[foot] = seen[base[0]]; cloth = np.r_[high, top, lip]
        seen["face"][high] = 0; seen["own"][high, 0, 0] = -127
        order = np.argsort(angle)
        for x, y in ((top[order], lip[order]), (lip[order], foot[order])):
            more.extend((np.c_[x, np.roll(x, -1), y], np.c_[np.roll(x, -1), np.roll(y, -1), y]))
    return np.vstack(sew(top, foot, base, g.at)+more), cloth, np.r_[base, foot]
