"""A close sleeve ends in one cut, measured on the arm before its hand goes on."""
import numpy as np
from scipy.spatial import cKDTree

from .bones import smooth

CREASE = 1.4     # furthest a sleeve reaches past the joint of the pictures, in centimetres. The hand turns a little further on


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
    # Cloth that has some of the skin in it lies on the way from one colour to the other. A thread in the cloth does not.
    mixed = (share > .015) & (np.linalg.norm(c-cloth-share[:, None]*way, axis=1) < share*np.linalg.norm(way))
    source = (d < -.55) & (d > -1.35) & (share < .25) & ~mixed & (radius > 1.2)
    bare = (d > .45) & (radius > 1.2)
    if source.sum() < 60 or bare.sum() < 40 or np.mean(share[bare] > .55) < .7: return
    # Keep the photographed slope, but finish the sleeve at the wrist crease.
    return d+max(0., (t-d).max()-CREASE), source


def unit(v): return v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def cut(f, d):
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
    up = above[a]
    def clipped(ids, border):
        l, r = border[left], border[right]
        return np.vstack((np.c_[ids[a], l, r][up], np.c_[l, ids[b], ids[c]][~up], np.c_[l, ids[c], r][~up]))
    return pair, w, np.where(up, left, right), np.where(up, right, left), clipped


def ring(f, p, d, axis):
    result = cut(f, d)
    if not result: return
    pair, w, left, right, clipped = result
    i, j = pair.T; rim = p[i]+w*(p[j]-p[i])
    x, y = (rim @ axis).T; angle = np.arctan2(y, x)
    order = np.argsort(angle)
    # Sewing in angular order must visit exactly the edges of a single loop.
    after = np.empty_like(order); after[order] = np.roll(order, -1)
    if not ((after[left] == right) | (after[right] == left)).all(): return
    return rim, pair, w, angle, clipped


def opening(f, p, skin, d, wrist, u, v):
    """Check the arm before opening the sculpt."""
    # An arm assembled from panels can have two copies of the same edge.
    _, keep, which = np.unique(p, axis=0, return_index=True, return_inverse=True)
    index = np.full(max(int(f.max()), int(skin.max()))+1, -1, "i4"); index[skin] = keep[which.ravel()]
    at = np.flatnonzero(index[f[:, 0]] >= 0); tri = index[f[at]]
    use = (tri.min(1) >= 0) & (d[tri].max(1) >= 0)
    axis = np.stack((u, -v), 1)
    arm = ring(tri[use], p-wrist, d, axis)
    if arm: return at[use], arm, axis, skin[index[skin]]


def plan(opening, skin, g, wrist, down):
    """Open the hand and lace the rims together. Keep all indices outside the wrist."""
    at, arm, axis, shared = opening
    height = g.start+.35-(g.p-wrist) @ down
    hand = ring(g.f, g.p-wrist, height, axis)
    if not hand: return
    def sew(top, base, ids):
        return [arm[-1](skin, top), hand[-1](ids, base), ids[g.f[(height[g.f] < 0).all(1)]]]
    return at, arm, hand, sew, shared


def lace(a, x, b, y):
    """Advance each edge opposite the nearest point of the other row."""
    def ordered(angle, ids):
        i = np.argsort(angle); t = angle[i]
        mid = t+.5*((np.roll(t, -1)-t)%(2*np.pi))
        first = np.argmin(mid%(2*np.pi))
        return np.roll(mid%(2*np.pi), -first), np.roll(ids[i], -first)
    a, x = ordered(a, x); b, y = ordered(b, y)
    upper = np.argsort(np.r_[a, b]) < len(x)
    i = x[np.cumsum(upper)%len(x)]; j = y[np.cumsum(~upper)%len(y)]
    return np.c_[np.roll(i, 1), np.where(upper, i, j), np.roll(j, 1)]


def band(o, p, surface, k, g, skin, down, wrist, foot, base, grid, sleeve):
    """Sample both sides around the wrist. Fade into the same section on a bare arm."""
    colour, normal, seen = o["colour"], o["n"], o["seen"]; own = seen["own"]
    u = unit(np.cross(down, g.palm)[None])[0]; axis = np.stack((u, np.cross(down, u)))
    def section(ids):
        q = p[ids]/k-wrist; xy = q @ axis.T
        return np.arctan2(xy[:, 1], xy[:, 0]), q @ down, np.linalg.norm(xy, axis=1)
    def values(ids):
        shine = surface[ids, 4]; kind = np.floor(shine*.5)
        light = own[ids, 0, 1:].copy()
        light[light[:, 0] == -127, 0] = 0  # -127 means no lamp, not the strongest one
        return np.c_[section(ids)[2], normal[ids], colour[ids], kind, shine-2*kind, light,
                     own[ids, 1:2].reshape(len(ids), -1)]
    def lay(ids, data):
        normal[ids], colour[ids] = unit(data[:, 1:4]), data[:, 4:7]
        surface[ids, 4] = 2*np.rint(data[:, 7])+data[:, 8]
        own[ids, 0, 1:] = np.rint(data[:, 9:12])
        if own.shape[1] > 1: own[ids, 1] = np.rint(data[:, 12:])
    def sample(ids, sharp=100):
        angle, t, _ = section(ids); data = np.c_[t, values(ids)]
        def at(a):
            h = np.exp(sharp*(np.cos(a[:, None]-angle)-1))
            return (h @ data)/h.sum(1, keepdims=True)
        return at
    a, t, _ = section(foot); b, end, _ = section(base)
    height = (g.p-wrist) @ down-end.mean()
    near = g.at[(height > 0) & (height < 1.3)]
    if sleeve:
        # Cloth and skin meet in space only. The shadow reaches seven millimetres past the lip.
        data = sample(np.r_[base, near], 20)(a)[:, 1:]
        data[:, 1:4] = normal[foot]; lay(foot, data)
    left, right = sample(foot), sample(base)
    # Soften the cut itself too, or each short edge leaves a stripe down the strip.
    ids = np.r_[base, near]
    if not sleeve:
        height = (p[skin]/k-wrist) @ down
        ids = np.r_[ids, foot, skin[(height < t.mean()) & (height > t.mean()-1.3)]]
    angle, along, _ = section(ids)
    def between(angle, along):
        x, y = left(angle), right(angle)
        w = smooth(x[:, 0], y[:, 0], along) if sleeve else smooth(t.mean()-1.3, end.mean()+1.3, along)
        return x[:, 1:]+w[:, None]*(y[:, 1:]-x[:, 1:])
    fade = smooth(.7 if sleeve else 1.3, 0, np.maximum(t.mean()-along, along-end.mean()))
    old = values(ids)
    data = old+fade[:, None]*(between(angle, along)-old)
    if not sleeve: p[ids] += k*(np.c_[np.cos(angle), np.sin(angle)] @ axis)*(data-old)[:, :1]
    lay(ids, data)
    rows, size = grid.shape
    angles = (np.arange(size)+.5*(np.arange(rows)[:, None]%2))*2*np.pi/size
    z = left(angles.ravel())[:, 0].reshape(grid.shape)
    z += (end.mean()-z)*np.arange(1, rows+1)[:, None]/(rows+1)
    seen[grid] = seen[base[0]]
    phi = angles.ravel(); data = between(phi, z.ravel())
    p[grid.ravel()] = k*(wrist+np.outer(z, down)+(np.c_[np.cos(phi), np.sin(phi)] @ axis)*data[:, :1])
    lay(grid.ravel(), data)
    if sleeve:
        ids = np.r_[foot, grid.ravel(), base, near]
        angle, along, _ = section(ids)
        colour[ids] *= (.38+.62*smooth(0, .8, along-left(angle)[:, 0]))[:, None]
    edges = [(a, foot), *zip(angles, grid), (b, base)]
    return [lace(*x, *y) for x, y in zip(edges, edges[1:])]


def hem(o, p, surface, k, g, skin, across, down, d, source, rest, planned, wrist):
    """A bare wrist shares one strip of skin. Turn a sleeve over a lip first."""
    _, arm, hand, sew, shared = planned; rim, pair, w, angle, _ = arm
    if (shared != skin).any():
        index = np.arange(len(p), dtype="u4"); index[skin] = shared
        o["f"][:] = index[o["f"]]
    n, m = len(rim), len(hand[0]); colour = o["colour"]; seen = o["seen"]; own = seen["own"]
    top, base = rest[:n], rest[n:n+m]; foot = top
    for ids, border, (points, edges, share, *_) in ((skin, top, arm), (g.at, base, hand)):
        i, j = ids[edges].T
        p[border] = (points+wrist)*k
        def mix(q): return q[i]+share*(q[j]-q[i])
        o["n"][border] = unit(mix(o["n"])); colour[border] = mix(colour)
        surface[border, 4] = surface[i, 4]
        seen[border] = seen[i]; seen["face"][border] = 0
        own[border] = np.rint(own[i]+share[:, :, None]*(own[j].astype(float)-own[i]))
        own[border, 0, 0] = -127
    faces = sew(top, base, g.at)
    if source is not None:
        way = unit(across); tree = cKDTree(way[source])
        def dye(q):
            far, near = tree.query(q, 8)
            weight = np.exp(-((far-far[:, :1])/.06)**2)
            return np.einsum("ij,ijk->ik", weight, colour[skin[source]][near])/weight.sum(1, keepdims=True)
        high = (d < 0) & (d > -1.2); cloth = skin[high]
        colour[cloth] += (dye(way[high])-colour[cloth])*smooth(-1.2, -.55, d[high])[:, None]
        i, j = pair.T; out = unit(across[i]+w*(across[j]-across[i]))
        lip, lining, foot = rest[n+m:4*n+m].reshape(3, n)
        normal = o["n"][top]
        p[cloth] += k*.1*way[high]*smooth(-1.2, -.15, d[high])[:, None]
        p[lip], p[lining] = p[top]+k*(.07*out+.045*down), p[top]-k*(.1*down+.16*out)
        p[top] += k*.1*out; p[foot] = p[lining]
        o["n"][top], o["n"][lip], o["n"][lining] = unit(normal+.25*down), unit(.45*normal+down), unit(down-out)
        colour[top] = dye(out); colour[lip] = .84*colour[top]; colour[lining] = .42*colour[top]
        thread = skin[source][tree.query(out)[1]]
        seen[top] = seen[thread]
        seen[lip] = seen[lining] = seen[top]
        surface[top, 4] = surface[lip, 4] = surface[lining, 4] = surface[thread, 4]
        cloth = np.r_[cloth, top, lip, lining]
        surface[cloth, 4] %= 2; seen["face"][cloth] = 0; own[cloth, 0, 0] = -127
        seen[foot] = seen[base[0]]; o["n"][foot] = normal
        order = np.argsort(angle)
        for x, y in ((top[order], lip[order]), (lip[order], lining[order])):
            faces.extend((np.c_[x, np.roll(x, -1), y], np.c_[np.roll(x, -1), np.roll(y, -1), y]))
    grid = rest[-np.prod(g.grid):].reshape(g.grid)
    return np.vstack(faces+band(o, p, surface, k, g, skin, down, wrist, foot, base, grid, source is not None))
