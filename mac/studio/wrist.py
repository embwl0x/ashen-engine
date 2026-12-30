"""What goes all round a bare wrist stays with the forearm when the hand turns."""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter
from scipy.spatial import cKDTree

from . import cuff

LOWEST = .7                                         # a watch reaches down to here, just before the skin begins to bend. Any higher bares a long wrist


def stitching(line, side, tree, turns, seen, pictures):
    """A fine pale thread can lie just outside the dark step and between mesh points."""
    z = line[:, None]-side*np.arange(-2, 9)*.05
    a = np.repeat(turns, z.shape[1])
    far, at = tree.query(np.c_[2.4*np.cos(a), 2.4*np.sin(a), z.ravel()], 8)
    w = np.exp(-((far-far[:, :1])/.11)**2)
    w /= w.sum(1, keepdims=True)
    rgb = np.zeros((len(a), 3))
    for j in np.flatnonzero(seen["face"].any(0)):
        image = pictures[j]
        share = (w*seen["face"][at, j]).sum(1)/255
        use = share > 0
        uv = np.einsum("ij,ijk->ik", w[use], seen["at"][at[use], j])
        xy = (uv[:, ::-1]/65535*2-.5)*image.shape[:2]-.5
        for k in range(3):
            rgb[use, k] += share[use]*map_coordinates(image[:, :, k], xy.T, output=float, order=1, mode="nearest")
    rgb = rgb.reshape(len(line), -1, 3)
    peak = (rgb[:, 2:-2]-np.maximum(rgb[:, :-4], rgb[:, 4:])).max(2)
    outside = np.where(peak.max(1) > 3, (peak.argmax(1)+1)*.05, 0)
    return gaussian_filter1d(median_filter(line-side*outside, 7, mode="wrap"), 1.2, mode="wrap")


def edges(c, t, angle, seen=None, pictures=()):
    """Look across both edges together. Allow a patterned strip between two stretches of the same skin."""
    turns = np.arange(24)*np.pi/12; levels = np.arange(-76, 34)*.1
    def wrap(a, z): return np.c_[2.4*np.cos(a), 2.4*np.sin(a), z]
    grid = wrap(np.repeat(turns, len(levels)), np.tile(levels, len(turns)))
    tree = cKDTree(wrap(angle, t))
    far, at = tree.query(grid, 9)
    colour = np.median(c[at], 1).reshape(len(turns), -1, 3).astype(float)
    i, j = np.triu_indices(len(levels), 6)
    use = (i >= 7) & (j+7 < len(levels)) & (j-i <= 60)
    i, j = i[use], j[use]
    total = np.pad(np.concatenate((colour, (colour**2).sum(2, keepdims=True)), 2).cumsum(1), ((0, 0), (1, 0), (0, 0)))
    def mean(a, b): return (total[:, b]-total[:, a])/(b-a)[None, :, None]
    above, below = mean(i-7, i)[:, :, :3], mean(j, j+7)[:, :, :3]
    strip = mean(i, j); middle = strip[:, :, :3]
    norm = lambda x: np.linalg.norm(x, axis=2)
    size = np.maximum(.04, norm((above+below)/2))
    spread = np.maximum(0, strip[:, :, 3]-norm(middle)**2)
    change = np.sqrt(spread+np.minimum(norm(middle-above), norm(middle-below))**2)/size
    skin = norm(above-below)/size
    agree = (skin < .25) & (change > .15) & (change > skin)
    good = (agree.sum(0) >= 16) & (np.median(change, 0) > .2)
    if not good.any(): return
    jump = (norm(mean(i, i+4)[:, :, :3]-above)+norm(mean(j-4, j)[:, :, :3]-below))/(2*size)
    score = (np.minimum(change, .36)+.5*np.minimum(jump, .36)-.2-.45*np.minimum(skin, .36)).mean(0)
    best = np.argmax(np.where(good, score*np.sqrt(j-i), -1))
    lo, hi = i[best], j[best]
    if (far[:, 0].reshape(len(turns), -1)[:, lo-7:hi+7] > .4).any(): return
    # Keep the broad limits for painting out the whole band, including its shadow.
    step = norm(colour[:, 4:]-colour[:, :-4])
    def tilt(k):
        off = np.arange(-5, 6)
        votes = step[:, k-2+off]
        y = .1*off[votes.argmax(1)]
        x = np.c_[np.cos(turns), np.sin(turns)]
        return np.c_[np.cos(angle), np.sin(angle)] @ (x.T @ y/12)
    a, b = tilt(lo), tilt(hi)
    middle = (levels[lo]+levels[hi]+a+b-.1)/2
    half = np.clip(levels[hi]-levels[lo]+b-a, .6, 6.)/2
    # Find the colour steps separately round the wrist. Favour steps away from
    # the neighbouring skin over a bright thread in the middle of the strap.
    turns = np.arange(96)*np.pi/48
    start, end = levels[lo]-.05, levels[hi]-.05
    z = np.arange(start-.95, end+.95, .05)
    grid = wrap(np.repeat(turns, len(z)), np.tile(z, len(turns)))
    far, at = tree.query(grid, 8)
    weight = np.exp(-((far-far[:, :1])/.11)**2)
    rgb = np.einsum("ij,ijk->ik", weight/weight.sum(1, keepdims=True), c[at]).reshape(len(turns), -1, 3)
    jump = norm(rgb[:, 4:]-rgb[:, :-4])
    def rim(k, side):
        d = (z-k)*side
        off = norm(rgb-rgb[:, d < -.45].mean(1, keepdims=True))
        d = d[2:-2]
        step = jump+.35*side*(off[:, 4:]-off[:, :-4])
        votes = np.where((d >= -.35) & (d < .45*(end-start)), step, -1)
        edge = z[2:-2][votes.argmax(1)]
        line = gaussian_filter1d(median_filter(edge, 5, mode="wrap"), 1.15, mode="wrap")+side*.035
        if len(pictures): line = stitching(line, side, tree, turns, seen, pictures)
        return np.interp(angle, turns, line, period=2*np.pi)
    return middle-half, middle+half, rim(start, 1), rim(end, -1)


def lift(f, skin, p, c, t, across, axis, down, seen=None, pictures=()):
    """Keep the actual triangles between the two cuts. Make skin for the hand to meet before fitting it."""
    x, y = (across @ axis).T; angle = np.arctan2(y, x)
    limits = edges(c, t, angle, seen, pictures)
    if limits is None: return
    lo, hi, start, end = limits
    index = np.full(max(int(f.max()), int(skin.max()))+1, -1, "i4"); index[skin] = np.arange(len(skin))
    tri = index[f[index[f[:, 0]] >= 0]]; tri = tri[tri.min(1) >= 0]
    inside = (t > start) & (t < end)
    faces = [tri[inside[tri].all(1)]]; rims = []; pairs = []; weights = []
    ids = np.arange(len(t)); first = len(t)
    for d in (start-t, t-end):
        ring = cuff.cut(tri, d)
        if not ring: return
        pair, share, left, right, clip = ring
        # A buckle can turn back on itself. Follow the cut round one closed loop.
        if len(np.unique(left)) != len(pair): return
        after = right[left.argsort()]
        place = after[0]
        for _ in range(len(pair)-1):
            if place == 0: return
            place = after[place]
        border = first+np.arange(len(pair)); first += len(pair)
        faces.append(clip(ids, border)); rims.append(border[np.c_[left, right]])
        pairs.append(pair); weights.append(share)
    # A pinched fold in the pictures can bring four faces to one edge.
    faces = np.vstack(faces)
    pair, count = np.unique(np.sort(np.c_[faces.ravel(), np.roll(faces, 1, 1).ravel()], 1), axis=0, return_counts=True)
    if (count == 1).sum() != sum(map(len, rims)): return
    if (count > 2).any():
        i, j = pair[count > 2].T
        merge = np.arange(faces.max()+1); merge[j] = i
        faces = merge[faces]; faces = faces[(faces != np.roll(faces, 1, 1)).all(1)]
    used, which = np.unique(faces, return_inverse=True)
    if not np.isin(np.vstack(rims), used).all(): return
    copy = used[used < len(t)]
    if not inside[copy].all(): return
    rims = [np.searchsorted(used, row) for row in rims]
    faces = which.reshape(-1, 3)
    i, j = np.vstack(pairs).T; share = np.vstack(weights)
    shell = np.vstack((p[copy], p[i]+share*(p[j]-p[i])))
    shell -= max(0., end.max()-LOWEST)*down
    # Interpolate clean sections at the same angle, leaving the outline of the palm out of the wrist.
    at = np.flatnonzero((t > lo-.35) & (t < hi+.35))
    above, below = ((d > .35) & (d < .95) for d in (lo-t, t-hi))
    if min(above.sum(), below.sum()) < 40: return
    def section(near):
        w = np.exp(90*(np.cos(angle[at, None]-angle[near])-1))
        return w @ np.c_[np.hypot(x[near], y[near]), c[near]]/w.sum(1, keepdims=True)
    a, b = section(above), section(below)
    w = np.clip((t[at]-lo[at])/(hi[at]-lo[at]), 0, 1)[:, None]
    data = a+w*(b-a)
    raised = np.hypot(x[at], y[at])-data[:, 0]
    p[at] -= cuff.unit(across[at])*raised[:, None]
    clean = np.flatnonzero(above | below)
    thread = skin[clean[cKDTree(p[clean]).query(p[at])[1]]]
    return SimpleNamespace(p=shell, f=faces, rims=rims, copy=skin[copy], cut=(skin[i], skin[j], share),
                           skin=skin[at], thread=thread, under=p[at], colour=data[:, 1:],
                           axis=axis, centre=(p[clean]-across[clean]).mean(0))


def transfer(b, o, p, surface, k):
    """Cut the photographs at the same fraction of each edge as the mesh."""
    top, back = b.at.reshape(2, -1)
    i, j, w = b.cut
    edge = top[len(b.copy):]
    seen = o["seen"]
    for a in (o["colour"], o["n"], surface, seen):
        a[top[:len(b.copy)]] = a[b.copy]
    for a in (o["colour"], o["n"], surface):
        a[edge] = a[i]+w*(a[j]-a[i])
    # coreTold packs the skin fraction and the light into one number.
    shine = surface[:, 4]; skin = np.floor(shine[i]*.5)+w[:, 0]*(np.floor(shine[j]*.5)-np.floor(shine[i]*.5))
    shine[edge] += 2*(np.rint(skin)-skin)
    o["n"][edge] = cuff.unit(o["n"][edge])
    for key in seen.dtype.names:
        a = seen[key]
        weight = w if a.ndim == 2 else w[:, :, None]
        a[edge] = np.rint(a[i]+weight*(a[j].astype(float)-a[i]))
    # The low bits mark stretched armpit skin. A wrist never needs that blend.
    seen["see"][edge, :4] &= 254
    for a in (o["colour"], o["n"], surface, seen):
        a[back] = a[top]
        a[b.skin] = a[b.thread]
    p[b.skin], o["colour"][b.skin] = b.under*k, b.colour
    seen["face"][b.skin] = 0
    seen["own"][b.skin, 0, 0] = -127


def wear(b, o, p, k, wrist, down, arm):
    """Fit the lining to the finished wrist. Turn both edges in to meet it."""
    def section(q):
        xy = (q-b.centre) @ b.axis
        return np.c_[2.4*cuff.unit(xy), (q-wrist) @ down], np.linalg.norm(xy, axis=1)
    here, radius = section(p[arm]/k); there, old = section(b.p)
    far, i = cKDTree(here).query(there, 20)
    w = np.exp(-((far-far[:, :1])/.2)**2)
    r = (radius[i]*w).sum(1)/w.sum(1)
    out = there[:, :2] @ b.axis.T/2.4
    top, back = b.at.reshape(2, -1)
    p[back] = k*(b.p+(r+.08-old)[:, None]*out)
    # Only the lining follows the skin. Widen the whole outer piece together.
    scale = max(1., np.max((r+.15)/old))
    p[top] = k*(b.p+(scale-1)*old[:, None]*out)
    o["n"][back] = -out
    faces = [top[b.f], back[b.f[:, ::-1]]]
    for row, sign in zip(b.rims, (-1, 1)):
        a, z = row.T
        faces.extend((np.c_[top[z], top[a], back[z]], np.c_[top[a], back[a], back[z]]))
        for edge in (top[a], back[a]): o["n"][edge] = cuff.unit(o["n"][edge]+sign*down)
    return np.vstack(faces)
