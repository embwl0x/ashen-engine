"""A real hand for a figure from pictures. Outlines leave a mitten there, so it takes the sculpted hand in graft.npz,
as long and as wide as the pictures show it, with their colours, and with the joints and the grip of that hand."""
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import cuff, daylit, kit, wrist as worn
from .bones import Limb, smooth, split
from .muscles import CHANGE
from .photo_hands import DIGITS, unit
from .steps import spin

HINGE = 1.8                                         # where the sculpt itself turns, in its own centimetres: at its crease, just before the thumb
BEND = 2.3                                          # and how far the skin shares that turn, to both sides
ALONE = 3.2, 4.2                                    # from here on each point turns about itself


@cache
def mesh(left):
    """Centimetres, x towards the thumb, y out of the palm, z along the hand."""
    prefix = "left_" if left else ""
    with np.load(Path(__file__).with_suffix(".npz")) as z:
        return z[prefix+"p"].astype(float), z[prefix+"t"].astype(np.int64)


@cache
def whole(left=False):
    """Only a wrist that can be sewn needs the weights and the eight folds per finger."""
    p, t = mesh(left)
    prefix = "left_" if left else ""
    with np.load(Path(__file__).with_suffix(".npz")) as z:
        m = SimpleNamespace(p=p, t=t, **{k: z[prefix+k] for k in ("joints", "keys", "w", "tone", "light", "shape_at", "shape_go", "shape_of")})
    m.joints, m.keys, m.w = (v.astype(float) for v in (m.joints, m.keys, m.w))
    m.light = m.light.astype(float)/60
    m.tone = m.tone.astype(float)
    return m


def normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2); g = np.cross(b-a, c-a); n = np.zeros_like(p)
    for k in f.T: np.add.at(n, k, g)
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


@cache
def relief(left):
    """Light on the back of the hand: more on knuckles and cords, less between them. Painted skin has its blood there."""
    m = whole(left); n = normals(m.p, m.t)
    at = np.flatnonzero((n[:, 1] < -.3) & (m.w[:, 0] > .02))
    near, few = m.p[::6], n[::6]
    far, i = cKDTree(near).query(m.p[at], 160, distance_upper_bound=1.4)
    i = np.minimum(i, len(near)-1)
    w = np.exp(-(far/.7)**2)*(np.einsum("ijk,ik->ij", few[i], n[at]) > .3)
    mean = np.einsum("ij,ijk->ik", w, near[i])/w.sum(1, keepdims=True)
    high = np.einsum("ij,ij->i", m.p[at]-mean, n[at])-.045
    light = np.ones(len(m.p))
    light[at] = np.exp(1.5*np.clip(high, -.11, .11)*smooth(-.3, -.7, n[at, 1])*smooth(.02, .5, m.w[at, 0]))
    return light


def pigment(tone, colour, warm, light):
    """Carry the sculpt's ratios, with the mean measured on this hand. Preserve hue on painted skin."""
    if not warm: tone = (light*(tone @ [.5, .35, .15])**1.2)[:, None]
    colour = colour.mean(0)*tone/tone.mean(0)
    return colour/np.maximum(colour.max(1, keepdims=True)/.97, 1)


def complexion(o, p, surface, g):
    """Match the cheeks and forehead. Leave room for coreSwing even on the bright side of a closing thumb."""
    piece = o["piece"]; own = o["seen"]["own"]
    at = np.flatnonzero((piece == 0) & (own[:len(piece), 0, 1] > 0))
    if len(at) < 40: return
    x, _, z = p[at].T
    x = abs(x-np.median(x))/max(np.ptp(x), 1e-6); z = (z-z.min())/max(np.ptp(z), 1e-6)
    cheek = (x > .11) & (x < .28) & (z > .32) & (z < .5)
    brow = (x < .22) & (z > .72) & (z < .85)
    shine = np.floor(surface[at, 4]*.5)/31
    at = at[(cheek | brow) & (o["n"][at, 1] < -.7) & (shine > .75)]
    if len(at) < 40: return
    each = (int(o.get("swing", 0)) >> np.arange(0, 24, 8) & 255)/64
    face = o["colour"][at]; calm = np.percentile(face, 93, axis=0)
    if each.any() and own.shape[1] > 1:
        front = -own[at, 1, 1:3].sum(1)/127
        face = face*np.exp(np.clip(front, -.7, .3)[:, None]*each)
    calm = np.minimum(calm, np.percentile(face, 93, axis=0))
    limit = np.maximum(calm, 1e-6)
    # One exposure for the whole hand, never a channel at a time, or pale pads turn grey beside pink creases.
    lit = np.percentile(g.colour, 97, axis=0)
    colour = g.colour*min(1., face.mean()/max(lit.mean(), 1e-6))
    # Leave the bottom of a crease at the sculpt's exposure.
    colour += (g.colour-colour)*smooth(.55, .2, (colour/limit).max(1))[:, None]
    high = (colour/limit).max(1)
    g.colour = colour/(1+high[:, None]**4)**.25
    # Keys on one finger interpolate, keys on different fingers add in log light.
    total = np.zeros(len(high))
    for finger in g.folds:
        most = np.zeros_like(total)
        for _, i, _, light in finger: np.maximum.at(most, i, light)
        total += most
    room = np.log(limit/np.maximum(g.colour, 1e-8)).min(1)/max(1., each.max())
    share = np.clip(room/np.maximum(total, 1e-8), 0, 1)
    for finger in g.folds:
        for _, i, _, light in finger: light -= np.maximum(light, 0)*(1-share[i])


def fitted(q, wrist, down, palm, side, arm_skin, edge):
    """Lay it on a mitten. Everything is in the centimetres of the pictures."""
    # Use one scale throughout the hand. A wider finger spacing with the same turns misses the thumb.
    far = np.linalg.norm(q-wrist, axis=1)
    tip = q[far > .97*far.max()].mean(0)
    along = unit(.2*down+.8*unit(tip-wrist))
    palm = unit(palm-along*(palm @ along))
    index = np.cross(palm, along)*side
    F = np.column_stack((index, palm, along)); z = (q-wrist) @ F
    reach = z[:, 2].max(); band = z[(z[:, 2] > .45*reach) & (z[:, 2] < .58*reach)]
    if len(band) < 40 or not 4 < np.ptp(band[:, 0]) < 13 or np.ptp(band[:, 1]) > 8: return
    start = -.6 if edge is None else max(-.6, edge)
    level = F.T @ down; high = lambda q: q @ level
    ring = (arm_skin-wrist) @ F
    at = ring[np.abs(high(ring)-start) < .4, :2]
    if len(at) < 40: return
    points, triangles = mesh(side > 0)
    scale = reach/points[:, 2].max()
    p = points*scale
    # Fit the heel to the measured outline, leaving the thumb and the pads free.
    keep = high(p) > start-.6
    near = np.abs(high(p)-start) < .5
    if near.sum() < 10: return
    turns = np.linspace(-np.pi, np.pi, 25)
    def outline(q):
        radius, way = np.hypot(*q.T), np.arctan2(q[:, 1], q[:, 0])
        weight = np.exp(40*(np.cos(way[None]-turns[:, None])-1))
        return weight @ radius/np.maximum(weight.sum(1), 1e-9)
    centre = lambda a: (a.min(0)+a.max(0))/2
    c0, c1 = centre(p[near, :2]), centre(at)
    a = p[:, :2]-c0; r, way = np.hypot(*a.T), np.arctan2(a[:, 1], a[:, 0])
    mine = np.interp(way, turns, outline(a[near]))
    theirs = np.interp(way, turns, outline(at-c1))
    free = smooth(1.25, 1.8, r/np.maximum(mine, .1))*smooth(start+.2, start+1.8, high(p))
    fade = smooth(start+4.5, start, high(p))*(1-free)
    size = np.clip(theirs/np.maximum(mine, .1), .7, 1.4)
    size += ((theirs-(.12 if edge is not None else 0))/np.maximum(r, .1)-size)*smooth(start+1.2, start+.1, high(p))
    # The joint in an arm from pictures need not lie in its middle. The whole hand sits on the middle, with its heel
    # and its fingers: a move that runs out along the palm leaves a slanting wrist without a heel, and a long hand.
    p[:, :2] += a*((size-1)*fade)[:, None]+c1-c0
    f = triangles[keep[triangles].all(1)]
    ids, f = np.unique(f, return_inverse=True); f = f.reshape(-1, 3)
    if np.linalg.det(F) < 0: f = f[:, ::-1]
    return SimpleNamespace(p=p[ids] @ F.T+wrist, f=f, ids=ids, F=F, scale=scale, palm=palm, start=start, wrist=F[:, :2] @ (c1-c0)+wrist)


def finish(g, colour, wrist, down, arm_skin, arm_colour, hem, warm):
    """Bring the sculpt into this wrist frame, including the turns and the residuals after skinning."""
    F, ids, scale, start = g.F, g.ids, g.scale, g.start
    made = whole(np.linalg.det(F) > 0)
    world, w = g.p, made.w[ids]
    height = (world-wrist) @ down
    g.n = normals(world, g.f)
    colour = pigment(made.tone[ids], colour, warm, relief(np.linalg.det(F) > 0)[ids])
    if not hem:
        at = np.flatnonzero(height < start+3.5)
        far, i = cKDTree(arm_skin).query(world[at], 40)
        h = np.exp(-(far/np.maximum(far[:, :1]+.2, .25))**2)
        skin = np.einsum("nkj,nk->nj", arm_colour[i], h)/h.sum(1, keepdims=True)
        colour[at] += (skin-colour[at])*smooth(start+3.5, start+.2, height[at])[:, None]
    # The cut through the heel shares its entire turn with the arm, even under the thumb.
    fade = smooth(start+.35, start+1.65, height)
    w[:, 1:] *= fade[:, None]; w[:, 0] = 1-w[:, 1:].sum(1)
    # Rotations are axial vectors. Displacements are ordinary vectors.
    axial = F*np.sign(np.linalg.det(F))
    keys = made.keys @ axial.T
    fan = np.outer([18., 17., 1.3, -4.9, -15.5], axial[:, 1])
    slot = np.full(len(made.p), -1); slot[ids] = np.arange(len(ids))
    there = slot[made.shape_at]; folds = []
    for d, turns in enumerate(keys):
        axis = unit(turns[-1, 1]); rows = []
        for u in range(1, len(turns)):
            m = (made.shape_of[:, 0] == d) & (made.shape_of[:, 1] == u) & (there >= 0)
            a = there[m]
            rows.append((turns[u, 1] @ axis, a, (made.shape_go[m]*(scale*fade[a, None])) @ F.T, made.light[m]*fade[a]))
        folds.append(rows)
    g.w, g.folds, g.colour = w, folds, colour
    g.joints, g.keys, g.fan = made.joints*scale @ F.T+g.wrist, keys, fan
    g.hinge = g.wrist+HINGE*scale*down      # an arm in pictures ends at its watch or its sleeve, a hand turns further on
    recentred(g, g.hinge, down)


def recentred(g, wrist, down):
    """The archive's folds take every skin point as its own centre. Near the wrist the centre is the wrist, and the ball
    of the thumb reaches down there: its folds bring back what the other centre takes away."""
    height = (g.p-wrist) @ down; away = (g.p-wrist)*(1-smooth(*ALONE, height))[:, None]
    for d, rows in enumerate(g.folds):
        own = g.w[:, 1+3*d:4+3*d]
        at = np.flatnonzero((own.sum(1) > .002) & (height < ALONE[1]))
        if not len(at): continue
        w = np.column_stack((1-own[at].sum(1), own[at])); slot = np.full(len(g.p), -1)
        for u, (stop, ids, go, light) in enumerate(rows, 1):
            R = [np.eye(3)]
            for turn in g.keys[d, u]: R.append(R[-1] @ spin(turn))
            q = Rotation.from_matrix(R).as_quat(); q *= np.where(q[:, 3:] < 0, -1, 1)
            Q = Rotation.from_quat(w @ q)
            back = Q.inv().apply(np.einsum("nb,bij,nj->ni", w, np.array(R), away[at]))-away[at]
            every = np.union1d(ids, at); slot[every] = np.arange(len(every))
            shift, lit = np.zeros((len(every), 3)), np.zeros(len(every))
            shift[slot[ids]] = go; lit[slot[ids]] = light; shift[slot[at]] += back
            rows[u-1] = stop, every, shift, lit


def slender(g, wrist, down):
    """How many times slimmer than a forearm each place is, in thirds of a power of two."""
    girth = np.r_[2.2, 1.5, 1., .85, np.tile([.85, .78, .7], 4)]
    thin = np.log2(3.4/(g.w/g.w.sum(1, keepdims=True) @ girth))/3
    return np.clip(thin, 0, 1)*smooth(g.start+.5, g.start+4., (g.p-wrist) @ down)


def warmth(colours, face, wrist):
    """A striped glove can have exactly the average colour of a face. Count individual matches."""
    hue = lambda c: c/np.maximum(c.sum(-1, keepdims=True), 1e-5)
    samples = hue(colours); coloured = np.ptp(samples, axis=1) > .06
    if np.median(np.linalg.norm(samples-np.median(samples, 0), axis=1)) <= .01: return 0.
    head = None
    for region in (face, wrist):
        if len(region) < 40: continue
        ref = np.median(hue(region), 0)
        if region is face: head = ref
        elif head is not None and np.linalg.norm(ref-head) > .14: continue
        if np.ptp(ref) < .04: continue
        match = coloured & (np.linalg.norm(samples-ref, axis=1) < .14)
        if match.mean() > .8: return 1. if ref[0] > max(ref[1], ref[2]) else .25
    return 0.


def slimmed(across, t, thumb, palm, side, reach, room):
    """No picture looks along the edge of a hand, so an arm from pictures comes out round and too thick there. Bring it
    down to the flat wrist the sculpt has, over the last eight centimetres. `room` is what a sleeve needs."""
    points, _ = mesh(side > 0); points = points*reach/points[:, 2].max()
    ring = points[abs(points[:, 2]+.3) < .5, :2]; ring = ring-(ring.min(0)+ring.max(0))/2
    xy = across @ np.stack((thumb, palm), 1); near = (abs(t+.6) < .5) & (np.hypot(*xy.T) < 5)
    if min(len(ring), near.sum()) < 24: return across
    turns = np.linspace(-np.pi, np.pi, 49)
    def outline(q):
        weight = np.exp(40*(np.cos(np.arctan2(q[:, 1], q[:, 0])[None]-turns[:, None])-1))
        return weight @ np.hypot(*q.T)/np.maximum(weight.sum(1), 1e-9)
    size = np.clip((outline(ring)+room)/np.maximum(outline(xy[near]), .1), .65, 1)
    size = np.interp(np.arctan2(xy[:, 1], xy[:, 0]), turns, size)
    return across*(1+(size-1)*smooth(-8, -.6, t)*smooth(5.5, 4.5, np.hypot(*xy.T)))[:, None]


def mitten(s, o, p, j, owner, face):
    """Only an isolated hand on a measured wrist. Do not cut through anything held in it."""
    k = s.scale; l = s.limbs[j]; piece = o["piece"]; wrist = l.joints[2]/k
    down = unit(l.joints[2]-l.joints[1]); palm = s.palms[l.name]
    ids = np.flatnonzero((piece == 2) & (owner == j))
    if len(ids) < 4000 or not np.isfinite(palm).all(): return
    along = (p[ids]/k-wrist) @ down
    if along.min() < -6: skin, ids = ids[along <= 3.4], ids[along > 3.4]
    else: skin = np.flatnonzero(((piece == 0) | (piece == 5)) & (owner == j))
    if len(ids) < 4000: return
    hand = p[ids]/k-wrist; t = hand @ down
    if not 12 < t.max() < 23 or t.min() < -1 or np.linalg.norm(hand-np.outer(t, down), axis=1).max() > 10: return
    skin = skin[np.linalg.norm(p[skin]/k-wrist, axis=1) < 9]
    q = p[skin]/k-wrist; t = q @ down; beside = q-np.outer(t, down)
    near = abs(t) < .4
    if near.sum() < 24 or (t < -3).sum() < 40 or not (t > 0).any(): return
    u = unit(np.cross(down, palm)); v = np.cross(u, down)
    xy = beside[near] @ np.stack((u, v)).T; width = np.ptp(xy, 0)
    if width.min() < 2 or width.max() > 9: return
    across = beside-(xy.min(0)+width/2) @ np.stack((u, v))
    c, colours = o["colour"][skin], o["colour"][ids]
    sleeve, tone = np.median(c[t < -3], 0), np.median(colours, 0)
    way = tone-sleeve; edge = cut = None; bare = skin
    if np.linalg.norm(way) > .5*np.linalg.norm(tone):
        cloth = (c-sleeve) @ way < .35*(way @ way)
        bare = skin[~cloth]
        if len(bare) < 40: return
        edge = np.percentile(t[~cloth], 10)
        if not o["seen"]["own"][skin, 0, 2].any():
            cut = cuff.line(c, t, np.arctan2(across @ v, across @ u), np.linalg.norm(across, axis=1), tone, edge)
        if cut is None or not -3. < edge < 3.4: return
        edge = min(edge, cuff.CREASE)
    warm = warmth(colours, face, o["colour"][bare] if edge is None else ())
    if not warm: return
    own = np.zeros(len(p), bool); own[ids] = True; span = own[o["f"]]
    other = np.flatnonzero(~own)
    nearby = other[np.linalg.norm(p[other]-wrist*k, axis=1) < 25*k]
    if len(nearby) and cKDTree(p[nearby]).query(p[ids[hand @ down > 5]])[0].min() < .35*k: return
    rows = np.flatnonzero(span.all(1)); crossed = np.flatnonzero(span.any(1) & ~span.all(1))
    if len(crossed) and (((p[o["f"][crossed]]/k-wrist) @ down) > 4).any(): return
    side = np.sign(l.joints[0][0]-s.limbs[0].joints[-1][0]) or 1
    warm = warm == 1 and not o["rings"][1] and tone[0] > tone[1] > tone[2]
    d, source = cut if cut is not None else (t+1.8, None)
    slim = slimmed(across, t, np.cross(v*np.sign(v @ palm), down)*side, v*np.sign(v @ palm), side, (hand @ down).max(), .15 if cut else 0.)
    arm_skin = p[skin].astype(float)/k+slim-across; across = slim
    def fit():
        opening = cuff.opening(o["f"], arm_skin, skin, d, wrist, u, v)
        if not opening: return None, None
        g = fitted(p[ids].astype(float)/k, wrist, down, palm, side, arm_skin, edge)
        return g, cuff.plan(opening, skin, g, wrist, down) if g else None
    g, plan = fit()
    if not plan: return
    at, arm, hand, *_ = plan; n, m = len(arm[0]), len(hand[0])
    # Match the spacing just beyond the cut. Reuse the mitten first, as for the sculpt.
    around = np.linalg.norm(np.cross(hand[0], down), axis=1).mean()*2*np.pi
    pitch = np.sqrt(around/max(1, (abs((g.p-wrist) @ down-g.start-.85) < .5).sum()))
    span = g.start+.35-(arm[0] @ down).mean()+(.1 if cut else 0)
    # Keep the same grid (and all the other hand's indices) when fitting to the skin underneath.
    photo = arm_skin.copy()
    band = None if cut else worn.lift(o["f"], skin, arm_skin, c, t, across, np.stack((u, -v), 1), down,
                                      o["seen"][skin], s.coat.pictures if hasattr(s, "coat") else ())
    if band:
        under, seam = fit()
        if seam: g, plan = under, seam
        else: band, arm_skin = None, photo
    g.band, g.arm = band, arm_skin
    g.grid = max(1, round(span/pitch)-1), max(24, round(around/pitch))
    g.extra = max(0, len(g.p)+int(np.prod(g.grid))+(4 if cut else 1)*n+m-len(ids))
    return g, ids, np.r_[rows, at, crossed], skin, bare, across, d, down, warm, source, plan


def bind(s, p, l, g, arm, first, sleeve, piece):
    """The ulna stays with the elbow. Bring in the forearm roll, then bend about the wrist."""
    k = s.scale; elbow, wrist = l.joints[1:3]; down = unit(wrist-elbow); hinge = g.hinge*k
    fore = s.start[s.named[l.name]]+1
    a = np.flatnonzero(((s.bind["bone"] == fore) & (s.bind["weight"] > 0)).any(1))
    t = (p[a]-wrist) @ down/k
    # Finish the roll before the first point that shares the wrist bend.
    roll = smooth(-np.linalg.norm(wrist-elbow)/k, -5.5, t)
    s.bind[a] = split(s.bind[a], (1-roll)[:, None], [fore], first)
    # A separately fitted band can straddle the wrist. Keep the whole piece on the arm.
    things = np.flatnonzero(piece >= kit.FIRST)
    for part in np.unique(piece[things]):
        band = things[piece[things] == part]
        if np.linalg.norm(p[band]-wrist, axis=1).max() > 6*k: continue
        if not np.isin(s.bind["bone"][band, 0], [fore, fore+1]).all(): continue
        s.bind["bone"][band] = [fore, 0, 0, 0]
        s.bind["weight"][band] = [65535, 0, 0, 0]
    at = np.r_[arm, g.at]; t = (p[at]-hinge) @ down/k
    # Share the turn to both sides of the crease, including both layers of a rolled hem. The skin under a watch stays with
    # the forearm. A turn about one place that is shared at another leaves a ball there, and a palm that looks too long.
    bend = smooth(-BEND, BEND, t)
    a = np.flatnonzero(t[:len(arm)] > -5.5-HINGE*g.scale)
    s.bind["bone"][arm[a]] = [fore, fore+1, 0, 0]
    w = np.rint(65535*bend[a]).astype(int)
    s.bind["weight"][arm[a]] = np.c_[65535-w, w, 0*w, 0*w]
    s.bind["middle"][arm[a]] = hinge
    w = np.column_stack((g.w[:, 0]*(1-bend[len(arm):]), g.w))
    w[:, 1] *= bend[len(arm):]
    bones = np.r_[fore, fore+1, first+1+np.arange(15)]
    top = np.argsort(-w, axis=1)[:, :4]
    weights = np.take_along_axis(w, top, 1)
    weights = np.rint(65535*weights/weights.sum(1, keepdims=True)).astype(int)
    weights[:, 0] += 65535-weights.sum(1)
    s.bind["bone"][g.at], s.bind["weight"][g.at] = bones[top], weights
    # The archive's folds are residuals with the skin point itself as centre.
    # Only the wrist needs a common centre, through the whole turn of the cuff. recentred() makes up for it.
    s.bind["middle"][g.at] = hinge+(p[g.at]-hinge)*smooth(*ALONE, t[len(arm):])[:, None]
    if g.band:
        b = g.band.at
        s.bind["bone"][b, 0], s.bind["weight"][b, 0], s.bind["middle"][b] = fore, 65535, wrist

    if sleeve: return ()
    # Two shallow creases across the compressed side of the wrist.
    use = abs(t) < 1.6
    ids, along = at[use], t[use]; folds = []
    across = unit(np.cross(g.palm, down))
    for axis in (across, -across, np.cross(down, across), np.cross(across, down)):
        inside = np.cross(axis, down)
        press = smooth(.1, 1.25, (p[ids]-hinge) @ inside/k)
        fold = press*np.exp(-((abs(along)-.52)/.34)**2)
        ridge = press*np.exp(-(along/.36)**2)
        keep = fold+ridge > .02
        chunk = np.zeros(keep.sum(), CHANGE)
        chunk["at"], chunk["n"][:, 0] = ids[keep], -.11*fold[keep]
        chunk["p"] = np.outer(.012*ridge[keep]-.022*fold[keep], inside*k)
        folds.append((fore+1, axis, chunk))
    return folds


def plans(s, o, p, face):
    """Check each wrist independently, without changing the figure."""
    arms = [j for j, l in enumerate(s.limbs) if l.name in s.palms]
    if len(arms) != 2 or not {"head", "body", "left_leg", "right_leg"} <= s.named.keys(): return
    if (o.get("does") or {}).get("finger_keys") or any(l.kind in ("ulna", "finger") for l in s.limbs): return
    if set(s.palms) != {"left_arm", "right_arm"} or any(len(s.limbs[j].joints) != 4 for j in arms): return
    if any(l.kind in ("wing", "tail") or l.name.split("_")[-1] in (*DIGITS, "ulna", "wing", "tail") for l in s.limbs): return
    piece = o["piece"]
    if not (piece == 2).any() or not len(o["f"]): return
    owner = np.full(len(piece), -1)
    for kind in ((2, 5) if (piece == 5).any() else (0, 2)):
        at = np.flatnonzero(piece == kind)
        if not len(at): continue
        d = np.array([np.linalg.norm(p[at]-s.limbs[j].joints[2], axis=1) for j in arms])
        owner[at] = np.array(arms)[d.argmin(0)]
    for j in arms:
        if any(l.on == s.limbs[j].name for l in s.limbs): continue
        if plan := mitten(s, o, p, j, owner, face): yield j, plan


def onto(s, o, p, surface, face):
    """Reuse the mitten slots so the rest of the pictures still line up."""
    fits = dict(plans(s, o, p, face))
    if not fits: return
    piece, k = o["piece"], s.scale
    first = s.start[-1]; limbs = list(s.limbs); curves, rows = {}, {}
    chunks, wrists = [], []; offset = len(o["acts"]) if o.get("does") else 0
    # All saved indices (face, hair, cloth) stay put.
    next_ = len(p); extra = sum(plan[0].extra for plan in fits.values())
    bands = []
    for g, *_ in fits.values():
        if b := g.band:
            b.at = next_+extra+np.arange(2*len(b.p))
            bands.append(b.at); extra += len(b.at)
    def extend(a): return np.concatenate((a, np.zeros((extra, *a.shape[1:]), a.dtype)))
    p, surface, s.bind = extend(p), extend(surface), extend(s.bind)
    o["n"], o["colour"] = extend(o["n"]), extend(o["colour"])
    if len(o["seen"]) < len(p): o["seen"] = extend(o["seen"][:next_])
    surface[next_:, 5] = -8
    keep = np.ones(len(o["f"]), bool); added = []
    bones = s.bind["bone"]; bones[bones >= first] += 16*len(fits)
    for j, plan in fits.items():
        g, ids, slots, skin, bare, across, d, down, warm, source, hem = plan
        l = s.limbs[j]; wrist = l.joints[2]/k; prefix = l.name.split("_")[0]+"_"
        if b := g.band: worn.transfer(b, o, p, surface, k)
        inside = np.zeros(len(p), bool); inside[skin] = True; f = o["f"][inside[o["f"]].all(1)]
        was = normals(p, f)[skin]; p[skin] = g.arm*k
        o["n"][skin] = cuff.unit(o["n"][skin]+normals(p, f)[skin]-was)
        finish(g, o["colour"][ids], wrist, down, p[skin].astype(float)/k, o["colour"][skin], source is not None, warm)
        points = np.r_[ids, next_:next_+g.extra]; next_ += g.extra
        to = g.at = points[:len(g.p)]; rest = points[len(g.p):]
        # These rows already carry the light in the photographs, including the hollows.
        row = np.zeros((len(to), o["seen"].shape[1]), o["seen"].dtype)
        row["own"][:, 0] = [-127, 68, 0, -26] if warm else np.median(o["seen"]["own"][bare, 0], 0)
        row["own"][:, 0, 0] = -127
        # Light along an outline reaches as far into a finger as a finger is wide.
        if o["rings"][1]: row["own"][:, 0, 1] = -np.rint(126*slender(g, wrist, down))      # -127 in all of it says that no picture saw it
        o["seen"][to] = row
        # In scene light the same face match as on the arm controls the skin's shine.
        flesh = float(warm)
        if warm and len(face):
            complexion(o, p, surface, g)
            samples = np.vstack((g.colour, face))
            flesh = daylit.flesh(samples, np.arange(len(samples)) >= len(to))[:len(to)]
        surface[to, 4] = 2*np.rint(31*flesh)+.5
        p[to], o["n"][to], o["colour"][to] = g.p*k, g.n, g.colour
        p[rest] = g.p[0]*k
        faces = cuff.hem(o, p, surface, k, g, skin, across, down, d, source, rest, hem, wrist)
        if b:
            arm = np.r_[skin[d < 0], rest, to[(g.p-wrist) @ down < worn.LOWEST+1]]
            faces = np.vstack((faces, worn.wear(b, o, p, k, wrist, down, arm)))
        keep[slots] = False; added.append(faces.astype(o["f"].dtype))
        shade = o["seen"]["face"]
        shade[skin] = np.rint(shade[skin]*smooth(.1, -1.8, d)[:, None])
        for joint, axis, chunk in bind(s, p, l, g, np.r_[skin, rest], first, source is not None, piece):
            wrists.append((joint, axis, np.array([0., 60.]), [(offset, len(chunk))]))
            chunks.append(chunk); offset += len(chunk)
        first += 16
        s.palms[l.name] = g.palm
        limbs[j] = Limb(l.name, {"on": l.on, "as": l.kind}, np.vstack((l.joints[:2], g.hinge*k, g.joints[2, 0]*k)), l.radii)
        limbs.append(Limb(prefix+"ulna", {"on": l.name, "as": "ulna"}, np.vstack((l.joints[1], g.hinge*k)), l.radii[1:3]))
        for i, digit in enumerate(DIGITS):
            name = prefix+digit; shapes = []
            limbs.append(Limb(name, {"on": l.name, "as": "finger"}, g.joints[i]*k, k*np.array([.95, .82, .74, .6])))
            for stop, at, go, light in g.folds[i]:
                key = f"{name}_{len(shapes)+1}"
                chunk = np.zeros(len(at), CHANGE); chunk["at"], chunk["p"] = to[at], go*k; chunk["n"][:, 0] = light
                chunks.append(chunk); rows[key] = offset, len(at); offset += len(at); shapes.append((stop, key))
            curves[name] = dict(keys=g.keys[i], spread=g.fan[i], driver=1, shapes=shapes)
    o["f"] = np.vstack([o["f"][keep], *added])
    s.string(limbs, s.height)
    table = np.concatenate(chunks); table.setflags(write=False)
    return curves, rows, table, p, surface, wrists, bands
