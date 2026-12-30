"""Ears as the pictures from beside show them.

An ear is found by its own edge, its folds are as deep as they are dark, and it wears the colours of the one picture
that looks straight at it. So nothing that crosses it in another picture is ever painted on it."""
import numpy as np
from scipy.ndimage import binary_opening, distance_transform_edt as beyond, gaussian_filter as blur, gaussian_filter1d, label, map_coordinates
from scipy.spatial import cKDTree
from . import knobs
from .threads import together

unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
GREY = np.array([.25, .45, .3])
TURNS, RINGS = 180, 48


def straight(c): return np.where(c < .04045, c/12.92, ((np.maximum(c, 0)+.055)/1.055)**2.4)
def sample(a, x): return map_coordinates(a, [x[..., 1]-.5, x[..., 0]-.5], order=1, mode="nearest")


def edge(y, middle, usual, s, near=.72, past=1.5, like=1.12):
    """The way round an ear in a picture: for every direction from its middle, how far out it stops. `usual` is where a plain one would."""
    t = np.linspace(0, 2*np.pi, TURNS, endpoint=False); way = np.stack((np.cos(t), np.sin(t)), 1); share = np.linspace(near, past, 120); r = usual[:, None]*share; at = middle+way[:, None]*r[..., None]
    fine = blur(y, .03*s); step = np.stack([sample(fine, at+way[:, None]*e*s) for e in (-.16, -.07, .07, .16)], -1); inner, outer = step[..., 0]*.5+step[..., 1]*.5, step[..., 2]*.5+step[..., 3]*.5
    pay = np.clip((inner-outer)/np.maximum(inner+outer, 1e-3), -.05, .30)*6-.9*np.abs(share-like)**2*4      # an ear is lighter than what lies behind it
    rough = np.abs(y-blur(y, .10*s)); pay = pay-np.clip(sample(blur(rough, .06*s), at)/np.maximum(sample(blur(y, .1*s), at), .02), 0, .15)*2
    best, n = None, len(share); move = np.arange(-3, 4)
    P = np.concatenate((pay, pay, pay)); C = P[0].copy(); back = np.zeros((len(P), n), int)
    for i in range(1, len(P)):
        k = np.clip(np.arange(n)[:, None]+move, 0, n-1); c = C[k]-.045*np.abs(move)**1.5; j = c.argmax(1); back[i] = k[np.arange(n), j]; C = P[i]+c[np.arange(n), j]
    j = int(C.argmax()); line = np.zeros(len(P), int)
    for i in range(len(P)-1, -1, -1): line[i] = j; j = back[i][j]
    line = line[TURNS:2*TURNS]; out = r[np.arange(TURNS), line]; F = np.concatenate([np.ones((TURNS, 1))]+[np.stack((np.cos(k*t), np.sin(k*t)), 1) for k in range(1, 7)], 1); w = np.ones(TURNS); got = pay[np.arange(TURNS), line]
    for _ in range(12): c = np.linalg.solve((F*w[:, None]).T @ F+1e-6*np.eye(F.shape[1]), (F*w[:, None]).T @ out); e = np.abs(F @ c-out)/s; w = np.clip(got+.3, .05, 2)/(1+(e/.05)**2)      # an ear has no corners
    return F @ c, way, float(got.mean())


def ear(q, view, skin, mine):
    """One ear from one picture: its places as turns by rings, front and then back, its colours, and where the head under it goes."""
    s = float(np.exp(view.v[3])); y = q.rgb @ GREY; X = view(skin); depth = (skin-view.mid) @ view.turn[1]; x, far = X[mine], depth[mine]; middle = .5*(np.quantile(x, .02, 0)+np.quantile(x, .98, 0)); t = np.linspace(0, 2*np.pi, TURNS, endpoint=False)
    d = x-middle; a = np.arctan2(d[:, 1], d[:, 0]) % (2*np.pi); r = np.linalg.norm(d, axis=1); turn = np.abs((a[None]-t[:, None]+np.pi) % (2*np.pi)-np.pi); usual = np.array([np.quantile(r[k < .10], .985) if (k < .10).any() else np.nan for k in turn]); usual = blur(np.where(np.isfinite(usual), usual, np.nanmedian(usual)), 3., mode="wrap")
    old = middle, usual; out, way, sure = edge(y, middle, usual, s); ends = middle+way*out[:, None]; middle = .5*(ends.min(0)+ends.max(0)); d = ends-middle; b = np.arctan2(d[:, 1], d[:, 0]) % (2*np.pi); usual = np.interp(t, *(z[np.argsort(b)] for z in (b, np.linalg.norm(d, axis=1))), period=2*np.pi); out, way, sure = edge(y, middle, usual, s, .88, 1.12, 1.)
    rho = np.linspace(0, 1, RINGS)**.8; at = middle+way[:, None]*((out-.05*s)[:, None]*rho)[..., None]
    # the head goes on under it, and it stands out from that as a leaf does
    D = X-middle; R = np.linalg.norm(D, axis=1)/np.interp(np.arctan2(D[:, 1], D[:, 0]) % (2*np.pi), t, out, period=2*np.pi); side = np.abs(depth-np.median(far)) < 5; ring = side & ~mine & (R > 1.04) & (R < 1.7); quad = lambda u: (lambda u: np.stack([np.ones(len(u)), u[:, 0], u[:, 1], u[:, 0]**2, u[:, 1]**2, u[:, 0]*u[:, 1]], 1))((u.reshape(-1, 2)-middle)/s); w = np.ones(ring.sum())
    for _ in range(6): c = np.linalg.solve((quad(X[ring])*w[:, None]).T @ quad(X[ring])+1e-3*np.eye(6), (quad(X[ring])*w[:, None]).T @ depth[ring]); w = 1/(1+((depth[ring]-quad(X[ring]) @ c)/.3)**2)
    head = (quad(at) @ c).reshape(at.shape[:2]); u = x-old[0]; rim = r > .8*np.interp(a, t, old[1], period=2*np.pi); lean = np.linalg.lstsq(np.c_[u[rim], np.ones(rim.sum())], far[rim], rcond=None)[0]; leaf = np.minimum((at-old[0]) @ lean[:2]+lean[2], head-.06)
    rgb = straight(q.rgb).astype("f4"); tone = blur(np.log(np.maximum(rgb @ GREY, 1e-3)), .035*s); fold = sample(tone, at); w = np.broadcast_to(rho, fold.shape)*(rho < .97); base = (fold*w).sum()/w.sum(); high = fold-base; lo, hi = np.quantile(high[:, :-3], [.03, .95]); high = np.clip((high-lo)/max(hi-lo, 1e-3), 0, 1.05); up = blur(high, (1.2, .8), mode=("wrap", "nearest")); up[:, 0] = up[:, 0].mean()
    round_ = np.sqrt(np.clip(1-np.clip((rho-.88)/.12, 0, 1)**2, 0, 1)); deep = leaf-.10-(up-.72)*1.05*smooth(1., .84, rho)-.13*round_*smooth(.62, .88, rho)
    # its back leaves the rim, and goes in to the head
    back = np.linspace(1, .5, 14); k = np.clip(np.searchsorted(rho, back), 0, RINGS-1); ground = (quad(middle+way[:, None]*(out[:, None]*back)[..., None]) @ c).reshape(TURNS, -1); g = np.linspace(0, 1, 14); behind = np.maximum(leaf[:, k]+.28*np.sqrt(np.clip(1-(1-np.clip(g/.2, 0, 1))**2, 0, 1))+.0*g, deep[:, k]+.12*np.clip(g/.1, 0, 1)); behind = behind+(np.maximum(ground+.4, behind)-behind)*smooth(.45, 1., g)
    full = np.concatenate((at, middle+way[:, None]*((out-.05*s)[:, None]*back)[..., None]), 1); z = np.concatenate((deep, behind), 1); o, r_ = view.line(full.reshape(-1, 2)); o = np.broadcast_to(o, r_.shape); p = o+r_*((z.ravel()-(o-view.mid) @ view.turn[1])/(r_ @ view.turn[1]))[:, None]
    C = np.stack([sample(rgb[..., e], at) for e in range(3)], -1); plain = np.median(C[:, int(.5*RINGS):-4].reshape(-1, 3), 0); b = np.repeat(C[:, -1:], 14, 1); b = b+(plain*.8-b)*smooth(0, .35, g)[:, None]; colour = np.concatenate((C, b), 1).reshape(-1, 3)
    # the head's own skin steps back from it
    inside = side & (mine | (R < 1.35)); under = quad(X) @ c; j = np.clip(np.searchsorted(rho, np.minimum(R, 1)), 0, RINGS-1); i = np.round((np.arctan2(D[:, 1], D[:, 0]) % (2*np.pi))/(2*np.pi)*TURNS).astype(int) % TURNS; new = np.where(R < 1, np.maximum(under, deep[i, j]+.3), under); moved = np.where(inside, new-depth, 0)*np.where(mine, 1, 1-smooth(1., 1.35, R)); o, r_ = view.line(X[inside]); skin = skin.copy(); skin[inside] += (r_/(r_ @ view.turn[1])[:, None])*moved[inside, None]; return p, colour, skin, sure


def leaf_corners():
    n = RINGS+14; i = np.arange(TURNS*n).reshape(TURNS, n); a, b = i[:, :-1], i[:, 1:]; c, d = np.roll(a, -1, 0), np.roll(b, -1, 0); return np.concatenate((np.stack((a, b, d), -1).reshape(-1, 3), np.stack((a, d, c), -1).reshape(-1, 3)))


def facing(p, f, out):
    n = np.zeros_like(p); w = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], w)
    n = n[cKDTree(p).query(p, 1)[1]]; return unit(n)


def made(pictures, views, skin, normals, corners, ears, tell=lambda *_: None):
    """Both ears as things of their own, and the skin with room for them. The one a picture shows best is worn on both sides."""
    turn = lambda v: abs(abs(np.degrees(np.arctan2(v.eye[0], -v.eye[1])))-90); some = [k for k in views if turn(views[k]) < 14 and abs(views[k].eye[2]) < .3]
    if not some or not ears.any(): return None
    mid = skin[ears, 0].mean(); got = {k: ear(pictures[k], views[k], skin, ears & ((skin[:, 0]-mid)*views[k].eye[0] > 0)) for k in some}; best = max(some, key=lambda k: got[k][3]); tell("ears", {k[:12]: round(got[k][3], 2) for k in some}, best[:12]); p, c, new, sure = got[best]; s = np.sign(views[best].eye[0]); f = leaf_corners()
    if sure < .9: return None                                             # against skin of its own shade an ear shows no edge to go by, and the head's own ear wears the picture better
    a, b = skin[ears & ((skin[:, 0]-mid)*s > 0)], skin[ears & ((skin[:, 0]-mid)*s < 0)]; box = lambda q: .5*(np.quantile(q, .02, 0)+np.quantile(q, .98, 0)); flip = np.array([-1, 1, 1.]); shift = box(b)-box(a)*flip; other = p*flip+shift; moved = new-skin; q = skin*flip+shift*[1, 1, 1]
    far, j = cKDTree(q).query(skin, 4); w = 1/(far+.05); add = ((moved*flip)[j]*w[..., None]).sum(1)/w.sum(1)[:, None]; new = new+add*(((skin[:, 0]-mid)*s < 0)*smooth(1.2, .5, far[:, 0]))[:, None]
    out = []
    for places, g in ((p, f if s*1 else f), (other, f[:, ::-1])):
        n = facing(places, g, None)
        if (n[:, 0]*np.sign(places[:, 0].mean()-mid))[:TURNS*2].mean() < 0: g, n = g[:, ::-1], -n
        out.append((places, n, g, c))
    ahead = [k for k in views if abs(np.degrees(np.arctan2(views[k].eye[0], -views[k].eye[1]))) < 12 and abs(views[k].eye[2]) < .3]
    if ahead:                                                             # from the side nobody sees how far it stands off, from before it is the outline
        k = ahead[0]; line = knobs.outline(pictures[k], views[k], 1.1)
        for i, (v, *rest) in enumerate(out):
            s = np.sign(v[:, 0].mean()-mid); far = s*(v[:, 0]-mid); low = far.min(); d = sample(line, views[k](v)); over = np.clip(np.quantile(d, .97), 0, .6*np.ptp(far)); tell("ear stands off", round(float(np.ptp(far)), 2), "too far by", round(float(over), 2))
            v = v.copy(); v[:, 0] = mid+s*(low+(far-low)*(1-over/np.ptp(far))); n = facing(v, rest[1], None); n = n*np.sign((n*rest[0]).sum(1).mean()); out[i] = (v, n, *rest[1:])
    # an ear laid flat has facets both ways up, so which way the skin faces there is told by the places themselves
    i = np.flatnonzero(np.linalg.norm(new-skin, axis=1) > 1e-3); q = new[cKDTree(new).query(new[i], 40)[1]]; q = q-q.mean(1, keepdims=True); n = np.linalg.eigh(np.einsum("ijk,ijl->ikl", q, q))[1][:, :, 0]; n *= np.where(n[:, :1]*(new[i, :1]-mid) < 0, -1, 1); normals = normals.copy(); normals[i] = n
    return out, new, normals


def skinlike(rgb, mask, skin, other):
    """How much every pixel is of the colour of skin rather than of what lies round it, 0 to 1, or None where the two are too much alike to tell. `skin` and `other` are pixels of each, x and y. Light and shade count for nothing, for an ear lies in the shade."""
    tint = np.log(np.maximum(rgb, 0)+.04); tint = (tint-tint.mean(-1, keepdims=True))[..., :2]; at = lambda q: tint[tuple(np.clip(q.astype(int), 0, np.array(mask.shape[::-1])-1).T[::-1])]; a, b = at(skin), at(other)
    if len(a) < 50 or len(b) < 50: return None
    ma, mb = np.median(a, 0), np.median(b, 0); spread = lambda q, m: (lambda far: 1.5*np.cov((q-m)[far <= np.quantile(far, .7)].T))(np.linalg.norm(q-m, axis=1)); w = np.linalg.solve(spread(a, ma)+spread(b, mb)+4e-4*np.eye(2), ma-mb); gap = (ma-mb) @ w
    if gap < 4: return None                                               # in one light all over, as a hologram has it, an ear shows no edge
    return np.clip(((tint-mb) @ w/gap-.2)/.6, 0, 1)*np.clip(mask, 0, 1)


def home(p, ears, rgb, mask, view, tell=lambda *_: None):
    """A shift of the space round both ears that brings them to where a picture from the front shows them, or None. Before hair the outline of a head says nothing of an ear in it, but its own edge does.
    What lies behind the edge of the cheek goes towards that edge or away from it, ear and head alike, so that nothing comes through, and the lobe up or down."""
    mid = p[np.abs(p[:, 2]-ears[:, 2].mean()) < 3, 0]
    if not len(mid) or (sides := np.sort(ears[:, 0]))[0] >= (mid := .5*(mid.min()+mid.max())) or sides[-1] <= mid or np.ptp(ears[:, 2]) < 2: return None
    mid = .5*mid+.5*np.mean([ears[ears[:, 0] > mid, 0].mean(), ears[ears[:, 0] < mid, 0].mean()]); s_ = float(np.exp(view.v[3])); done = []
    for s in (1, -1):
        if len(e := ears[(ears[:, 0]-mid)*s > 0]) < 20: return None
        x, y, z = s*(e[:, 0]-mid), e[:, 1], e[:, 2]; y0, y1, z0, z1 = np.quantile(y, .02), np.quantile(y, .98), z.min(), z.max()
        near = (s*(p[:, 0]-mid) > 3) & (p[:, 1] > y0-7.5) & (p[:, 1] < y0-1.8) & (p[:, 2] > z0-4) & (p[:, 2] < z1+4); q = p[near]; hs = np.arange(z0-3.5, z1+3.5, .15); width = s*(q[:, 0]-mid); edge = np.array([width[np.abs(q[:, 2]-h) < .2].max(initial=0) for h in hs])
        if (edge < 3).any(): return None
        edge = gaussian_filter1d(edge, 3); cheek = lambda h, hs=hs, edge=edge: np.interp(h, hs, edge)
        lobe = lambda h, z0=z0, tall=z1-z0: 1-smooth(z0+.25*tall, z0+.6*tall, h); c = cheek(.5*(z0+z1)); front = p[(p[:, 1] < y0-3) & (np.abs(p[:, 2]-.5*(z0+z1)) < .6*(z1-z0)) & (s*(p[:, 0]-mid) > .45*c) & (s*(p[:, 0]-mid) < c-.8)]
        rows, lows = np.linspace(z0+.1, z1-.1, 28), np.linspace(*np.quantile(x[z < z0+.35*(z1-z0)], (.05, .95)), 12); side = np.array([k[x[k].argmax()] for h in rows for k in [np.flatnonzero(np.abs(z-h) < .2)] if len(k)]); under = np.array([k[z[k].argmin()] for h in lows for k in [np.flatnonzero((np.abs(x-h) < .12) & (z < z0+.35*(z1-z0)))] if len(k)])
        put = lambda k, keep, tuck, lift: view(np.stack((mid+s*(x[k]-(1-keep)*.1*np.logaddexp(0, (x[k]-cheek(z[k]))/.1)-tuck*lobe(z[k])), y[k], z[k]+lift*lobe(z[k])), 1)); r = np.array([.08, .2, .32])*s_; out_, down = view(np.array([[mid+s, y0, z0]]))[0]-view(np.array([[mid, y0, z0]]))[0], np.array([0, 1.]); out_ /= np.linalg.norm(out_)
        ring = np.concatenate([put(side, 1, 0, 0)+out_*s_*g for g in np.linspace(.9, 2.6, 18)]); like = skinlike(rgb, mask, view(front), ring)
        if like is None: tell("ear", s, "no edge to go by"); return None
        edge_ = lambda u, way: np.mean([sample(like, u-g*way)-sample(like, u+g*way) for g in r])      # skin inside and none outside. Where hair hangs before it, it says nothing
        def fits(keep, tuck, lift): return .65*edge_(put(side, keep, tuck, lift), out_)+.35*edge_(put(under, keep, tuck, lift), down)-.05*(1-keep)**2-.05*tuck**2-.05*lift**2
        was = fits(1, 0, 0); score, keep, tuck, lift = max((fits(a, b, c), a, b, c) for a in np.arange(.4, 1.41, .05) for b in np.arange(-.3, 1.01, .1) for c in np.arange(-.6, .61, .1)); tell("ear", "left" if s > 0 else "right", "keeps", round(keep, 2), "tucks", round(tuck, 2), "goes up", round(lift, 2), "fits", round(was, 3), "to", round(score, 3))
        done.append((s, cheek, lobe, *((keep, tuck, lift) if score > was+.03 else (1., 0., 0.)), y0, y1, z0, z1, cKDTree(e)))
    if all(q[3:6] == (1, 0, 0) for q in done): return None

    def go(v):
        v = np.asarray(v, float); out = v.copy()
        for s, cheek, lobe, keep, tuck, lift, y0, y1, z0, z1, tree in done:
            x, y, z = s*(v[:, 0]-mid), v[:, 1], v[:, 2]; i = np.flatnonzero((x > 2) & (y > y0-3) & (y < y1+4) & (z > z0-3) & (z < z1+3)); x, y, z = x[i], y[i], z[i]
            if not len(i): continue
            much = smooth(y0-2.2, y0-.4, y)*(1-smooth(y1+.2, y1+2.6, y))*smooth(z0-2.2, z0-.5, z)*(1-smooth(z1-1., z1+2.2, z)); over = .1*np.logaddexp(0, (x-cheek(z))/.1); by = (1-smooth(.1, 1.4, tree.query(v[i])[0]))*lobe(z); out[i, 0] -= s*(much*(1-keep)*over+tuck*by); out[i, 2] += lift*by
        return out
    return go


def behind(q, v, ears, bits, s, room=4, most=14):
    """What a picture from behind shows of the ears beside the hair. Hair that stands out further than it does there would have that painted on. Skin that goes on into a neck or a bare head is no ear."""
    row = bits[np.linspace(0, len(bits)-1, q.wide).astype(int)][None]; rgb = np.concatenate((q.rgb.astype(float), row)); on = q.mask > .5
    at = q.on(v(ears)); y, x = np.nonzero(on); top = y < at[:, 1].min(); none = np.zeros(on.shape, bool)
    if top.sum() < 500: return none, none
    like = skinlike(rgb, np.concatenate((on, np.ones((1, q.wide)))), np.stack((np.arange(q.wide), np.full(q.wide, q.tall)), 1), np.stack((x[top], y[top]), 1)[::97])
    if like is None: return none, none
    tint = lambda c: (lambda t: t-t.mean(-1, keepdims=True))(np.log(np.maximum(c, 0)+.04)); own = np.median(tint(bits), 0); own, much = own/max(np.linalg.norm(own), 1e-6), np.linalg.norm(own); t = tint(q.rgb); hair = like[:-1] < .4; like = like[:-1]*smooth(.12, .3, t @ own/max(much, 1e-6))*smooth(.75, .9, t @ own/np.maximum(np.linalg.norm(t, axis=-1), .05))      # and not of a flower or a pearl beside it, for skin is no white
    parts, n = label(blur(like, .04*s) > .55, np.ones((3, 3))); size = np.bincount(parts.ravel(), minlength=n+1)/s**2; some = np.flatnonzero((size > .05) & (size < most)); near = cKDTree(at[::7]); far = np.full(n+1, np.inf); y, x = np.nonzero(np.isin(parts, some[some > 0]))
    if not len(y): return none, none
    np.minimum.at(far, parts[y, x], near.query(np.stack((x, y), 1))[0]/s); rim = np.isin(parts, np.flatnonzero(far < room)); away = beyond(~rim); petal = binary_opening(~hair & ~rim & (q.rgb @ GREY > .9*np.median(bits @ GREY)), np.ones((3, 3))); return (away < .25*s) & ~petal, hair      # up to the petals, not into them


def painted_out(pictures, views, leaves, fill, through, room=.3, ears=(), face=()):
    """Pictures without the ears they show, and without what glasses have behind them, so that none is painted a second time on what lies there."""
    from PIL import Image, ImageDraw
    mid = np.mean([l[0][:, 0].mean() for l in leaves]) if leaves else 0
    front = min((k for k in views if k in pictures and pictures[k].close and pictures[k].over is None and views[k].eye[1] < -.8), key=lambda k: views[k].eye[1], default=None); bits = None if front is None or not len(ears) or not len(face) else np.stack([sample(pictures[front].rgb[..., e], pictures[front].on(views[front](face))) for e in range(3)], 1)      # the skin of the face
    def clean(k):
        q, v = pictures[k], views[k]; s = float(np.exp(v.v[3])); all_ = np.zeros((q.tall, q.wide), bool); beside = ~all_
        for p, n, f, _ in leaves:
            if (p[:, 0].mean()-mid)*v.eye[0] <= 0 and abs(v.eye[0]) > .3 or v.eye[1] > .2 or q.empty: continue      # the head is before it, or it is seen from behind, and such a picture paints nothing beside an ear
            hole = Image.new("L", (q.wide, q.tall)); draw = ImageDraw.Draw(hole); u = q.on(v(p))
            for t in f[::2]: draw.polygon([tuple(u[i]) for i in t], fill=255)
            hole = np.asarray(hole) > 0
            all_ |= hole
        ear = all_
        if all_.any(): all_ = ear = beyond(~all_) < room*s
        if getattr(q, "hook", None) is not None: all_ = all_ | (beyond(~q.hook) < room*s if q.hook.any() else q.hook); q.hook = None
        if bits is not None and q.close and v.eye[1] > .8 and not q.empty and (got := behind(q, v, ears, bits, s))[0].any(): rims, beside = got; all_ = all_ | rims; ear = ear | rims
        if not all_.any(): return
        parts = label(all_, np.ones((3, 3)))[0]; hair = np.isin(parts, np.setdiff1d(parts[ear], 0)); rest = all_ & ~hair; known = ~all_ & (q.mask > .5); inner = ~all_ & beside & (beyond(q.mask > .5) > room*s); rgb = q.rgb.astype(float)      # round an ear is hair, and that runs on as it does beside it, but for the light along the outline
        if rest.any(): rgb = fill(rgb, rest, known)
        q.rgb = through(rgb, hair, inner, s).astype("f4")
    together(clean, [k for k in pictures if k in views])
