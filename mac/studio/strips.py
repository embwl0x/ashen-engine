"""An arm, straightened. No two pictures of one person hold an arm in quite the same spot, but every one of them shows the same sleeve ending
over the same wrist. Laid out straight, from the shoulder down, they can be put on top of each other, and each paints the arm where it has it."""
from itertools import combinations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

STEP, WIDE = .15, 9.                              # centimetres between two dots of a strip, and how far it reaches to each side


class Strip:
    """The line of an arm on one picture: where a place so far down it and so far across it lies."""

    def __init__(self, path, q, view, end):
        self.size = np.exp(view.v[3]); at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; self.a = np.arange(0, end+6, STEP); u = q.on(view(np.stack([np.interp(self.a, at, path[:, j]) for j in range(3)], 1))); way = np.gradient(u, axis=0); way = gaussian_filter1d(way, 1.6/STEP, axis=0, mode="nearest"); self.short = np.linalg.norm(way, axis=1)/STEP/self.size      # how much of its length this side shows
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); self.u, self.across = u, np.stack((-way[:, 1], way[:, 0]), 1)

    def at(self, a, c):
        """The dots for places on it."""
        a, c = np.broadcast_arrays(a, c); f = lambda v: np.stack([np.interp(a, self.a, v[:, j]) for j in (0, 1)], -1); return f(self.u)+(c*self.size)[..., None]*f(self.across)

    def of(self, u, a):
        """How far across it dots lie that are so far down."""
        f = lambda v: np.stack([np.interp(a, self.a, v[:, j]) for j in (0, 1)], -1); return ((u-f(self.u))*f(self.across)).sum(-1)/self.size


def look(d, u): return map_coordinates(d, [u[..., 1]-.5, u[..., 0]-.5], order=1, mode="nearest")


def sides(strip, q, a, mid, half):
    """The middle and half the width of the arm where the backdrop shows on both sides of it. Not a number where it does not."""
    c = np.arange(-WIDE, WIDE+.01, .05); on = look(q.away, strip.at(a[:, None], mid[:, None]+c)) < 0; seed = int(WIDE/.05); out = np.full((len(a), 2), np.nan)
    for i, row in enumerate(on):
        s = seed+int(np.argmin(np.where(row, np.abs(c), 99))-seed) if row.any() else seed
        if not row[s] or abs(c[s]) > 3: continue
        off = np.flatnonzero(~row); lo, hi = off[off < s], off[off > s]
        if len(lo) and len(hi) and .6*half[i] < (w := (c[hi[0]]-c[lo[-1]])/2) < 1.5*half[i]+.3: out[i] = mid[i]+(c[hi[0]]+c[lo[-1]])/2, w
    return out


def there(one, to, x):
    """The dots for places so far down an arm on a picture and so far across it, from -1 to 1. Across is square to how that picture holds it."""
    a, (s, mid, _), (m, h), *_ = one; turn = gaussian_filter1d(np.gradient(m-mid, STEP), 4/STEP, mode="nearest"); c = x*np.interp(to, a, h); return s.at(to-np.interp(to, a, turn)*c, np.interp(to, a, m)+c)


def cheapest(cost, step):
    """The cheapest way down a table, a little to the side at every row."""
    side = (-2, -1, 0, 1, 2); best, came = cost[0], []
    for row in cost[1:]: near = np.stack([np.r_[np.full(max(o, 0), 9e9), best[max(-o, 0):len(best)-max(o, 0)], np.full(max(-o, 0), 9e9)]+step*abs(o) for o in side]); pick = near.argmin(0); came.append(np.arange(len(best))-np.array(side)[pick]); best = row+near.min(0)
    line = [int(best.argmin())]
    for back in came[::-1]: line.append(int(back[line[-1]]))
    return np.array(line[::-1])


def even(a, v, w, blur):
    """A line through what is known of it, and on through what is not."""
    ok = np.isfinite(v) & (w > 0); return gaussian_filter1d(np.interp(a, a[ok], v[ok]), blur/STEP, mode="nearest")


def found(path, wrist, elbow, start, p, arc, ref, side, pictures, views, tell=lambda *a: None):
    """How an arm lies on each picture. `p` are places on it and `arc` how far down it they are, `ref` the picture its shape is from.
    For each picture: its strip, the arm of the solid there and the arm of the picture there, by how far down, and what of the wrist it paints."""
    end = wrist+4; a = np.arange(start, end, STEP); bins = ((arc-start)/STEP).astype(int); inside = (bins >= 0) & (bins < len(a)); low = (a > elbow-3) & (a < wrist+3); t = np.clip((a-elbow)/(wrist-elbow), -.4, 1.3); base, lines, down = {}, {}, {}
    def solid(s, view, q):
        c = s.of(q.on(view(p[inside])), arc[inside]); lo, hi = np.full(len(a), 99.), np.full(len(a), -99.); np.minimum.at(lo, bins[inside], c); np.maximum.at(hi, bins[inside], c); ok = hi-lo > 1; v = np.where(ok, 1., 0); return even(a, np.where(ok, (lo+hi)/2, np.nan), v, .3), even(a, np.where(ok, (hi-lo)/2, np.nan), v, .15)
    def down_it(k):                                # how light it is from the shoulder down, a sleeve, its rolled end, skin, a strap, how much is drawn there, and where it steps in
        s, (mid, half) = base[k][0], lines[k]; x = look(pictures[k].rgb.mean(2), s.at(a[:, None], mid[:, None]+half[:, None]*np.linspace(-.6, .6, 13))); x = np.stack((np.median(x, 1), 2*np.sqrt(np.abs(np.gradient(gaussian_filter1d(x, .1/STEP, axis=0), axis=0)).mean(1)), half)); return gaussian_filter1d(x, .25/STEP)-gaussian_filter1d(x, 3/STEP, mode="nearest")
    def fit(k, model):
        best = (-1, 0., 0.); use = (1., .7, 1.) if k in clear else (1., .7, 0.)
        for d in np.arange(-2.7, 2.71, .15):
            for e in np.arange(-3, 3.01, .3):
                to = a[low]+d+e*(t[low]-.4); much = 0.
                for w, x, m in zip(use, drawn[k], model): y = np.interp(to, a, x); m = m[low]; y, m = y-y.mean(), m-m.mean(); much += w*float((y*m).sum()/max(np.sqrt((y*y).sum()*(m*m).sum()), 1e-9))/sum(use)
                best = max(best, (much-.01*abs(d)-.015*abs(e), float(d), float(e)))
        return best
    for k, q in pictures.items():
        s = Strip(path, q, views[k], end); base[k] = s, *solid(s, views[k], q); got = sides(s, q, a, *base[k][1:]); ok = np.isfinite(got[:, 0]); known = ok & (a > elbow-6)
        if known.sum() > .8*(a > elbow-6).sum(): lines[k] = even(a, got[:, 0], ok, .3), even(a, got[:, 1], ok, .1)
    if ref not in lines: return {}
    clear = set(lines)
    for k, q in pictures.items():                  # before the body no backdrop shows. There it is where a line of light runs down both of its edges, not far from where its joints are
        if k in lines: continue
        s, mid, half = base[k]; at = [q.body.get(f"{side}_{n}_joint") for n in ("forearm", "hand")]
        if any(v is None for v in at): continue
        x0, y0 = (float(s.of(np.array(v, float)[None], np.array([d]))[0]-np.interp(d, a, mid)) for v, d in zip(at, (elbow, wrist))); x0, y0 = np.clip((x0, y0), -4, 4); g = q.rgb.mean(2); g = gaussian_filter(g, .12*s.size)-gaussian_filter(g, .5*s.size); g = np.clip(g/np.percentile(g, 97), -1, 1); best = (-9,)
        for spread, sizes in ((np.arange(-2, 2.1, .4), (.85, 1., 1.15)), (np.arange(-.3, .31, .15), (.92, .96, 1., 1.04, 1.08)), (np.arange(-.1, .11, .05), (.98, 1., 1.02))):
            _, x1, y1, z1 = best if len(best) > 1 else (0, x0, y0, 1.)
            for x in spread+x1:
                for y in spread+y1:
                    for z in sizes:
                        m, h = (mid+x+(y-x)*t)[low], (half*z1*z)[low]; l, r = (look(g, s.at(a[low], m+w*h)).mean() for w in (-1, 1)); e = min(l, r)+.3*max(l, r)-.03*(abs(x-x0)+abs(y-y0))
                        if e > best[0]: best = e, x, y, z1*z
        e, x, y, z = best
        if e > .2:                                 # and from there along both edges, little by little
            m, h, o = mid+x+(y-x)*t, half*z, np.arange(-1.5, 1.51, .1); l, r = (gaussian_filter1d(look(g, s.at(a[:, None], (m+w*h)[:, None]+o)), .5/STEP, axis=0) for w in (-1, 1)); l, r = (np.where(np.isfinite(v), v, 0) for v in (l, r)); off = o[cheapest(1.5-np.minimum(l, r)-.3*np.maximum(l, r)+.05*np.abs(o), .06)]
            lines[k] = m+gaussian_filter1d(off, .6/STEP, mode="nearest")*np.clip((a-elbow+3)/6, 0, 1), h
    drawn = {k: down_it(k) for k in lines}; model = drawn[ref]; down[ref] = 1., 0., 0.; goes = lambda k: a+(down[k][1]+down[k][2]*(np.maximum(t, 0)-.4))*np.clip((a-start)/(elbow-start), 0, 1)      # up to the shoulder it dies away
    for _ in range(2):                             # first beside the one the shape is from, then beside what they all show
        for k in lines:
            if k != ref: down[k] = fit(k, model)
        model = np.mean([[np.interp(goes(k), a, x)/max(x[low].std(), 1e-6) for x in drawn[k]] for k in clear if down[k][0] > .5], 0)
    tell("sleeve", {k[:9]: (round(e[0], 2), round(e[1], 1), round(e[2], 1), round(float((lines[k][0]-base[k][1])[low].mean()), 1)) for k, e in down.items()})
    good = {k: (a, base[k], lines[k], goes(k)) for k in down if down[k][0] > .4}; share, more = agree(good, [k for k in good if k in clear], path, wrist, p, arc, pictures, views, tell); tell("wrist", {k[:9]: [round(float(v[0]-wrist), 1), *(round(float(np.degrees(np.median(x)))) for x in v[2:])] for k, v in share.items()})
    return {k: (*v[:3], v[3]+more.get(k, (0,))[0]*np.clip((a-wrist+12)/8, 0, 1), more.get(k, (0., 1., 0.))[1:], share.get(k)) for k, v in good.items()}


def about(path):
    """Two ways square to a forearm, to tell the places round it apart."""
    down = (path[2]-path[1])/np.linalg.norm(path[2]-path[1]); one = np.cross(down, [0., 1, 0]); one /= np.linalg.norm(one); return down, one, np.cross(down, one)


def agree(good, clear, path, wrist, p, arc, pictures, views, tell=lambda *a: None, most=6):
    """A watch is a small thing for many pictures to share. A few that show the wrist all round between them and meet along lines where both show
    the same, and from where down the arm and from where to where round it each of them has it. What is worn
    round an arm goes straight round it, and that tells how far each picture has the arm leaning to the eye. One with the arm before the body
    is first moved up or down to where it meets the others best, for no backdrop tells how far down it a place is. All that comes second."""
    down, one, two = about(path); full = 2*np.pi; ring = np.radians(np.arange(0, 360, 3.)); out, face = around_there(path, p, arc, wrist, ring); far = np.arange(wrist-7, wrist+3, .1); see, show, at, more, worn = {}, {}, {}, {}, {}
    def seen(k, d=0., lean=1., slope=0.):
        a, (s, _, half), _, to = good[k]; q, view = pictures[k], views[k]; u = q.on(view(path[2][None])); _, l = view.line(u); l = l[0]/np.linalg.norm(l[0]); see[k] = -(face@l)/np.sqrt(max(1-(l@down)**2, 1e-6)); at[k] = np.angle((np.exp(1j*ring)*np.clip(see[k], 0, 1)**4).sum()); right = np.cross(l, down); right *= np.sign(np.diff(s.of(q.on(view(path[2]+np.array([[0.], [1]])*right)), np.array([wrist, wrist])))[0])/np.linalg.norm(right)
        way = np.array([np.interp(wrist, s.a, v) for v in s.across.T])@[[0, -1], [1, 0]]; x = out@right; x = 2*(x-x.min())/np.ptp(x)-1; low = ((q.on(view(path[2]+out))-u)@way)/s.size/np.interp(wrist, s.a, s.short)      # what of an arm is nearer lies lower or higher than its middle where it leans to the eye
        e = np.interp(far, a, to)+d; g = look(q.rgb.mean(2), there(good[k], e[:, None]+lean*low+slope*np.interp(wrist-1, a, half)*x, .97*x)); return g-np.median(g[30:42, see[k] > .5])
    def seam(i, j):
        """The line down between two where they differ least."""
        way = np.arange(at[i], at[i]+(at[j]-at[i]) % full, ring[1])
        if not 5 < len(way) < 45: return 9., None
        spot = np.broadcast_arrays(np.arange(first, len(far))[:, None], (way % full)/ring[1]); a, b = (map_coordinates(v, spot, order=1, mode="grid-wrap") for v in (show[i], show[j])); d = gaussian_filter(a-b, .7)
        cost = np.hypot(*np.gradient(d))+.2*np.abs(d)+sum(3*np.maximum(.42-np.interp(way, ring, see[k], period=full), 0) for k in (i, j))+.002; line = cheapest(cost, .04)
        return float(cost[np.arange(len(cost)), line].mean()+.04*np.abs(np.diff(line)).mean()), gaussian_filter1d(way[line], 1.5, mode="nearest")
    def straight(k, d=0.):
        """How much the arm of a picture leans to the eye, and how it slopes, where what is drawn round it is straightest."""
        def much(lean, slope): g = np.gradient(gaussian_filter(seen(k, d, lean, slope), (1.5, .7)), axis=0)[:, see[k] > .6]; return (g.mean(1)**2).mean(), (g**2).mean()
        ways = [(l, r) for l in np.arange(0, 2.1, .25) for r in np.arange(-.2, .21, .1)]; one, all_ = np.array([much(*w) for w in ways]).T; worth = one/np.median(all_)-[.01*abs(l-1)+.05*abs(r) for l, r in ways]; l, r = ways[int(worth.argmax())]; known = np.median(all_) > .006**2
        tell("straight", k[:9], round(float(l), 2), round(float(r), 1), round(float(worth.max()), 2), round(float(np.sqrt(np.median(all_))), 4), bool(known)); worn[k] = bool(known); return (float(l), float(r)) if known else (1., 0.)
    for k in clear: more[k] = 0., *straight(k); show[k] = seen(k, *more[k])
    if not clear: return {}, {}
    lines = lambda k: gaussian_filter1d(np.abs(np.gradient(show[k], axis=0))[:, see[k] > .5].mean(1), 2, mode="nearest"); drawn = np.mean([lines(k) for k in clear], 0)
    for k in good:
        if k in clear: continue
        more[k] = 0., 1., 0.
        for _ in range(2):                         # where as much is drawn at every height as on the others
            tried = []
            for d in np.arange(-5, 5.01, .1): show[k] = seen(k, d, *more[k][1:]); tried.append((float(np.corrcoef(lines(k), drawn)[0, 1]), round(float(d), 1)))
            like, d = max(tried); d = d if like > .7 and abs(d) < 4.9 else 0.; more[k] = d, *straight(k, d)
        show[k] = seen(k, *more[k]); tell("beside", k[:9], round(like, 2), d)
    if sum(worn.values()) < 3: return {}, more       # bare skin has nothing that could be there twice
    for _ in range(2):                             # and then all that show something worn there, each beside the others
        for k in [k for k in show if worn[k]]:
            rest = [lines(o) for o in show if worn[o] and o != k]
            if len(rest) < 2: continue
            tried = []
            for d in more[k][0]+np.arange(-1.6, 1.61, .1): show[k] = seen(k, d, *more[k][1:]); tried.append((float(np.corrcoef(lines(k), np.mean(rest, 0))[0, 1]), float(d)))
            like, d = max(tried); more[k] = (d if like > .7 else more[k][0], *more[k][1:]); show[k] = seen(k, *more[k])
    tell("heights", {k[:9]: round(more[k][0], 1) for k in show})
    drawn = np.mean([lines(k) for k in show], 0); quiet = gaussian_filter1d(drawn, 6, mode="nearest")[6:41]; first = 6+int(np.argmin(quiet+1e-4*np.abs(np.arange(35)-30))); top, rows = far[first], far[first:]
    names = sorted(show, key=at.get); meets = {(i, j): seam(i, j) for i in names for j in names if i != j}
    def worth(some): return -round(min(float(np.any([see[k] > .5 for k in some], 0).mean()), .99), 2), (sum(meets[i, j][0] for i, j in zip(some, some[1:]+some[:1])) if len(some) > 1 else 0)+.02*len(some)
    some = min((c for n in range(1, min(most, len(names))+1) for c in combinations(names, n)), key=worth); tell("meets", worth(some), [k[:9] for k in some])
    if len(some) < 2: return {some[0]: (top, rows, np.full(len(rows), -np.pi), np.full(len(rows), np.pi))}, more
    meet = [meets[i, j][1] for i, j in zip(some, some[1:]+some[:1])]
    if any(v is None for v in meet): return {}, more
    beside = lambda v, k: v-full*np.round((np.median(v)-at[k])/full); return {k: (top, rows, beside(meet[n-1], k), beside(meet[n], k)) for n, k in enumerate(some)}, more


def step(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def around_there(path, p, arc, wrist, ring):
    """The wrist of a solid cut across: where it is from its middle at each of these angles, and the way it faces there."""
    _, *ways = about(path); near = (arc > wrist-4) & (arc < wrist+.5); t = around_it(path, p, arc)[near] % (2*np.pi); i = np.round(t/ring[1]).astype(int) % len(ring); many = np.bincount(i, minlength=len(ring)); ok = many > 0; c = []
    for w in ways: v = np.bincount(i, (p[near]-path[2])@w, len(ring))/np.maximum(many, 1); v = gaussian_filter1d(np.interp(ring, ring[ok], v[ok], period=2*np.pi), 1.5, mode="wrap"); c.append(v-(v.min()+v.max())/2)
    x, y = c; nx, ny = np.roll(y, -1)-np.roll(y, 1), np.roll(x, 1)-np.roll(x, -1); n = np.maximum(np.hypot(nx, ny), 1e-6); return x[:, None]*ways[0]+y[:, None]*ways[1], (nx/n)[:, None]*ways[0]+(ny/n)[:, None]*ways[1]


def around_it(path, p, arc):
    """Where round an arm places lie, seen from the middle of it there. The line of its bones is not its middle."""
    _, *ways = about(path); v = [(p-path[2])@w for w in ways]; i = np.round((arc-arc.min())/.25).astype(int); out = []
    for c in v:
        lo, hi = np.full(i.max()+1, 99.), np.full(i.max()+1, -99.); np.minimum.at(lo, i, c); np.maximum.at(hi, i, c); ok = hi-lo > 1; at = np.arange(len(lo)); lo, hi = (gaussian_filter1d(np.interp(at, at[ok], e[ok]), 2, mode="nearest") for e in (lo, hi)); x = (arc-arc.min())/.25; out.append((c-np.interp(x, at, (lo+hi)/2))/np.interp(x, at, (hi-lo)/2))
    return np.arctan2(out[1], out[0])


def paints(one, path, wrist, p, arc, top):
    """How far places on an arm are to be left to a picture."""
    share = one[-1]; below = step(top-.5, top+.5, arc)
    if share is None: return 1-below
    lo, hi = (np.interp(arc, share[1], e) for e in share[2:]); off = np.abs((around_it(path, p, arc)-(lo+hi)/2+np.pi) % (2*np.pi)-np.pi); return 1-below*(1-step(wrist+2, wrist+3, arc))*step(-.05, .05, off-(hi-lo)/2)


def moved(one, u, arc, begin):
    """From where the solid has places on an arm to where a picture has them, in its dots."""
    a, (s, mid, half), _, to, (lean, slope), _ = one; w = np.clip((arc-begin)/5, 0, 1); w = w*w*(3-2*w); c = s.of(u, arc); x = (c-np.interp(arc, a, mid))/np.interp(arc, a, half); to = np.interp(arc, a, to)+np.maximum(arc-a[-1], 0)
    way = np.stack([np.interp(arc, s.a, v) for v in s.across.T], 1)@[[0, -1], [1, 0]]; low = ((u-s.at(arc, c))*way).sum(1)/s.size/np.interp(arc, s.a, s.short); to = to+((lean-1)*low+slope*c)*np.clip((arc-a[-1]+13)/6, 0, 1)      # by the wrist as straight as it is worn
    return (there(one, to, x)-s.at(arc, c))*w[:, None]
