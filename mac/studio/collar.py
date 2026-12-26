"""The neck of a figure from pictures and the collar that stands up round it.

Between a neck and a collar there is a gap no outline shows, so what the outlines hold between them is a cone. But in every picture the outline of the neck runs down and meets the collar in a corner.
From all sides those corners are the edge of the collar, and the neck goes on behind it as straight as it came."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_opening, binary_propagation, distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares

LINE = .16                                       # how much lighter or darker within a centimetre makes an edge
STEP = .1                                        # centimetres from one line to the next


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


AROUND = np.radians(np.arange(0, 360, 5)); WAYS = np.stack((np.sin(AROUND), np.cos(AROUND)), 1)


class Collar:
    """Takes the gap out of a solid. The neck is what lies behind a straight wall in every direction, `far` says how far out each stands from `mid`, and `edge` how high the collar comes, by degrees from the back. It leans forward as it rises."""

    def __init__(self, mid, far, edge, floor, lean, z0): self.mid, self.far, self.edge, self.floor, self.lean, self.z0 = np.asarray(mid, float), far, edge, floor, lean, z0

    open, fall = None, 0.
    front = None                                 # the picture that shows the opening
    seen = None                                  # heights downwards, and where the skin between both sides of an open collar ends left and right

    def neck(self, p):
        """How far places lie outside the neck, and where they lie from its middle."""
        v = p[:, :2]-self.mid+np.outer(p[:, 2]-self.z0, [0, self.lean]); return (v @ WAYS.T-self.far).max(1), v

    def __call__(self, p, out):
        i = np.flatnonzero((p[:, 2] > self.floor-6) & (p[:, 2] < self.edge.max()+2) & (np.linalg.norm(p[:, :2]-self.mid, axis=1) < 16) & (out < 3))
        if not len(i): return out
        q = p[i]; d, v = self.neck(q); z = q[:, 2]; side = np.degrees(np.arctan2(v[:, 0], v[:, 1])); over = np.interp(side, np.arange(-180, 181), self.edge)-z      # below the edge
        deep_, wide = self.far[36], (self.far[18]+self.far[54])/2; ahead = -v[:, 1]/deep_; gap = .45+.75*smooth(-.2, .7, ahead); deep = 2.2+1.6*smooth(-.2, .7, ahead); clear = .05-d
        above = np.maximum(np.maximum(np.maximum(over, clear), np.maximum(-over-1.8, d-gap-1.2)), (ahead-.3)*4)      # higher up nothing hides the neck, and the outlines have it. Hair that hangs further out is no part of the gap
        hollow = np.maximum(np.maximum(clear, d-gap*(1-smooth(.4, 1., over/deep))), np.maximum(over-deep, -over))
        room = np.minimum(above, np.maximum(hollow, (ahead-.1)*4)); rim = np.maximum(np.maximum(np.abs(d-gap-.22)-.22, np.maximum(-over, over-1.2)), (ahead+.1)*4)
        neck = np.maximum(d+1.1*smooth(-2., .6, -over)*smooth(0, .4, ahead), np.maximum(-over-.6, self.floor-3-z)); has = np.minimum(np.maximum(out[i], -room), rim); k = .35; h = np.clip(.5+(has-neck)/(2*k), 0, 1)      # the neck flows into what it stands in, and in front, where a collar is open, every picture sees down it
        out = out.copy(); out[i] = has+(neck-has)*h-k*h*(1-h); return out if self.open is None else self.parted(p, out)

    def settle(self, solid):
        """How far before the wall of the neck the chest stands where the collar closes, from the solid itself."""
        if self.seen is None: return
        kept, self.open = self.seen, None; y = np.arange(0, 24, .1); p = np.c_[np.full(len(y), self.mid[0]), self.mid[1]-y, np.full(len(y), kept[0][-1])]; full = np.flatnonzero(solid(p) < 0)
        if len(full): self.fall = float(self.neck(p[full[-1:]])[0][0]); self.open = kept if self.fall > .8 else None

    def parted(self, p, out):
        """Down an open collar the neck goes on to the throat, and from there the chest comes forward to where the collar closes. No outline shows it."""
        Z, left, right = self.open; i = np.flatnonzero((p[:, 2] < Z[0]+2.4) & (p[:, 2] > Z[-1]) & (p[:, 1] < self.mid[1]) & (out < 3) & (p[:, 0] > left.min()-1) & (p[:, 0] < right.max()+1))
        if not len(i): return out
        q = p[i]; d, _ = self.neck(q); z = -q[:, 2]; inside = np.minimum(q[:, 0]-np.interp(z, -Z, left), np.interp(z, -Z, right)-q[:, 0]); down = (Z[0]-q[:, 2])/max(Z[0]-Z[-1], 1e-3)
        lies = d-self.fall*smooth(.45, 1.05, down); lies = np.where(q[:, 2] > Z[0]+.8, np.minimum(np.minimum(lies, 1.7-d), Z[0]+2.2-q[:, 2]), lies)      # how far before the skin a place is, and higher up it is the chin's
        out = out.copy(); out[i] = np.maximum(out[i], np.minimum(lies, inside+.15)); return out


    def opening(self, p, more=0.):
        """The places before the neck where a collar stands open, and how far inside its two edges they lie."""
        Z, left, right = self.open; i = np.flatnonzero((p[:, 2] < Z[0]+3) & (p[:, 2] > Z[-1]+.5) & (p[:, 1] < self.mid[1]) & (p[:, 0] > left.min()-.5-more) & (p[:, 0] < right.max()+.5+more)); z = -p[i, 2]; return i, np.minimum(p[i, 0]-np.interp(z, -Z, left), np.interp(z, -Z, right)-p[i, 0])

    def bare(self, p, n):
        """The places at an open collar, how much each is as the picture from the front shows it, skin and the edge of the cloth beside it, how much it is the cut side of that cloth, which no picture has, and the cloth it is cut from."""
        if self.open is None: return np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, int)
        Z = self.open[0]; i, inside = self.opening(p, 3.5); z = p[i, 2]; ahead = -n[i, 1]/np.maximum(np.linalg.norm(n[i], axis=1), 1e-6)
        shown = np.maximum(smooth(-.05, .1, inside), smooth(-3.2, -2., inside)*smooth(Z[-1]+.5, Z[-1]+2, z)*(1-smooth(Z[0]-1, Z[0]+1, z)))*smooth(.25, .5, ahead); wall = smooth(-1., -.5, inside)*(1-smooth(.35, .7, ahead))*(1-smooth(Z[0]-.5, Z[0]+.5, z))*(1-shown); keep = shown+wall > .01; return i[keep], shown[keep], wall[keep], i[(inside < -.4) & (inside > -4) & (ahead > .3) & (z < Z[0])]


def sides(q, v, mid, top, low):
    """The outline either side of the neck, from `top` down, as centimetres from its middle. Threads of hair are no outline."""
    s = np.exp(v.v[3]); Z = np.arange(top, low, -STEP); u = q.on(v(np.c_[np.tile(mid, (len(Z), 1)), Z])); out = []; y0, y1 = (int(np.clip(u[:, 1].min()-s, 0, q.tall-1)), int(np.clip(u[:, 1].max()+s, 1, q.tall))); own = np.zeros(q.mask.shape, bool)
    if y1 > y0: own[y0:y1] = distance_transform_edt(~(distance_transform_edt(q.mask[y0:y1] > .5) > .3*s)) < .3*s
    for side in (-1, 1):
        x = np.full(len(Z), np.nan)
        for a, (cx, cy) in enumerate(u):
            if not (0 <= cy < q.tall and 0 <= cx < q.wide) or not own[int(cy), int(cx)]: continue
            line = own[int(cy), int(cx):] if side > 0 else own[int(cy), int(cx)::-1]; j = int(line.argmin())
            if not line[j] and j: x[a] = (j-(cx-int(cx))*side)/s
        out.append((side, x))
    return Z, u, s, out


def found(pictures, views, face, tell=lambda *a: None, each=map):
    """The collar, or None where the pictures show no neck that goes on behind one."""
    chin, mid = face[:, 2].min(), np.array([face[:, 0].mean(), face[:, 1].mean()]); some = [k for k in pictures if k in views and pictures[k].close and not pictures[k].tip and pictures[k].over is None]
    if len(some) < 6: return None
    mid = mid+[0, 9]; corners, walls = [], []
    for k, (Z, u, s, both) in zip(some, each(lambda k: sides(pictures[k], views[k], mid, chin+3, chin-9), some)):
        v = views[k]; r = v.turn[0][:2]/np.linalg.norm(v.turn[0][:2])
        for side, x in both:
            ok = np.isfinite(x)
            if ok.sum() < 30: continue
            x = gaussian_filter1d(np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]), 1.5); fall = np.gradient(x, STEP); n = int(np.argmin(np.where(ok, x, 99)[:100])); go = np.flatnonzero((fall > 1.1) & (np.arange(len(x)) >= n) & ok)
            if not len(go) or go[0]-n > 40 or fall[max(0, go[0]-5)] > .35: continue      # a bare neck goes over into its shoulders in a curve, and only a collar makes a corner
            g = max(n, go[0]-2); a = np.arctan2(*(side*r)); corners.append((a, Z[g])); h = np.arange(max(0, n-5), max(g-1, n+1)); walls += [(a, Z[i], x[i], 1/len(h)) for i in h]
    if len(corners) < 8: return None
    a, high = np.array(corners).T; b, z, x, much = np.array(walls).T; much = much*(1+4*(np.cos(b) < -.9)); z0 = float(np.median(z)); round_ = lambda t, a: t[0]*np.sin(a)+t[1]*np.cos(a)+np.hypot(t[2]*np.sin(a), t[3]*np.cos(a)); at_ = lambda t: round_(t, b)-t[4]*(z-z0)*np.cos(b); t = np.r_[0, 2, 4, 4., .2]
    for _ in range(12):                                                  # hair at the nape and a collar only ever make a neck look wider
        off = x-at_(t); w = np.sqrt(much/(1+(off/np.where(off > 0, .3, .7))**2)); t = least_squares(lambda s: np.r_[w*(at_(s)-x), .5*(s[2]-s[3]), .3*s[0], 3*(s[4]-.22)], t).x
    far = round_(t, AROUND); left = np.abs(at_(t)-x); at = np.degrees(a)
    # seen from the front a collar that rises to the back shows its back over its side, so the side is never higher than the outline, and may be lower
    M = np.stack([np.ones_like(a), np.cos(a), np.sin(a)], 1); rise = np.linalg.lstsq(M, high, rcond=None)[0]
    for _ in range(40): off = high-M @ rise; w = (.15+np.cos(a)**4)*np.where(off > 0, 1/(1+(off/.4)**2), 1.); rise = np.linalg.solve(M.T @ (M*w[:, None])+1e-6*np.eye(3), M.T @ (w*high))
    b = np.radians(np.arange(-180, 181)); edge = rise[0]+rise[1]*np.cos(b)+rise[2]*np.sin(b)-.3; tell("neck", far[::6].round(1), "leans", round(t[4], 2), "off by", np.quantile(left, [.5, .8]).round(2), "edge", edge[::30].round(1), "corners", len(corners)); c = Collar(mid, far, edge, chin-9., t[4], z0); c.seen = opened(pictures, views, c, chin, tell); return c


def opened(pictures, views, c, chin, tell=lambda *a: None):
    """Where the skin shows between the two sides of a collar, as the picture from the front has it: one even patch from the throat down, with the edges of the cloth round it."""
    some = [k for k in pictures if k in views and pictures[k].close and not pictures[k].tip and pictures[k].over is None and views[k].turn[1][1] > .97]
    if not some: return None
    k = max(some, key=lambda k: views[k].turn[1][1]); q, v = pictures[k], views[k]; s = np.exp(v.v[3]); grey = gaussian_filter(np.sqrt(np.clip(q.rgb, 0, 1)).mean(2), .05*s); step = np.hypot(*np.gradient(grey))*s; edge = c.edge[0]; at = lambda x, z: q.on(v(np.c_[x, np.full(len(x), c.mid[1]-c.far[36]), z]))
    seed = at(np.linspace(-1.5, 1.5, 9)+c.mid[0], np.full(9, edge+.5)).astype(int); near = at(np.array([-9., 9.])+c.mid[0], np.array([edge+1, chin-16])).astype(int); m = np.zeros(step.shape, bool); m[near[0, 1]:min(near[1, 1], q.tall), max(near[0, 0], 0):near[1, 0]] = True
    if not m.any(): return None
    even = m & (q.mask > .5) & (step < LINE); start = np.zeros(m.shape, bool); start[seed[:, 1].clip(0, q.tall-1), seed[:, 0].clip(0, q.wide-1)] = True; even = binary_opening(even, iterations=max(1, int(.12*s))); skin = binary_propagation(start & even, mask=even)
    Z = np.arange(edge+1, chin-16, -STEP*2); mid = at(np.full(len(Z), c.mid[0]), Z); left, right, rows = [], [], []
    for z, (cx, cy) in zip(Z, mid):
        if not 0 <= cy < q.tall: break
        x = np.flatnonzero(skin[int(cy)])
        if len(x) < s: break
        rows.append(z); left.append((x[0]-cx)/s+c.mid[0]); right.append((x[-1]-cx)/s+c.mid[0])
    tell("open collar", len(rows)*STEP*2, np.round(left[::10], 1), np.round(right[::10], 1))
    if len(rows)*STEP*2 < 4: return None         # it is closed
    c.front = k; return np.array(rows), gaussian_filter1d(np.array(left), 4), gaussian_filter1d(np.array(right), 4)
