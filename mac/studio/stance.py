"""The legs of a figure from pictures, below what hangs round them, and the boots they stand in.

No two pictures of somebody have the feet in quite the same spot, so what all their outlines hold between them is a melted stump.
How a leg is shaped they do agree on. Here every leg is a stack of rounded slices, and its shape and its own spot in every picture are found together."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.optimize import least_squares

ROUND = 2.4                                      # between an ellipse, 2, and a box: a boot has corners
LEVELS = np.r_[np.arange(.2, 16, 1.2), np.arange(17, 90, 3.)]


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


class Leg:
    """One leg from the ground up to `top`: at every height a middle, half its width and half its depth."""

    def __init__(self, limb, top):
        self.name, self.z = limb.name, LEVELS[LEVELS < top+4]; n = len(self.z); J, z = limb.joints, self.z; way = J[3]-J[2]; self.turn = self.out = .14*np.sign(J[2][0]); self.toe = np.sign(way[1]) or -1.
        self.c = np.stack([np.interp(-z, -J[:3, 2], J[:3, i]) for i in (0, 1)], 1); self.a = np.interp(-z, -J[:3, 2], limb.radii[:3]); self.b = self.a.copy(); low = 1-smooth(3, 12, z); self.c[:, 1] += 5.5*self.toe*low; self.b += 7*low; self.a = np.maximum(self.a, 4.)

    def numbers(self): return np.r_[self.c.ravel(), self.a, self.b, 10*self.turn]

    def told(self, x): n = len(self.z); self.c, self.a, self.b, self.turn = x[:2*n].reshape(n, 2), np.maximum(x[2*n:3*n], .8), np.maximum(x[3*n:4*n], .8), x[4*n]/10; return self

    def rim(self, way):
        """Where every slice ends in one direction of the ground."""
        s, c = np.sin(self.turn), np.cos(self.turn); dx, dy = way[0]*c+way[1]*s, -way[0]*s+way[1]*c; m = ROUND/(ROUND-1); u, v = np.abs(self.a*dx)+1e-6, np.abs(self.b*dy)+1e-6; h = (u**m+v**m)**(1/m); X, Y = self.a*np.sign(dx)*(u/h)**(m-1), self.b*np.sign(dy)*(v/h)**(m-1); return np.c_[self.c+np.stack((X*c-Y*s, X*s+Y*c), 1), self.z]

    def outside(self, p):
        """How far places lie outside it, on one height."""
        s, c = np.sin(self.turn), np.cos(self.turn); at = lambda v: np.interp(p[:, 2], self.z, v); x, y = p[:, 0]-at(self.c[:, 0]), p[:, 1]-at(self.c[:, 1]); X, Y, a, b = np.abs(x*c+y*s), np.abs(-x*s+y*c), at(self.a), at(self.b); r = ((X/a)**ROUND+(Y/b)**ROUND)**(1/ROUND); g = np.hypot((X/a)**(ROUND-1)/a, (Y/b)**(ROUND-1)/b)/np.maximum(r, 1e-6)**(ROUND-1); return (r-1)/np.maximum(g, 1e-3)


def found(limbs, pictures, views, top, hem=None, tell=lambda *a: None):
    """The legs as the pictures of the whole figure have them, or None where they show no legs apart. Above the hem of what hangs round them only their front shows."""
    legs = [Leg(l, top) for l in limbs if "leg" in l.name]; some = [k for k in pictures if not pictures[k].close and not pictures[k].tip and pictures[k].over is None]
    if len(legs) != 2 or len(some) < 4: return None
    around = np.radians(np.arange(0, 360, 30)); lines = {k: gaussian_filter(np.where(pictures[k].mask > .5, -distance_transform_edt(pictures[k].mask > .5), distance_transform_edt(pictures[k].mask <= .5)), .1*np.exp(views[k].v[3])) for k in some}; n = len(legs[0].z); N = 4*n+1; M = 2*len(some); start = np.concatenate([np.r_[l.numbers(), np.zeros(M)] for l in legs]); z = legs[0].z; run = [np.stack([np.interp(-z, -l.joints[:3, 2], l.joints[:3, i]) for i in (0, 1)], 1) for m in legs for l in limbs if l.name == m.name]; high = z > (hem or 1e3); under = smooth(0, 15, z-(hem or 1e3)); free = 1-smooth(top-25, top, z); own = [[np.interp(-z, -l.joints[:3, 2], l.radii[:3]) for l in limbs if l.name == m.name][0] for m in legs]

    across = np.array([views[k].turn[0][:2]/max(np.linalg.norm(views[k].turn[0][:2]), 1e-6) for k in some])

    def off(x):
        out = []
        for i, l in enumerate(legs): l.told(x[i*(N+M):])
        for i, l in enumerate(legs):
            t = x[i*(N+M)+N:(i+1)*(N+M)].reshape(-1, 2); other = legs[1-i]
            ring = np.stack([l.rim((np.cos(a), np.sin(a))) for a in around], 1)
            for j, k in enumerate(some):
                q, v = pictures[k], views[k]; size = np.exp(v.v[3]); r = v.turn[0][:2]/max(np.linalg.norm(v.turn[0][:2]), 1e-6)
                def far(p, mv): u = q.on(v(p))+mv*size*(free if len(p) == n else free[:9].repeat(len(around)) if len(p) > n else free[:1])[:, None]; return map_coordinates(lines[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest")/size
                for side in (1, -1):
                    e = l.rim(r*side); d = far(e, t[j]); g = np.r_[r*side, 0]; far_, near_ = (other.rim(r*a) @ g for a in (side, -side)); w = np.maximum(smooth(-1., 1., e @ g-far_), smooth(-.5, 1., near_-e @ g));      # an edge that lies before the other leg does not show
                    out.append(np.where(d > 0, np.clip(d, 0, 4), np.clip(d, -6, 0)*w*np.where(high, smooth(.8, .97, side*r[1]*l.toe), 1)))
                out.append(.4*np.clip(far(ring[:9].reshape(-1, 3), t[j]), 0, 4)/2)
                out.append([.6*np.clip(far(l.rim(np.array([0, l.toe]))[:1], t[j])[0], -3, 3)])
            for v, w in ((l.c[:, 0], .5), (l.c[:, 1], .35), (l.a, .6), (l.b, .35)): z = l.z; s = np.diff(v)/np.diff(z); out.append(w*np.diff(s)*np.where(z[1:-1] < 14, .7, 3+4*smooth(25, 40, z[1:-1])))
            out += [.25*t.ravel(), 3*(t[:, :1]*across).mean(0), 2*(t.mean(0)[1:]-np.mean([x[j*(N+M)+N:(j+1)*(N+M)].reshape(-1, 2)[:, 1].mean() for j in (0, 1)])), .03*(l.b-l.a)[l.z > 14], .8*(l.a[:2]-l.a[1:3]), .8*(l.b[:2]-l.b[1:3]), .8*(l.c[:2]-l.c[1:3]).ravel(),      # a sole is flat
                    [2*(l.turn-l.out)], *(w*under*v for w, v in ((1.2, l.c[:, 0]-run[i][:, 0]), (.15, l.c[:, 1]-run[i][:, 1]), (.3, l.a-own[i]), (.1, l.b-own[i])))]
        return np.concatenate(out)
    x = start.copy()
    res = least_squares(off, x, method="trf", loss="soft_l1", f_scale=.6, max_nfev=25, x_scale="jac")
    for i, l in enumerate(legs): l.up = -float(np.mean([res.x[j*(N+M)+N:(j+1)*(N+M)].reshape(-1, 2)[:, 1].mean() for j in (0, 1)]))
    e0, e1 = np.abs(off(x)).mean(), np.abs(off(res.x)).mean(); 
    for i, l in enumerate(legs):
        l.told(res.x[i*(N+M):]); t = res.x[i*(N+M)+N:(i+1)*(N+M)].reshape(-1, 2); by = np.linalg.lstsq(across, t[:, 0], rcond=None)[0]; l.c = l.c+by; t[:, 0] -= across @ by; t[:, 1] += l.up; low = l.z < 4; j = np.argmax(np.where(low, l.a*l.b, 0))
        for v, k in ((l.a, .99), (l.b, .99), (l.c, 1)): v[:j] = v[j]*k
    shift = {k: [res.x[i*(N+M)+N:(i+1)*(N+M)].reshape(-1, 2)[j] for i in (0, 1)] for j, k in enumerate(some)}; tell("legs", round(float(e0), 3), round(float(e1), 3), [round(float(np.degrees(l.turn)), 1) for l in legs]); return legs, shift


def solid(legs, top, h=.2):
    """Both legs as a fine box of cells."""
    from . import around as A
    reach = np.array([[l.c[:, i]-np.maximum(l.a, l.b), l.c[:, i]+np.maximum(l.a, l.b)] for l in legs for i in (0, 1)]).reshape(2, 2, 2, -1); lo, hi = reach[:, :, 0].min((0, 2))-1.5, reach[:, :, 1].max((0, 2))+1.5; up = legs[0].up; grid = A.Grid((*lo, up-1.2), (*hi, top+1), h); d = np.min([l.outside(grid.at-[0, 0, up]) for l in legs], 0); full = ((d < 0) & (grid.at[:, 2] > up)).reshape(grid.n); F = (distance_transform_edt(~full)-distance_transform_edt(full)).astype("f4")*h; return grid, gaussian_filter(F, .3/h)
