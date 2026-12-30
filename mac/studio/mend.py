"""A figure's shape, put right by what is seen.

The outlines of its pictures hold a figure between them, and that says little of what lies inside them: how deep a cheek is,
where a jaw turns, how far a brow stands out. Drawn from the camera of a picture it shows there. Its outline lies beside that of
the picture, and what is painted on it lies beside the same thing in the picture. Every picture tells that for its own side
only. Here all of them are asked at once for the one smooth change of the solid that brings every one of them home, and each
may say that its camera stood a little elsewhere. What they cannot agree on stays with the pictures, in lean.py."""
import json

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import block_diag, csr_matrix, diags, hstack, vstack
from scipy.sparse.linalg import cg

from . import drape, lean
from .crew import hands
from .threads import together

BODY, HEAD, FINE, MOST = 5., 1.6, .8, 1.5      # centimetres between two places that move, in the whole of it, in its head and once that lies right in a nose or a lip, and how far one may go in a round
DOUBT = .5                              # centimetres off at which a picture counts half: one picture alone may show something else than the rest
FIRM = np.r_[np.full(3, 60.), 40., .35, .35]      # how hard a camera is to turn, to bring nearer and to slide


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


class Field:
    """A smooth shift of the space round a figure, told at places a step apart."""

    def __init__(self, low, high, step):
        self.step, self.low = step, np.asarray(low, float)-2*step; self.n = np.ceil((np.asarray(high)-self.low)/step).astype(int)+4; self.d = np.zeros((*self.n, 3))

    def shares(self, p):
        """What each place gives to points, as a matrix. The curve through them has no crease."""
        q = np.clip((p-self.low)/self.step, 1, self.n-2.001); i = q.astype(int); f = q-i; w = np.stack(((1-f)**3, 3*f**3-6*f**2+4, -3*f**3+3*f**2+3*f+1, f**3), 1)/6
        o = np.arange(-1, 3); cell = lambda a: i[:, a, None]+o; at = ((cell(0)[:, :, None]*self.n[1]+cell(1)[:, None])[..., None]*self.n[2]+cell(2)[:, None, None]).reshape(len(p), 64)
        return csr_matrix((np.einsum("ni,nj,nk->nijk", *(w[:, :, a] for a in range(3))).reshape(len(p), 64).ravel(), at.ravel(), 64*np.arange(len(p)+1)), (len(p), int(self.n.prod())))

    def __call__(self, p):
        """How far points shift."""
        q = np.clip((np.asarray(p, float)-self.low)/self.step, 1, self.n-2.001).T; return np.stack(together(lambda a: map_coordinates(self.d[..., a], q, order=3, prefilter=False), range(3)), 1)

    def tied(self):
        """Each place and the ones beside it, as differences."""
        i = np.arange(self.n.prod()).reshape(self.n); a, b = (np.concatenate([np.take(i, r, k).ravel() for k in range(3) for r in [np.arange(self.n[k]-1)+e]]) for e in (0, 1)); m = np.arange(len(a)); one = np.ones(len(a))
        return csr_matrix((np.r_[one, -one], (np.r_[m, m], np.r_[a, b])), (len(a), i.size))


def told(p, n, picture, of, skip, firm=None):
    """What one picture says of a figure drawn as it saw it: the points that make the outline and how far each lies outside, and points inside with how far they are off. `of` tells how much each point goes by this picture."""
    view, own, drawn, photo, shown = picture; close = own[-3:].any(0).mean() > .12; s = float(np.exp(view.v[3])); at, far, _ = lean.outline(own, drawn, view, p, n, .12 if close else .2); at = at[~skip[at] & (of[at] > .02)]
    spots, off, sure = lean.matched(photo, shown, own, drawn, view, p, close); keep = ~skip[spots] & (of[spots] > .02); spots, off, sure = spots[keep], off[keep], sure[keep]
    if firm is not None: i = lean.spotted(p, n, view, firm[0]); spots, off, sure = np.r_[spots, i], np.r_[off, firm[1]-firm[0]], np.r_[sure, np.full(len(i), max(.12*sure.sum()/len(i), 1.))]
    gy, gx = np.gradient(far); return dict(view=view, s=s, at=at, at_p=p[at], far=far, slope=(gx, gy), spots=spots, off=off/s, sure=sure)


def solved(field, p, pictures, of, soft=1., still=.004, rounds=5):
    """The one change of the solid all of these agree on, and how far each camera has to go for it. `of` is how much every point goes by each picture."""
    N, K = field.d[..., 0].size, len(pictures); names = list(pictures); parts = []; D = field.tied()
    for k, name in enumerate(names):
        q = pictures[name]; view, s, at = q["view"], q["s"], q["at"]; u = view(p[at]); look = lambda f: map_coordinates(f, (u[:, 1]-.5, u[:, 0]-.5), order=1, mode="nearest")
        Jp, Jv = view.slope(p[at]); g = np.stack([look(f) for f in q["slope"]], 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True)*s, 1e-9); r = look(q["far"]); S = field.shares(p[at]); w = of[name][at]*300/max(len(at), 100)
        a = np.einsum("ni,nij->nj", g, Jp); parts.append((hstack([S.multiply(a[:, [j]]) for j in range(3)]).tocsr(), np.einsum("ni,nij->nj", g, Jv), -r, w, k))
        i = q["spots"]
        if len(i):
            Jp, Jv = view.slope(p[i]); S = field.shares(p[i]); w = of[name][i]*q["sure"]; w = w*600/max(w.sum(), 60)
            for e in (0, 1): parts.append((hstack([S.multiply(Jp[:, e, [j]]/s) for j in range(3)]).tocsr(), Jv[:, e]/s, q["off"][:, e], w, k))
    def camera(c, k): out = np.zeros((len(c), 6*K)); out[:, 6*k:6*k+6] = c; return csr_matrix(out)
    unit = np.concatenate([np.r_[np.ones(4), np.full(2, pictures[n]["s"])] for n in names])      # a camera slides in pixels, and counts in centimetres
    A = vstack([hstack((a, camera(c, k) @ diags(unit))) for a, c, _, _, k in parts]).tocsr(); b = np.concatenate([r for _, _, r, _, _ in parts]); w = np.concatenate([w for *_, w, _ in parts]); L = D.T @ D*soft*field.step+diags(np.full(N, still*field.step**3))
    hold = diags(np.r_[np.zeros(3*N), np.tile(FIRM, K)**2*3]); R = block_diag((L, L, L, csr_matrix((6*K, 6*K)))).tocsr()+hold; x = np.zeros(3*N+6*K); first = np.abs(b) < 2.5
    for _ in range(rounds):
        v = w*first/(1+((b-A @ x)/DOUBT)**2); H = (A.T @ diags(v) @ A+R).tocsr(); x, _ = cg(H, A.T @ (v*b), x0=x, M=diags(1/np.maximum(H.diagonal(), 1e-9)), rtol=1e-4, maxiter=400)
    d = x[:3*N].reshape(3, N).T; d *= np.minimum(1, MOST/np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)); field.d = d.reshape(*field.n, 3)
    return {n: x[3*N+6*k:3*N+6*k+6]*unit[6*k:6*k+6] for k, n in enumerate(names)}


def turned(n, go, p, much, step=.1):
    """The way a surface faces once the space round it has shifted."""
    J = np.stack([(go(p+e)-go(p-e)-2*e)/(2*step)*much for e in np.eye(3)*step], 2)+np.eye(3); out = np.linalg.solve(J.transpose(0, 2, 1), n[..., None].astype(float))[..., 0]; return (out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)).astype("f4")


def apart(told, of):
    """How far a figure is from all of its pictures, in centimetres: its outlines and what is painted on it. None where no picture shows enough of its outline."""
    some = {n: q for n, q in told.items() if len(q["at"]) > 200 and of[n][q["at"]].sum() > 1}
    if not some: return None
    line = [np.average(np.minimum(np.abs(map_coordinates(q["far"], (u[:, 1]-.5, u[:, 0]-.5), order=1, mode="nearest")), 2.5), weights=of[n][q["at"]]) for n, q in some.items() for u in [q["view"](q["at_p"])]]
    inner = [np.average(np.minimum(np.linalg.norm(q["off"], axis=1), 2.5), weights=q["sure"]*of[n][q["spots"]]) for n, q in told.items() if len(q["spots"]) > 40 and (q["sure"]*of[n][q["spots"]]).sum() > 1e-6]; return float(np.mean(line)+np.mean(inner or [0]))


def head(figure, close):
    """How much a place goes by the close pictures: the head and the neck, where there are any."""
    chin = figure.chin if close and figure.chin is not None else 1e9; return lambda p: smooth(chin-10, chin-4, p[:, 2])


def holder(bind):
    """The bone that holds each point most. The first of its four may be an empty place."""
    return np.take_along_axis(bind["bone"], bind["weight"].argmax(1)[:, None], 1)[:, 0]


def arms(figure, p):
    """The points of the arms, and how much of a shift each point takes. No two pictures hold an arm alike, so a shoulder goes with the trunk and the rest of the arm stays."""
    own, still = np.zeros(len(p), bool), np.ones(len(p)); bone = holder(figure.bind); k = figure.scale
    for i, l in enumerate(figure.limbs):
        if "arm" in l.name: m = (bone >= figure.start[i]) & (bone < figure.start[i+1]); own |= m; still[m] = 1-along(l.joints/k, p[m])
    return own, still


def along(j, p): return smooth(1, 9, (p-j[0]) @ (j[1]-j[0])/np.linalg.norm(j[1]-j[0]))


def move(body, top, high):
    """Where points go: with the whole of it, and further up more and more with the head."""
    def go(p):
        h = high(p)[:, None]; return p+((1-h)*body(p) if body else 0)+(h*top(p) if top else 0)
    return go


def reshaped(z, figure, go, still):
    """Everything that is kept of a figure, with the space round it shifted: skin, joints, and the cloth, which has to settle again."""
    k = figure.scale; out = dict(z); p = z["p"].astype(float); part = lambda q, much: q+(go(q)-q)*much; much = still[:, None]
    out["p"], out["n"] = part(p, much).astype("f4"), turned(z["n"], go, p, much)
    if "lugs" in z: out["lugs"] = go(z["lugs"]).astype("f4")
    limbs = json.loads(str(z["limbs"]))
    for q in limbs: j = np.array(q["joints"], float); q["joints"] = part(j, 1-along(j, j)[:, None] if "arm" in q["name"] else 1.).tolist()
    out["limbs"] = json.dumps(limbs); bind = out["bind"] = z["bind"].copy(); bind["middle"] = part(bind["middle"]/k, much)*k
    if "cloth.knots" in z:
        c = {q[6:]: z[q] for q in z if q.startswith("cloth.")}
        for q in ("knots", "form"):
            if q in c: c[q] = (go(c[q]/k)*k).astype("f4")
        b = c["bodies"] = c["bodies"].copy(); b[:, :3], b[:, 4:7] = go(b[:, :3]/k)*k, go(b[:, 4:7]/k)*k; [c.pop(q, None) for q in ("pull", "hang")]; out.update({"cloth."+q: v for q, v in {**c, **drape.settled(c)}.items()})
    return out
