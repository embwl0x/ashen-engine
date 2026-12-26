"""Hair in cm. Give who hair="bob", hair=dict(like="bob",part=-3,wet=.6) or hair=dict(length=18,curl=.2).
Part is X at the brow. Sweep carries hair back, volume lifts it, shaved shortens the sides.
Twist into ropes with clump, comb back in rows with rows, or tie at ponytail [x,y,z].
Wet flattens and gathers. Loose lets strands escape. Beard and moustache are lengths too."""
from functools import cache
import os
import numpy as np
from scipy.spatial import cKDTree

from .clay import smooth_line
from .sculpt import Figure, norm, pigment, xyz
EYES = 156.8                                                              # how high the pupils are
# Two indexed vertices per point. Leave room for the paths, their derivatives and the packed mesh.
ROOM = min(2**31-1,os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")//1024) if hasattr(os,"sysconf") else 2**31-1


def slope(clay, part, p, e=.06):
    """Which way is out of a part, and how far out each point is."""
    T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], "f4"); q = (p[:, None]+T*e).reshape(-1, 3)
    d = clay.distance(part, q, 2.).reshape(-1, 4); return norm((d[..., None]*T).sum(1)), d.mean(1)


BARE = "There is no place here for it to grow. Hair, brows, lashes and beards belong on a person, a part with from: body. Cover anything else with fur"


def scatter(mesh, count, rng, pick=None):
    """Points spread evenly over a mesh (vertices, normals, looks, corners), only where pick says so."""
    p, n, _, i = mesh; t = i.reshape(-1, 3)
    if pick is not None: t = t[pick(p[t].mean(1))]
    if not len(t): raise ValueError(BARE)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]; area = np.linalg.norm(np.cross(b-a, c-a), axis=1); area = np.cumsum(area)
    dice,u,v = rng.random((count,3)).T; k = np.searchsorted(area,dice*area[-1]).clip(max=len(t)-1); u,v = u[:,None],v[:,None]; over = (u+v > 1)[:, 0]; u[over], v[over] = 1-u[over], 1-v[over]
    t = t[k]; return p[t[:, 0]]+u*(p[t[:, 1]]-p[t[:, 0]])+v*(p[t[:, 2]]-p[t[:, 0]]), norm(n[t[:,0]]*(1-u-v)+u*n[t[:,1]]+v*n[t[:,2]])


def ribbons(path, width, color, *, taper=(.75, 1, .9, .2), scale=.01):
    """Strands as ribbons. Rays meet them flat and the camera sees them turned to face it."""
    path = np.asarray(path, "f4"); n, K = path.shape[:2]; u = np.linspace(0, 1, K); T = norm(np.gradient(path, axis=1)).astype("f4")
    pick = np.where(np.abs(T[..., 2:]) < .95, np.array([0, 0, 1.], "f4"), np.array([0, 1., 0], "f4")); side = norm(np.cross(T, pick)).astype("f4")
    h = (np.broadcast_to(width, n)[:, None]*np.interp(u, np.linspace(0, 1, len(taper)), taper)[None]*.5).astype("f4"); s = np.zeros((n, K, 2, 6), "f4")
    color = np.asarray(color, "f4"); s[..., :3] = color[:, None, None] if color.ndim == 2 else color[:, :, None]; s[..., 3] = u[None, :, None]; s[..., 4] = np.stack((h, -h), -1)*scale; s[..., 5] = -11
    p = np.stack((path+side*h[..., None], path-side*h[..., None]), 2)*scale; i = (np.arange(n*K).reshape(n, K)*2).astype("u4"); a, b = i[:, :-1].ravel(), i[:, 1:].ravel()
    out = Figure(p.reshape(-1, 3), np.repeat(T.reshape(-1, 3), 2, 0), s.reshape(-1, 6), np.stack((a, a+1, b, b, a+1, b+1), 1).ravel()); out.alive = 11; return out


def shades(color, n, rng, spread=.16, light=.06):
    """Neighbours differ a little, and a few strands catch the light."""
    c = np.asarray(color, float)*np.exp(rng.normal(0, spread, (n, 1))+rng.normal(0, .04, (n, 3))); c[rng.random(n) < light] *= 1.7; return np.clip(c, 0, .9)


COATS = dict(fur=dict(grow="fur",on="hide",length=2), feathers=dict(grow="fur",on="wing",length=6,vane=1.2,width=.08))


def fur(clay, mesh, part, color=None, *, length=2., lie=(0, 1, -.35), count=None, width=.02, vane=0., spread=.35, curl=0., bare=None, seed=11):
    """Grow fur or feathers in the painted colours. Give lie for direction, vane across a feather and width of each rib in cm."""
    rng = np.random.default_rng(seed); p, _, s, i = mesh; t = i.reshape(-1, 3); area = np.linalg.norm(np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]), axis=1).sum()/2
    if width<=0 or length<=0:
        raise ValueError("Give positive length and width, for instance length 2 and width .02")
    count = max(1,int(count or 2*area/(length*max(width,vane))))
    ribs = max(1,round(vane/width)) if vane else 0
    if count*(1+2*ribs)*7>ROOM:
        raise ValueError(f"The coat exceeds room for {ROOM} points. Give fewer roots or a wider strand, for example count 12000 and width .05")
    r, n = scatter(mesh, count, rng); K = 7; u = np.linspace(0, 1, K)[None, :, None]; lie = np.asarray(lie, float); way = norm(lie-(n @ lie)[:, None]*n+rng.normal(0, spread*.5, (count, 3)))
    clump = r[rng.integers(0, count, max(1, count//14))]; near = clump[cKDTree(clump).query(r, workers=-1)[1]]-r; long = length*rng.uniform(.65, 1.1, (count, 1, 1))
    if bare: long *= np.clip(bare(r)/(1.05*length), .72 if vane else .1, 1)[:,None,None]
    path = r[:, None]+long*(way[:, None]*(.80*u+.12*u*u)+n[:, None]*(.52*u-.34*u*u))+near[:, None]*(.08 if vane else .45)*u**1.5
    if curl: a = np.cross(way, n); turn = 6.283*u*curl+rng.uniform(0, 6.283, (count, 1, 1)); path = path+(a[:, None]*np.sin(turn)+n[:, None]*np.cos(turn))*u*length*.12
    path[..., 2] = np.maximum(path[..., 2], p[:, 2].min())
    ink = s[cKDTree(p).query(r)[1],:3] if color is None else np.asarray(color)
    ink = np.clip(ink*np.exp(rng.normal(0,.14,(count,1))),0,.95)
    if vane:
        # Split the vane into ribs on either side of the shaft, all carried by the same root.
        a = np.linspace(-1,1,2*ribs+1)[None,:,None,None]
        fan = vane*np.sin(np.pi*u)**.72
        across = norm(np.cross(way,n))[:,None,None]
        path = path[:,None]+fan*(.5*a*across+abs(a)*(.31*way[:,None,None]-.14*n[:,None,None]))
        ink = ink[:,None]*(.79+.48*(a[:,:,0]==0)+.21*a[:,:,0]+rng.normal(0,.07,(count,len(a[0]),1)))
        path,ink = path.reshape(-1,K,3),ink.reshape(-1,3)
    return ribbons(path,width*rng.uniform(.8,1.2,len(path)),ink[:,None]*(.62+.5*u),taper=(1,.9,.6,.12))


# Where the hair begins, as a height above the pupils for every direction from the face (0) round to the nape (180).
LINE = np.array([(0, 6.6), (14, 6.5), (28, 5.85), (40, 4.6), (50, 3.2), (58, 1.8), (64, .7), (69, -.4), (74, -1.0), (79, -.5), (84, 1.2), (94, 2.4), (106, 1.3), (116, -1.2), (124, -3.9), (138, -5.9), (160, -6.6), (180, -6.7)])


def above_line(p):
    """How far above the hairline points of the head are, in the head's own frame."""
    a = np.degrees(np.arctan2(np.abs(p[:, 0]), -p[:, 1])); return p[:, 2]-np.interp(a, LINE[:, 0], LINE[:, 1])


def smooth_(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def aside(p):
    """True off the ears, for points in the head's own frame. No hair grows on them."""
    return ~((np.abs(p[:, 0]) > 6.5) & (p[:, 1] > -.7) & (p[:, 1] < 2.6+.25*np.clip(p[:, 2], -4, 2)) & (p[:, 2] < 1.9))


def scalp(looks, p, color, o=(0, 0, EYES), strength=.75, hairline=0, recession=0):
    """The skin under the hair takes some of its colour, fading out at the hairline."""
    q = p-np.asarray(o, float); a = strength*np.clip((above_line(q)-retreat(q,hairline,recession))/1.6, 0, 1)*(q[:, 2] > -7)*(np.abs(q[:, 0]) < 7.8); a = (a*a*(3-2*a))[:, None]*1.; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+np.asarray(color)*1.4*a; return out


def stubbled(looks, p, color, o=(0, 0, EYES), strength=.26):
    """Shaved skin keeps a shadow of the beard."""
    a = strength*shaved(p-np.asarray(o, float))[:, None]; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+(np.asarray(color)*1.1+.012)*a; return out


CHIN = np.array([(0, -4.5), (13, -4.7), (22, -5.5), (36, -5.5), (50, -4.6), (62, -3.5), (74, -2.0), (84, -.4), (85, -30), (180, -30)])


def shaved(q):
    """How much beard a place on the face has, 0 to 1, in the head's own frame. The lips stay clear."""
    a = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]-.5)); top = np.clip((np.interp(a, CHIN[:, 0], CHIN[:, 1])-q[:, 2])/1.1, 0, 1); low = np.clip((q[:, 2]+12.6+.05*a)/1.6, 0, 1)
    lips = np.clip((np.hypot(q[:, 0]/2.55, (q[:, 2]+6.7)/1.12)-1)/.25, 0, 1); return top*low*np.where(q[:, 1] < -6, lips, 1)*np.clip((84-a)/14, 0, 1)*np.where(q[:, 2] < -9.5, np.clip((62-a)/22, 0, 1), 1)


def retreat(q,hairline,recession):
    return hairline+recession*np.clip((2-q[:,1])/6,0,1)*(1.3+2*np.sin(q[:,0]*.39)**2)


def locked(lines, rng, *, count=2600, twist=.8, points=26):
    """Strands along drawn locks. A lock is [[x, y, z, radius], ...] from root to tip, a little twisted and thin at its end."""
    out, wide = [], []
    for line in lines:
        q = smooth_line(np.array([[*p, *([.5] if len(p) < 4 else [])] for p in line], float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]; u = np.linspace(0, 1, points)
        r = np.interp(u, s/s[-1], q[:, 3]); n = max(12, int(count*min(1.6, (q[:, 3].max()/.6)**1.5))); long = rng.uniform(.86, 1.03, n); at = np.clip(u[None]*long[:, None], 0, 1); mid = np.stack([np.interp(at, s/s[-1], q[:, k]) for k in range(3)], -1)
        d = np.gradient(np.stack([np.interp(u, s/s[-1], q[:, k]) for k in range(3)], -1), axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); a = np.empty_like(d); a[0] = np.cross(d[0], [.3, .5, .81]); a[0] /= np.linalg.norm(a[0])
        for k in range(1, points): a[k] = a[k-1]-d[k]*(a[k-1] @ d[k]); a[k] /= np.linalg.norm(a[k])
        b = np.cross(d, a); turn = rng.uniform(0, 6.283, (n, 1))+twist*6.283*u[None]*s[-1]/30; far = np.sqrt(rng.random((n, 1)))*(1+.22*np.sin(3*turn[:, :1]+1))*r[None]; stray = np.cumsum(rng.normal(0, .02, (n, points, 3)), 1)*np.clip(r.max(), .1, .6)*u[None, :, None]
        out.append(mid+(far*np.cos(turn))[..., None]*a[None]+(far*np.sin(turn)*.62)[..., None]*b[None]+stray); wide.append(rng.uniform(.8, 1.25, n))
    return np.concatenate(out), np.concatenate(wide)


def streaked(x, seed=0.):
    """Lighter and darker lines side by side, never quite the same: about 1, for a place `x` across the hair."""
    line = lambda f, sharp, k: np.maximum(np.sin(x*f+k*seed+1.9*np.sin(x*f*.23+seed+k)), 0)**sharp
    return 1+.20*np.sin(x*3+seed)+.07*np.sin(x*29+seed*5)+.75*line(7.3, 16, 2)+.45*line(13.1, 12, 5)-.38*line(5.7, 7, 3)


def sheet(q, rng, *, points=26):
    """Strands laid side by side between lines drawn from root to tip, one line alone being a wisp. `bulge` rounds the middle up off `out`."""
    from scipy.interpolate import CubicSpline
    u = np.linspace(0, 1, points); lines = []
    for l in q["lines"]:
        a = smooth_line(np.array(l, float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; lines.append(np.stack([np.interp(u*s[-1], s, a[:, k]) for k in range(3)], -1))
    lines = np.array(lines); seed = float(rng.uniform(0, 6.283)); length = np.linalg.norm(np.diff(lines[0], axis=0), axis=1).sum()
    if len(lines) == 1:
        r = float(q.get("wide", .14)); n = max(24, int(900*r)); a = rng.uniform(0, 6.283, (n, 1, 1)); far = np.sqrt(rng.random((n, 1, 1)))*r*np.interp(u, [0, .3, 1], [.8, 1, .12])[None, :, None]; t = np.gradient(lines[0], axis=0); x = np.cross(t, [.3, .5, .81]); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(t, x); y /= np.linalg.norm(y, axis=1, keepdims=True)
        return lines[0][None]+far*(np.cos(a)*x+np.sin(a)*y), rng.uniform(.8, 1.2, n), np.full(n, 1.35)
    across = np.linalg.norm(np.diff(lines, axis=0), axis=2).sum(0).max(); n = int(q.get("count", 620*across)); v = np.sort(rng.uniform(-1, 1, n)); at = CubicSpline(np.linspace(-1, 1, len(lines)), lines, bc_type="natural")(v) if len(lines) > 2 else lines[0]+(lines[1]-lines[0])*(v[:, None, None]*.5+.5)
    t = np.gradient(at, axis=1); wide = np.broadcast_to(lines[-1]-lines[0], at.shape); up = np.cross(t, wide); up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-9); up *= np.sign((up*(at-np.asarray(q["middle"], float))).sum(2, keepdims=True)); full = np.sin(np.pi*np.clip(u*.9+.05, 0, 1))[None, :, None]
    lift = float(q.get("bulge", .3))*(1-v**2)[:, None, None]*full+rng.uniform(-.12, .04, (n, 1, 1))*full; rows = .10*np.sin(v*across*2.1+seed)[:, None, None]*full
    long = rng.uniform(.90, 1.02, n)[:, None]*u[None]; path = at+up*(lift+rows); path = path+(rng.normal(0, .05, (n, 1, 3))*u[None, :, None]); k = np.clip(long*(points-1), 0, points-1.001); i = k.astype(int); f = (k-i)[..., None]; row = np.arange(n)[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f, rng.uniform(.8, 1.25, n), np.clip(streaked(v*across*.5, seed)+.60*np.abs(v)**14, .35, 2)


def clear(clay, path, gap, parts=("skin",)):
    """Push strands out of the body."""
    q = path.reshape(-1, 3).copy(); K = path.shape[1]; free = np.tile(np.arange(K) > 1, len(path))
    for part in parts:
        d = clay.distance(part, q, 1.5); m = np.flatnonzero((d < gap) & free)
        if len(m): n, far = slope(clay, part, q[m].astype("f4")); q[m] += n*(gap-far)[:, None]
    return q.reshape(path.shape)


def dull(make):
    """Brows and lashes hardly glint."""
    def own(*a, **k): f = make(*a, **k); f.surface[:, 5] = -11.4; return f
    return own


def faced(clay, part, q):
    """Points of the front view on a face, and the way out of it there."""
    hit = clay.snap(part, FRONT, q); n, far = slope(clay, part, hit)
    if len(q) and np.median(np.abs(far)) > 1: raise ValueError(BARE)
    return hit, n


def brows(clay, color, o=(0, 0, EYES), seed=5, count=2600, thick=1., volume=1., part="skin"):
    rng = np.random.default_rng(seed); path, tone = [], []; o = np.asarray(o, float); K = 9; u = np.linspace(0, 1, K)
    for s in (-1, 1):
        t = np.sort(rng.beta(1.05, 1.1, count)); arch = 1-min(1., (thick-1)/.45); mid = np.stack((np.interp(t, [0, .3, .62, 1], [1.4, 2.5, 3.85, 5.3]), np.interp(t, [0, .15, .3, .46, .62, .8, 1], np.array([1.12, 1.24, 1.36, 1.46, 1.50, 1.34, .96])+arch*np.array([-.02, .03, .13, .23, .33, .28, .06]))), 1); wide = thick*np.interp(t, [0, .12, .5, .8, 1], [.26, .40, .37, .23, .05])*volume; mid[:, 1] -= .1*(thick-1)*2
        v = np.clip(rng.normal(0, .5, count), -1, 1); root = mid+np.stack((-.12*v, v*wide+.10*arch), 1); a = np.radians(np.interp(t, [0, .15, .5, 1], [78, 50, 20, -16])-22*v*np.interp(t, [0, .3, 1], [.3, 1, .6])+rng.normal(0, 7, count)); long = np.interp(t, [0, .3, .8, 1], [.50, .74, .68, .48])*rng.uniform(.7, 1.1, count)
        bend = np.radians(rng.normal(-24, 8, count))[:, None]*u; ang = a[:, None]+bend; step = np.stack((np.cos(ang), np.sin(ang)), -1)*(long/(K-1))[:, None, None]; q = root[:, None]+np.cumsum(step, 1)-step[:, :1]
        hit, n = faced(clay, part, np.column_stack((q[..., 0].ravel()*s+o[0], q[..., 1].ravel()+o[2]))); rise = (.012+.085*np.sin(np.pi*np.clip(u*.8, 0, 1))[None]*rng.uniform(.5, 1.3, (count, 1))).ravel(); path.append((hit+n*rise[:, None]).reshape(count, K, 3)); tone.append(shades(color, count, rng))
    return dull(ribbons)(np.concatenate(path), .0098, np.concatenate(tone), taper=(.8, 1, .7, .15))


FRONT = tuple(np.array(v, float) for v in ((0, 1, 0), (1, 0, 0), (0, 0, 1)))


def lashes(clay, color, o=(0, 0, EYES), seed=7, long=1., part="skin"):
    from .human import EYE
    rng = np.random.default_rng(seed); out = []; wide = []; scale = long; o = np.asarray(o, float); K = 10; u = np.linspace(0, 1, K)[None, :, None]; E = np.array(EYE)
    for s in (-1, 1):
        for line, n, long, up, lift in ((E[1:7], 170, .50, 1, .03), (np.vstack((E[6:], E[:1]))[::-1], 70, .24, -1, -.05)):
            t = np.sort(rng.random(n)); x = np.interp(t, np.linspace(0, 1, len(line)), line[:, 0]); z = np.interp(t, np.linspace(0, 1, len(line)), line[:, 1])+lift+rng.uniform(0, .05, n)*up
            hit, _ = faced(clay, part, np.column_stack((x*s+o[0], z+o[2]))); l = long*np.interp(t, [0, .25, .75, 1], [.45, .75, 1.12, 1.2])*rng.uniform(.6, 1.1, n)*scale
            fan = (x-3.0)/1.4*.62+rng.normal(0, .10, n); fan += .72*(np.round(fan*11)/11-fan); d = norm(np.stack((s*fan, np.full(n, -1.), np.full(n, -.12 if up > 0 else -.35)), 1)); curve = np.stack((0*l, .18*l, up*np.where(up > 0, .70, .25)*l), 1)
            q = hit[:, None]+d[:, None]*l[:, None, None]*u+curve[:, None]*u**2.2; out.append(q); wide.append(np.full(n, .0105 if up > 0 else .0055))
    q = np.concatenate(out); return dull(ribbons)(q, np.concatenate(wide), shades(np.asarray(color)*.16, len(q), rng), taper=(1, .95, .6, .08))


def brow(a,m):
    return 1.46+.39*np.sin((a-1.72)*1.04)+.44*(m["arch"]-1)


@cache
def forehead():
    from scipy.spatial import Delaunay
    from .head import kit
    b = kit()[0][:9409]
    front = np.flatnonzero((b[:,1]<-4)&(b[:,2]>EYES+.42))
    return front,Delaunay(b[front][:,[0,2]])


def fringe(p,w,m,j,add):
    from scipy.sparse import csr_matrix
    from .head import detail
    rng = np.random.default_rng(w["seed"])
    front,patch = forehead()
    count = (410,76)[j]
    sign = rng.choice([-1,1],count)
    a = rng.uniform(1.13,4.72,count)
    u = np.linspace(0,1,6)
    along = a[:,None]+rng.uniform(.6,.99,(count,1))*u
    thick = rng.normal(0,.14,(count,1))*np.clip(m["brow"],.45,1.8)
    z = brow(along,m)+thick*(1.53-.23*along)+(.27-.07*a[:,None]+rng.normal(0,.074,(count,1)))*u
    line = np.stack((sign[:,None]*along,z+EYES),2).reshape(-1,2)
    # Carry every point of a strand on its triangle, including when the brow lifts.
    i = patch.find_simplex(line)
    i[i<0] = patch.find_simplex(np.clip(line[i<0],[-4,EYES+1],[4,EYES+3]))
    tri = patch.transform[i]
    uv = np.einsum("nij,nj->ni",tri[:,:2],line-tri[:,2])
    ids = front[patch.simplices[i]]
    weights = np.maximum(0,np.column_stack((uv,1-uv.sum(1))))
    weights /= weights.sum(1,keepdims=True)
    guide = detail("lashes")
    row = rng.integers(0,len(guide),count)
    v = (np.arange(len(row))+rng.random(len(row)))*16/len(row)+1
    a,c = guide[row,v.astype(int)],guide[row,v.astype(int)+1]
    # Let the lid steer both ends through a blink. Bow the shaft out of the eye.
    top = (row%6<3)[:,None]
    tip = u*rng.uniform(.48,.96,(len(row),1))*np.where(top,1,.48)
    end = np.where(v%1<.5,a[:,-1],c[:,-1])
    ids = np.vstack((ids,np.repeat(np.column_stack((a[:,0],c[:,0],end)),6,0)))
    side = (1-tip)*(v[:,None]%1)
    weights = np.vstack((weights,np.stack((1-tip-side,side,tip),2).reshape(-1,3)))
    M = csr_matrix((weights.ravel().astype("f4"),ids.ravel(),np.arange(len(ids)+1)*3),shape=(len(ids),len(p)))
    path = (M@p).reshape(-1,6,3)
    path[:count,:,1] -= .014+.026*np.sin(u*np.pi)
    path[count:] += (p[c[:,-1]]-p[a[:,-1]])[:,None]*((v%1-(v%1>=.5))[:,None]*tip)[:,:,None]
    path[count:,:,1] -= .026+.39*u*(1-u)
    path[count:,:,2] += top*u*(.34*u-.17)
    tone = np.minimum([.19,.16,.14],w["hair"]["tone"])*.76+.19*pigment(w["skin"]["color"])
    f = ribbons(path,np.repeat([.012,.007],count)*(1+j*.5),tone[None]*rng.uniform(.64,1.18,(len(path),1)))
    add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5],f.normals)
    return M


HAIR = dict(bob=dict(length=22,curl=.14,volume=.95,blunt=.94), fade=dict(length=7,curl=.28,shaved=.99),
    buzz=dict(length=.65,curl=.1), afro=dict(length=12,curl=1.24,volume=1.58), locs=dict(length=29,curl=.28,clump=1),
    cornrows=dict(length=9,rows=11,clump=.8,curl=0,volume=.5,loose=.28), braid=dict(length=33,braid=True,curl=.1),
    ponytail=dict(length=29,ponytail=[0,10,161],curl=.25), bun=dict(length=16,bun=[0,8,165,4],curl=.2),
    undercut=dict(length=13,shaved=1,sweep=1,curl=.16), bedhead=dict(length=9,curl=.56,loose=2.7,volume=1.6),
    wig=dict(length=25,grey=.98,part=0,curl=.77,clump=.83,volume=1.5), mane=dict(length=38,curl=.48,volume=1.45),
    moustache=dict(length=5,curl=.35,moustache=2.3), beard=dict(length=8,curl=.3,beard=5), stubble=dict(length=3,curl=.1,stubble=1),
    coiled=dict(length=14,curl=1.32,volume=1.15),cropped=dict(length=3,shaved=.88),shaved=dict(length=.45),
    knot=dict(length=13,bun=[0,10,161,4]),tied=dict(length=25,ponytail=[0,10,159]),braided=dict(length=32,braid=True))
HAIR.update({"judge's wig":HAIR["wig"],"full beard":HAIR["beard"]})


def line(q,h):
    x,y,z = q.T
    return above_line(q)-retreat(q,h.get("hairline",0),h.get("recession",0))+.16*np.sin(2*x+y)+.1*np.sin(5*y-4*x)


def beard(clay,mesh,color,o=(0,0,EYES),*,length=.12,count=26000,seed=9,moustache=None,grey=0,width=.015):
    rng = np.random.default_rng(seed)
    lip = lambda q: smooth_(-6.8,-5.9,q[:,2])*smooth_(3,1.85,abs(q[:,0]))
    r,n = scatter(mesh,count,rng,lambda p: shaved(p-o)>.01)
    x,y,z = (r-o).T
    upper = lip(r-o)
    size = length+upper*((min(length,2.3) if moustache is None else moustache)-length)
    keep = (rng.random(len(r))<shaved(r-o))&(size>.005)
    r,n,size = r[keep],n[keep],size[keep,None,None]
    u = np.linspace(0,1,6 if max(length,moustache or 0)<.6 else 12)[None,:,None]
    way = xyz(upper*np.tanh(x*3)*1.45-.24*x*(1-upper),.1,-1)[keep]
    way = norm(way-.82*n*(n*way).sum(1,keepdims=True)+rng.normal(0,.19,r.shape))
    run = size*rng.uniform(.57,1.17,size.shape)*u
    path = r[:,None]+way[:,None]*run+n[:,None]*(1-np.exp(-run))*(1.2-.56*u)
    path += np.cross(n,way)[:,None]*np.sin(run*3.7)*.11*u
    ink = np.where(rng.random((len(r),1))<grey,[.38,.36,.33],color)
    return dull(ribbons)(path,width*rng.uniform(.8,1.25,len(r)),shades(ink,len(r),rng)[:,None]*(.57+.57*u))


def comb(w,m,j):
    """Grow from the measured head after face(w,m,j,add). Return the head bone's mesh or None."""
    from .head import kit
    h = w["hair"]
    trim = min((g["trim"] for g in w["wear"] if "trim" in g),default=None)
    if trim==0 or h.get("density",1)<=0 or not (h.get("length",8) or h.get("bun") or h.get("locks")): return
    v = m["_vault"]
    mesh = v,norm(v-[0,.8,EYES+1]),None,kit()[2][:22288]
    if "ink" not in h: h = dict(h,ink=[1,1,1],tone=[1,1,1],grey=0)     # the crowd dyes it per person
    f = hair(None,mesh,h["ink"],seed=w["seed"],j=j,trim=trim,**{k:v for k,v in h.items() if k!="color"})
    if f is None: return
    f.wind = w.get("wind",[0,0])
    return f


def hair(clay,mesh,color,o=(0,0,EYES),*,length=8,part=-1.9,volume=1,sweep=.45,curl=.25,clump=.55,blunt=0,
         loose=1,wet=0,shaved=None,rows=0,braid=False,bun=None,ponytail=None,locks=(),sheets=(),streaks=0,
         count=None,seed=3,over=("skin",),j=0,trim=None,**h):
    rng = np.random.default_rng(seed)
    curl = max(curl,0)
    coil = smooth_(.63,1.27,curl)
    gather = ponytail or ([0,10,157] if braid else None)
    many = count or (6600,1280,209,36)[j]
    steps = 26 if count or clay else (19,12,6,4)[j]+round((length*curl*.48+length*1.06*braid+8*bool(bun))/(j+1))
    if steps<2 or steps*many>ROOM:
        from .schema import Problem
        raise Problem("who.hair",f"Give positive lengths and stay within {ROOM} strand points. Reduce length or curl, for example {{length:30,curl:.6}}.")
    u = np.linspace(0,1,steps)[None,:,None]
    def scalp(v): return (above_line(v-o)>min(-.68,h.get("hairline",0)-.68))&aside(v-o)&(v[:,2]>o[2]-7)
    r,n = scatter(mesh,many,rng,scalp)
    rng = np.random.default_rng([seed,17])
    edge = line(r-o,h)
    x,y,z = (r-o).T
    split = x-part*np.clip((5-y)/12,0,1)+.09*np.sin(2*y)
    keep = rng.random(many)<smooth_(-.62,.19,edge)*(1-.8*np.exp(-(split/.13)**2)*(y<2))
    if not length and not bun: keep[:] = False
    r,n,edge,split = r[keep],n[keep],edge[keep],split[keep]
    # A lock keeps its guide as the lens draws closer. Never average across the part.
    clump += (1-clump)*wet
    guides = min(len(r),round((475-388*smooth_(.68,1,clump))*(1+.7*coil)))
    if guides:
        rng = np.random.default_rng([seed,27])
        a = np.column_stack((r,2*np.sign(split)))
        pick = cKDTree(a[:guides]).query(a)[1]
        root,out = r[:guides],n[:guides]
        x,y,z = (root-o).T
        top,front = smooth_(1,9,z),smooth_(2,-6,y)
        side = np.tanh(split[:guides]*3)
        free = loose*(1-.88*wet)
        puff = volume*(1-.66*wet)
        if bun or gather:
            pins = np.reshape(bun or [*gather,0],(-1,4))
            at = pins[cKDTree(pins[:,:3]).query(root)[1]]
            t = np.clip(u/.57,0,1)
            centre = np.array(o)+[0,.9,1.4]
            p = root[:,None]*(1-t)+at[:,None,:3]*t-centre
            p += xyz(side*.8,0,1.5)[:,None]*np.sin(np.pi*t)
            rad = np.linalg.norm(p/[7.7,9.6,9.6],axis=2,keepdims=True)
            path = centre+p*(1+np.maximum(0,(1+.1*puff*np.sin(np.pi*t))/np.maximum(.05,rad)-1)*smooth_(0,.14,t))
            v = np.clip((u-.57)/.43,0,1)
            phase = rng.uniform(0,6.28,(guides,1,1))
            if bun:
                turn = phase+v*5
                arc = np.sin(v*np.pi)*at[:,None,3:4]
                path += np.concatenate((arc*np.cos(turn),arc*(.7+.55*np.cos(phase)),arc*np.sin(turn)),2)
            else:
                turn = (pick[:guides]%3)[:,None,None]*2.094+length*.43*v
                fan = 1.55*np.sin(phase)*smooth_(0,.28,v)
                path += np.concatenate((2.1*np.sin(turn) if braid else fan,4.7*v+(1.35*np.sin(2*turn) if braid else fan*np.cos(phase)),-length*v+0*phase),2)*smooth_(0,.09,v)
        else:
            fade = (1-coil)*smooth_(15,5,length)*.81 if shaved is None else shaved
            long = length*(1-fade*smooth_(7,1,z))*(1-.46*coil)
            long *= 1-blunt*.50*(1-top)
            # Follow the curve of the skull until gravity wins. Slip past the ear and divide at the shoulder.
            whorl = np.exp(-((y-4)/3)**2-(x/4)**2)
            way = xyz(side*(.89-.55*sweep)-(y-4)*whorl,.16+sweep*front+.42*(1-front)+x*whorl,.3*front-.85*(1-top))
            if rows: way = xyz(0,1,-.15) + 0*out
            way = norm(way-out*(way*out).sum(1,keepdims=True)+rng.normal(0,.145*free,out.shape))
            d = norm(way+out*(puff*(.12 if rows else .42+1.06*coil)))
            q = root-o
            points = [root]
            for k in range(1,steps):
                t = k/(steps-1)
                X,Y,Z = q.T
                brow = smooth_(-2,-7,Y)*smooth_(9,5,abs(X))*smooth_(9,4,Z)
                low = smooth_(-8,-15,Z)
                d[:,2] = np.minimum(d[:,2],.9-.89*(1-coil)*smooth_(8.6,12.6,Z))
                d = norm(d+xyz(side*brow*.55-.025*X*low,brow*.43+np.where(y<0,-.6,.6)*low*smooth_(9,4,abs(Y)),-(.17+.38*t)*(1-.93*coil))*long[:,None]/(steps-1))
                q = q+d*long[:,None]/(steps-1)
                lift = puff*(.32+.69*top+.6*coil)*smooth_(0,4,t*long)
                rad = q-[0,1,1.35]
                dist = np.linalg.norm(rad/[7.5,9.55,9.6],axis=1)
                q += norm(rad)*np.maximum(0,8*(1-dist)+lift)[:,None]
                q[:,0] += np.sign(X)*smooth_(4,1,abs(Y-.6))*smooth_(5,1,abs(Z))*np.maximum(0,8.65-abs(q[:,0]))
                d = norm(q+o-points[-1])
                points.append(q+o)
            path = np.stack(points,1)
            path[:,1:-1] = .25*(path[:,:-2]+2*path[:,1:-1]+path[:,2:])
            path[:,:,0] *= 1-.16*smooth_(9,14,abs(path[:,:,0]))
            # Tight coils fill the space between neighbouring locks.
            path += coil*(root[:,None]+out[:,None]*long[:,None,None]*u-path)
            if rows:
                X,Y,Z = path.transpose(2,0,1)
                angle = np.arctan2(X,Z+1-o[2])
                spacing = np.pi/rows
                lane = spacing*np.round(angle[:,0:1]/spacing)
                turn = (lane-angle)*smooth_(0,.22,u[...,0])
                path = xyz(X*np.cos(turn)+(Z+1-o[2])*np.sin(turn),Y,Z+(Z+1-o[2])*(np.cos(turn)-1)-X*np.sin(turn))
        # Curl around a common spine. Only loose ends depart far from it.
        phase = rng.uniform(0,6.28,(guides,1,1))
        turn = phase+6.283*u*length/h.get("pitch",14/(1+2*curl**3))
        wave = h.get("wave",curl*1.38)*min(length/6,1)*u**.62*(1-.63*wet)
        if bun or gather: wave = wave*smooth_(.58,1,u)*(.13 if bun or braid else 1)
        path += wave*np.concatenate((np.sin(turn),np.cos(turn),.38*np.sin(turn+1)),2)
        path[:,1:-1] = .22*(path[:,:-2]+path[:,2:])+.56*path[:,1:-1]
        path = path[pick]+(r-r[pick])[:,None]*(1-clump*smooth_(0,.53,u))
        if bun or gather: path -= (r-r[pick])[:,None]*(1-clump)*smooth_(0,.56,u)
        if blunt:
            # Level only the ends that have reached the sides. The brow still sweeps away from the eyes.
            past = smooth_(-6,-1,path[:,-1:,1])+smooth_(4,7,abs(path[:,-1:,0]))
            path[:,:,2] += blunt*smooth_(.48,.96,u[:,:,0])*(o[2]+12-length-path[:,-1:,2])*np.minimum(1,past)
        if rows: path += n[:,None]*(.36+.22*np.sin(3.6*u*length+pick[:,None,None]%3*2))*smooth_(0,.2,u)
        if clump>.78 and not (gather or bun or rows):
            twist = smooth_(.78,1,clump)*smooth_(0,.35,u)
            path += twist*np.concatenate((.37*np.sin(turn[pick]*2),.34*np.cos(turn[pick]*2),0*turn[pick]),2)
        # Coil tips scatter in three dimensions, even on the side of the head.
        if coil: path += rng.normal(0,.42*coil,path.shape)*u
        fly = rng.random((len(r),1,1))<.033*free
        path += rng.normal(size=(len(r),1,3))*u*(.13*free+.66*fly+.19*clump**4+.35*bool(gather))*min(length/6,1)
        path += n[:,None]*np.sin(np.pi*u)*rng.normal(0,.23*free,(len(r),1,1))*min(length/5,1)
        # The short, flat growth under lifted locks breaks up the scalp between their roots.
        if j<2 and not (gather or bun):
            low = (rng.random(len(r))<.28)&(edge<2.6)
            normal = n[low,None]
            lie = path[low,2:3]-r[low,None]
            lie = norm(lie-normal*(normal*lie).sum(2,keepdims=True))
            path[low] = r[low,None]+min(length,2)*u*(lie+normal*(.34-.36*u))
        short = (edge<.38)&(rng.random(len(r))<.63)
        run = np.where(short,rng.uniform(.045,.29,len(r)),rng.uniform(.92,1,len(r)))
        t = u[...,0]*(steps-1)*run[:,None]
        i = np.minimum(t.astype(int),steps-2)
        a = np.arange(len(r))[:,None]
        path = path[a,i]+(path[a,i+1]-path[a,i])*(t-i)[...,None]
        wide = np.where(short,.27,1)*np.where(fly.ravel(),.36,1)
        # Drop the few locks that double back through a lid instead of emerging at the temple.
        X,Y,Z = (path-o).transpose(2,0,1)
        clear_face = ~((Y<-4)&(abs(X)<6.4)&(Z<3.7)&(Z>-10)).any(1)
        path,wide = path[clear_face],wide[clear_face]
    else: path,wide = np.empty((0,steps,3)),np.empty(0)
    if locks:
        p,b = locked(locks,rng,count=int(many*.07)+1,points=steps)
        path,wide = np.concatenate((path,p)),np.r_[wide,b]
    tone = np.ones(len(path))
    for q in sheets:
        p,b,dye = sheet(q,rng,points=steps)
        tone = np.r_[tone,dye*q.get("tone",1)]
        path,wide = np.concatenate((path,p)),np.r_[wide,b]
    if not len(path): return
    if trim is not None:
        path[:,:,:2] *= 1-.24*smooth_(156,161,path[:,:,2:3])
        path[:,:,2] = np.minimum(path[:,:,2],o[2]+trim)
    if clay: path = clear(clay,path,.035,over)
    grey = rng.random((len(path),1))<h.get("grey",0)
    ink = np.where(grey,[.5,.47,.42],color)
    # A distant ribbon stands for many fibres of different colours.
    ink += (np.asarray(h.get("tone",color))-ink)*(.11,.44,.68,.88)[j]
    ink = shades(ink,len(path),rng,.22)*tone[:,None]
    if streaks: ink *= 1+streaks*(streaked(path[:,0,0:1])-1)
    ink = ink[:,None]*(.32+.59*smooth_(0,.71,u))*(1-.48*wet)
    width = .011*(40000/many)**.82*h.get("density",1)*h.get("thickness",1)
    if clay: width = min(width,.075)
    f = ribbons(path,width*wide*rng.uniform(.68,1.35,len(wide)),ink,taper=(.77,1,.94,.81,.08+.44*blunt))
    if j>=2 and len(path)>8 and not (gather or bun or locks or sheets):
        # Join neighbouring locks under the loose tips. Leave space over the face.
        from scipy.spatial import ConvexHull
        ids = np.arange(len(path))*steps+round((steps-1)*.72)
        d = norm(path.reshape(-1,3)[ids]-o-[0,1,1])
        t = ConvexHull(d).simplices
        gap = np.linalg.norm(np.diff(d[t[:,[0,1,2,0]]],axis=1),axis=2).max(1)
        t = t[gap<(.68 if j==2 else 1.06)*min(1,h.get("density",1))]
        f.corners = np.r_[f.corners,(2*ids[t]).astype("u4").ravel()]
    if not clay:
        wave = path[:,0]@[.75,.44,.17]
        sway = (.89+.16*np.sin(wave)+.09*np.sin(1.9*wave)).repeat(2*steps)
        f.surface[:,3] *= np.clip((1.59-f.positions[:,2])/.17,0,1)*(0 if bun else sway)
        f.surface[:,5] = -11.45-.35*wet
    return f
