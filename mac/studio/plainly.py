"""What stands before a plain backdrop, and where its joints are, for a computer without Apple Vision.

Vision knows a person from any side. Here the backdrop gives the outline of every picture away, the joints are read off
the picture from the front, and the one from behind has to agree. The outlines from the side say how deep they lie. That
makes one set of joints in the round, and every picture is told where it shows them, so all of them speak of one stance."""
from functools import cache
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_fill_holes, binary_opening, distance_transform_edt, gaussian_filter, gaussian_filter1d, label, map_coordinates
from scipy.spatial import cKDTree

from . import around
from .crew import hands
from .match import View
from .place import native
from .schema import Problem
from .shared import put
from .threads import together

ROUND = 2.3                                      # 2 makes a head an ellipse seen from above, and more leaves more of its corners
LEAST = 200                                      # how many pixels tall somebody has to be for the joints to be found
HANDS, FEET = ("shoulder_1", "forearm", "hand"), ("upLeg", "leg", "foot")
STILL = "On Linux the face of a figure from pictures does not move, whatever pictures it is given. For one that speaks or feels here use a sculpture, as describe s.sculpt and describe speech tell"
PART = {"neck_1": "neck", "shoulder_1": "shoulder", "forearm": "elbow", "hand": "wrist", "upLeg": "hip", "leg": "knee", "foot": "ankle"}


@cache
def needed():
    """Whether nothing here finds the figure in a picture by itself. A Mac does."""
    return not hasattr(native(), "ashen_picture_notice")


def cut_of(file):
    """Where the outline of a see-through picture is kept, beside the picture itself, which has no room for it."""
    file = Path(file); return file.parent.parent/"outlines"/(file.stem+".png")


def through(im):
    """The outline of a see-through picture, or None for one that is not."""
    alpha = im.getchannel("A")
    if alpha.getextrema()[0] > 127: return None
    alpha.thumbnail((2048, 2048), Image.LANCZOS); return alpha


def keeps(im, file):
    """Whether just this outline is kept already, or none where the picture has none."""
    cut, alpha = cut_of(file), through(im)
    if alpha is None or not cut.is_file(): return alpha is None and not cut.is_file()
    was = np.asarray(Image.open(cut).convert("L"), int); return was.shape == alpha.size[::-1] and np.abs(was-np.asarray(alpha, int)).max() < 3      # another version of the same library rounds a little differently


def keep(im, file):
    """Keep the outline of a see-through picture. One that is not has none, nor has it that of a picture which had its name before."""
    cut, alpha = cut_of(file), through(im)
    if alpha is None: cut.unlink(missing_ok=True)
    else: cut.parent.mkdir(exist_ok=True); put(cut, alpha)


def seen(rgb, file, mirrored=False):
    """The outline of what a picture shows, as Vision answers. What is wrong with it stands in `odd`."""
    if mirrored: masks, found = seen(rgb[:, ::-1], file); return masks[..., ::-1], found
    cut = cut_of(file); found = {"people": [], "faces": []}; none = np.zeros((0, *rgb.shape[:2]), "f4")
    mask = np.asarray(Image.open(cut).resize(rgb.shape[1::-1], Image.LANCZOS), "f4")/255 if cut.is_file() else outlined(rgb)
    if mask is None: return none, {**found, "odd": "plain"}
    own = mask > .5; near = max(1, round(.008*len(rgb))); name, n = label(distance_transform_edt(~own) < near); size = np.bincount(name[own], minlength=n+1)      # a gap as thin as that is a line on the figure
    if not own.any(): return none, found
    if size.max() < .92*size.sum(): found["odd"] = "whole"
    return np.where(own & (name != size.argmax()), 0, mask).astype("f4")[None], found


def outlined(rgb):
    """The figure before a plain backdrop, to the pixel, or None where the backdrop is not plain. The backdrop goes on beyond the picture, so a head right under its edge is seen too."""
    from .figures import backdrop, outline, rim_of
    e = int(np.ceil(.033*len(rgb)))+2; wide = np.pad(rgb.astype(float), ((e, 0), (e, e), (0, 0)), mode="edge"); rim = rim_of(*wide.shape[:2]); told = backdrop(np.stack([gaussian_filter(wide[..., c], .7) for c in range(3)], -1), rim)
    if told is None: return None
    off, noise, shade = told; bare = off < max(.03, noise); sure = binary_opening((off > max(.12, 2.5*noise)) & ~shade) & ~rim; maybe = outline(np.dstack((wide, np.ones(rim.shape)))) > .5      # colours next to those of the backdrop, and shadows
    return gaussian_filter((sure | ~bare & (maybe | binary_fill_holes(sure))).astype("f4"), .8)[e:, e:-e]


# ---- one stance in all of them ---------------------------------------------------------------------
def level(pictures):
    """The pictures that show the whole figure from the side, with both arms."""
    return {n: q for n, q in pictures.items() if not (q.empty or q.close or q.tip or q.over or q.bare)}


def named(joints):
    """Joints as anybody calls them."""
    words = [" ".join([*([k.split("_")[0]] if k[:5] in ("left_", "right") else []), PART.get(k.split("_", 1)[-1] if k[:5] in ("left_", "right") else k, "hips")]) for k in joints]; return ", ".join(words[:-1])+" and "+words[-1] if len(words) > 1 else words[0]


def without(names):
    """How to go on without some of the pictures."""
    return "leave out what does not belong with set "+json.dumps({n: None for n in names})


def drawn(pictures):
    """The pictures that somebody gave. What stands in for a side nobody has cannot be put right by itself."""
    return {n: q for n, q in pictures.items() if not q.mirrored}


def shown(q, whole):
    """How much of the figure a picture shows from the top down, by how wide it is at every height beside one from across that shows all of it."""
    a, b = ((p.mask[p.rows[0]:p.rows[-1]+1] > .5).sum(1)/len(p.rows) for p in (whole, q)); z = np.linspace(0, 1, 200); some = np.arange(.1, 1.05, .01); on = lambda at, w: np.interp(at, np.linspace(0, 1, len(w)), w)
    return some[int(np.argmin([np.minimum(np.abs(on(z*s, a)-s*on(z, b))/np.maximum(on(z*s, a), .01), .5).mean() for s in some]))]


def cropped(pictures):
    """The pictures that the figure runs out of at the lower edge, where no whole one from about that side makes up for it. Head and shoulders alone are a close picture, which only the front cannot do with, and soles that touch the edge are all there."""
    mine = {n: q for n, q in pictures.items() if not (q.empty or q.tip or q.over or q.bare)}; ends = {n for n, q in mine.items() if q.close or (q.mask[-2:] > .5).any()}; out = set()
    def missing(n):
        q = mine[n]; away = {m: abs(around.turned(o.side-q.side)) for m, o in mine.items() if m != n and m not in out and not o.close}
        if min(away.values(), default=180) < 50: return False
        across = max((m for m in away if m not in ends), key=away.get, default=None); much = shown(q, mine[across]) if across and away[across] > 130 else None
        return much is None or not (much <= .5 and abs(q.side) > 50 or much > .97 and not q.close)
    while more := {n for n in ends-out if missing(n)}: out |= more      # one that is cut off itself makes up for no other
    return out


def checked(pictures):
    """Say what is wrong with the pictures themselves, all of them at once, before anything is made of them."""
    pictures = drawn(pictures); odd = lambda what: sorted(n for n, q in pictures.items() if q.found.get("odd") == what); some = level(pictures)
    rest = lambda n: f", or {without(n)}" if len(pictures) > len(n) else ""
    if n := odd("plain"): raise Problem("set", f"The backdrop is not plain in {', '.join(n)}, or the edge cuts through the figure, so Ashen cannot tell one from the other. Use pictures that show all of it before one even colour, or PNGs with a transparent backdrop{rest(n)}")
    if n := odd("whole"): raise Problem("set", f"The figure falls to pieces in {', '.join(n)}: something else stands beside it, or part of it has the colour of the backdrop. Use a backdrop of another colour with nothing else before it{rest(n)}")
    if n := sorted({n for n, q in some.items() if (own := q.mask > .5)[:2].any() or own[:, :2].any() or own[:, -2:].any()}.union(cropped(pictures))): raise Problem("set", f"The figure is cut off by the edge in {', '.join(n)}. Use pictures that show all of it with a margin around{rest(n)}")
    if n := sorted(n for n, q in some.items() if len(q.rows) < LEAST): raise Problem("set", f"The figure is only {min(len(some[a].rows) for a in n)} pixels tall in {', '.join(n)}, too small to find its joints. Use pictures that show it at least 600 pixels tall{rest(n)}")


def strangers(some):
    """The pictures whose colours, height for height, are nowhere in those taken from beside them: of somebody else, or in another light. What a side shows is seen at the edge from its neighbours too."""
    def spots(q): step = max(1, len(q.rows)//250); m = q.mask[::step, ::step] > .5; y, x = np.nonzero(m); return np.c_[4*(y*step-q.rows[0])/len(q.rows), gaussian_filter(q.rgb, (step/2, step/2, 0))[::step, ::step][y, x]]
    has = dict(zip(some, together(lambda n: spots(some[n]), some))); out = []
    for n, q in some.items():
        near = [has[k] for k, o in some.items() if 20 < abs(around.turned(o.side-q.side)) < 160]
        if near and (cKDTree(np.concatenate(near)).query(has[n], workers=hands())[0] > .15).mean() > .4: out.append(n)
    return sorted(out)


def camera(q):
    """Where a picture was taken from, as its name and its outline say."""
    own = q.mask > .5; y, x = np.nonzero(own); lo, hi = np.percentile(y, (25, 75)); v = View([*around.seen_from(q.side), np.log(len(q.rows)/around.TALL), 0, 0], 6*around.TALL, [0, 0, around.TALL/2]); return View([*v.v[:4], float(np.median(x[(y > lo) & (y < hi)])), float(q.rows[0]-v([[0, 0, around.TALL]])[0][1])], v.far, v.mid)


def read(q, behind=False):
    """The joints on one picture from the front or from behind, in centimetres: how far to its left and how high. None where nobody seems to stand there."""
    from .figures import ARMS, draft
    own = q.mask[q.rows[0]:q.rows[-1]+1]; k = 600/len(own); im = Image.fromarray(own).resize((round(q.wide*k), 600), Image.BILINEAR); m = np.pad(np.asarray(im, float), 30)[:, ::-1 if behind else 1]
    parts = draft(np.dstack((np.zeros((*m.shape, 3)), m)), "person", {**ARMS, "front": [(.21, .34), (.32, .45)]})["parts"]; v = camera(q); s = np.exp(v.v[3])*k; mid = v.v[4]*k+30; mid = m.shape[1]-mid if behind else mid; at = lambda p: np.array([(p[0]-mid)/s, around.TALL-(p[1]-30)/s])
    out = {"neck_1": at(parts["head"]["points"][0])}
    for side in ("left", "right"): out.update({f"{side}_{k}": at(p) for limb, names in (("arm", HANDS), ("leg", FEET)) for k, p in zip(names, parts[f"{side}_{limb}"]["points"])})
    high = {k: np.mean([out[f"{s}_{k}"][1] for s in ("left", "right")])/around.TALL for k in FEET}; apart = (np.diff((m > .5).astype(int), axis=1) > 0).sum(1) > 1
    return out if .5 < out["neck_1"][1]/around.TALL < .92 and .25 < high["upLeg"] < .62 and high["foot"]+.08 < high["leg"] < high["upLeg"]-.08 and apart.mean() > .08 else None


def stand(pictures):
    """Tell every whole picture where it shows the joints of the one who stands in all of them. Someone who does not hold still, or is not the same, is said."""
    checked(pictures); some = level(pictures)
    if not some: return
    beside = lambda way: min((n for n in some if abs(around.turned(some[n].side-way)) <= 25), key=lambda n: abs(around.turned(some[n].side-way)), default=None); front, back, *sides = (beside(a) for a in (0, 180, 90, -90)); sides = [n for n in sides if n]
    if not (front or back): return                                     # from beside nobody can tell its joints apart, and it moves as one piece
    if odd := strangers(drawn(some)): raise Problem("set", f"These pictures do not show the same person or thing in the same light: many of the colours in {', '.join(odd)} are nowhere in the pictures from beside {'it' if len(odd) == 1 else 'them'}. Every picture has to show the same one in the same clothes and light"+(f". Have {'it' if len(odd) == 1 else 'them'} drawn or taken again, or {without(odd)}" if 2*len(odd) < len(some) else ""))
    seen = [q for n, behind in ((front, False), (back, True)) if n and (n == front or not some[n].mirrored) and (q := read(some[n], behind))]
    if not seen: return                                                # a thing, which moves as one piece
    if len(seen) == 2:
        far = {k: float(np.linalg.norm(seen[0][k]-seen[1][k])) for k in seen[0]}; apart = [k for k in far if far[k] > (14 if "hand" in k or "forearm" in k else 11)]
        if apart: raise Problem("set", f"Ashen is not sure where the {named(apart)} {'is' if len(apart) == 1 else 'are'}: {front} and {back} say something else, by {max(far[k] for k in apart):.0f} cm on someone 170 cm tall. Every picture has to show the same person holding the same pose, best with both arms straight out to the sides at 45 degrees and the feet apart. Have one of the two drawn again to match the other, or {without([back])}")
    views = {n: camera(q) for n, q in some.items()}
    if away := sorted(n for n, q in drawn(some).items() if backwards(q, views[n])): raise Problem("set", f"The feet in {', '.join(away)} point to the other edge of the picture than {'its name says' if len(away) == 1 else 'their names say'}. 90 is the side that faces the right edge of the picture and -90 the left. Put {'it' if len(away) == 1 else 'them'} right with set {json.dumps({n: round(-some[n].side) for n in away})}")
    J = {k: np.mean([q[k] for q in seen], 0) for k in seen[0]}; J = deep({k: np.array([v[0], 0, v[1]]) for k, v in J.items()}, some, views, sides)
    names = list(J); P = np.array([J[k] for k in names]); off = {}
    for n, q in some.items():
        v = views[n]; size = np.exp(v.v[3]); slide = np.arange(-6, 6.1, .5); u = v(P); held = [np.minimum(inside(q, u+[a*size, 0], size), 3).sum()-.02*a*a for a in slide]; u = u+[slide[int(np.argmax(held))]*size, 0]      # its middle is seen a little off where an arm hangs otherwise
        far = -inside(q, u, size)
        if (far > 5).any() and not q.mirrored: off[n] = [names[i] for i in np.flatnonzero(far > 5)]; continue
        y, x = near_(q, u); u = np.where((far > 0)[:, None], np.stack((x, y), 1)+.5, u); q.body = {f"{k}_joint" if k != "root" else k: p for k, p in zip(names, u)}; q.found["people"] = [{k: [*map(float, p), 1.] for k, p in q.body.items()}]
    if off:
        for q in some.values(): q.body = {}; q.found["people"] = []
        n = max(off, key=lambda n: len(off[n])); raise Problem("set", f"{', '.join(sorted(off))} {'does' if len(off) == 1 else 'do'} not show the pose of the others: seen from the side {'its name says' if len(off) == 1 else 'their names say'}, the {named(off[n])} would lie beside the figure in {n}. Every picture has to show the same person holding the same pose. Put a side right that was read wrong, such as set {json.dumps({n: round(some[n].side)})}, or {without(sorted(off))}")
    return dict(zip(names, P))


def inside(q, u, size):
    """How deep in the outline dots of a picture lie, in centimetres."""
    return -map_coordinates(q.away, [u[..., 1]-.5, u[..., 0]-.5], order=1, mode="nearest")/size


def near_(q, u):
    """The dots of the figure nearest to these."""
    at = distance_transform_edt(~binary_erosion(q.mask > .5, iterations=2), return_distances=False, return_indices=True); i = np.clip(u.astype(int), 0, [q.wide-1, q.tall-1]); return at[:, i[:, 1], i[:, 0]]


def across(q, view, low, high):
    """From where to where the outline reaches between two heights, in centimetres from the middle of the picture's camera, or None."""
    size = np.exp(view.v[3]); rows = slice(*np.clip([int(view([[0, 0, z]])[0][1]) for z in (high, low)], 0, q.tall)); x = np.flatnonzero((q.mask[rows] > .5).any(0)); return None if not len(x) else (np.array([x[0], x[-1]+1])-view.v[4])/size


def backwards(q, view):
    """Whether the feet of someone seen from the side point the other way than the side says. A long skirt tells nothing."""
    way = np.sin(np.radians(q.side)); foot, shin = across(q, view, 1, 6), across(q, view, 14, 20); return bool(abs(way) > .9 and foot is not None and shin is not None and np.ptp(shin) < 24 and (foot.sum()-shin.sum())/2*np.sign(way) < -4)


def deep(J, some, views, sides):
    """The joints in the round. From the side the middle of the outline says how far back someone is at that height, and where an arm shows beside the body, every picture has a say."""
    def middle(z): out = [-x.mean()/np.sin(np.radians(some[n].side)) for n in sides if (x := across(some[n], views[n], z-2, z+2)) is not None]; return float(np.mean(out)) if out else 0.
    for a in ("left", "right"): J[f"{a}_upLeg"][2] += .2*(J[f"{a}_upLeg"][2]-J[f"{a}_leg"][2])      # a thigh turns a little above where the legs part
    out = {**J, "root": np.mean([J["left_upLeg"], J["right_upLeg"]], 0)}; back = float(np.median([middle(np.mean([J[k][2] for k in some_])) for some_ in (("neck_1",), ("left_shoulder_1", "right_shoulder_1"), ("left_upLeg", "right_upLeg"), ("left_leg", "right_leg"))])); step = np.arange(-25, 25.1, 1.)
    for k, p in out.items():
        arm = any(a in k for a in HANDS); p[1] = back+{"forearm": 1., "hand": -3.}.get(k.split("_")[-1], 0.) if arm else middle(p[2]); r, loose = (3., 9.) if arm else (5., 3.); line = p+step[:, None]*[0, 1, 0]; cost = (step/loose)**2
        for n, q in some.items(): cost = cost+(1-np.minimum(inside(q, views[n](line), np.exp(views[n].v[3])), r)/r)**2
        p[1] += step[int(cost.argmin())]
    return out


# ---- the solid ---------------------------------------------------------------------------------------
def sparse(found, pictures):
    """Whether no picture looks from between the front and the side, or the other way round, so nothing shows how round it is there."""
    views = found["views"]; way = np.sort([around.side_now(views[k]) % 180 for k in level({k: q for k, q in pictures.items() if k in views})]); return not len(way) or np.diff(np.r_[way, way[0]+180]).max() >= 50


def rounded(field, found, pictures, tell=lambda *a: None):
    """A head is round. From the front and the side alone the outlines leave it with corners, and there the face from the front stands beside its own profile. So where no picture shows it from halfway it is as wide and as deep as both say at every height, and round in between."""
    views, joints = found["views"], found["joints"]; whole = level({k: q for k, q in pictures.items() if k in views}); way = np.sort([around.side_now(views[k]) % 180 for k in whole])
    if joints is None or not whole or np.diff(np.r_[way, way[0]+180]).max() < 50: return
    turned_ = lambda k: abs(np.sin(np.radians(around.side_now(views[k])))); ahead, beside = min(whole, key=turned_), max(whole, key=turned_); neck = np.asarray(joints["neck_1_joint"], float); z = np.arange(neck[2]+2, field.body[0].at[:, 2].max(), .3); steps = np.arange(0, 30, .1); axes, reach = [], []
    if turned_(beside) < .9: return
    for k in (ahead, beside):
        q, view = whole[k], views[k]; axis = view.turn[0]*[1, 1, 0]; axis /= np.linalg.norm(axis); both = []
        for way_ in (1, -1):
            line = neck*[1, 1, 0]+z[:, None, None]*[0, 0, 1]+way_*steps[None, :, None]*axis; dots = q.on(view(line.reshape(-1, 3))); gone = (map_coordinates(q.away, [dots[:, 1]-.5, dots[:, 0]-.5], order=1, mode="nearest") > 0).reshape(len(z), -1); both.append(np.where(gone.any(1), steps[gone.argmax(1)], np.nan))
        axes.append(axis); reach.append(both)
    ok = np.isfinite(np.array(reach)).all((0, 1)) & (np.array(reach).sum(1) > 4).all(0)      # not above the head, nor where it goes on past the end of the line
    if ok.sum() < 20: return
    wide, off = ([gaussian_filter1d(np.interp(z, z[ok], v[ok]), 2) for v in some] for some in (((a+b)/2 for a, b in reach), ((a-b)/2 for a, b in reach)))
    for grid, F in [field.body, *([field.top] if field.top else [])]:
        f = F.ravel(); i = np.flatnonzero((f < 2.5) & (grid.at[:, 2] > z[0])); p = grid.at[i]; r = [np.abs(((p-neck) @ a-np.interp(p[:, 2], z, o))/np.interp(p[:, 2], z, w)) for a, o, w in zip(axes, off, wide)]
        new = ((r[0]**ROUND+r[1]**ROUND)**(1/ROUND)-1)*np.minimum(*(np.interp(p[:, 2], z, w) for w in wide))-12*(1-around.smooth(z[0], z[0]+6, p[:, 2])); f[i] = np.maximum(f[i], new); F[...] = f.reshape(F.shape)
    tell("rounded", ahead, beside, np.round(wide, 1)[:, ::20].tolist())


def slimmed(field, found, pictures, tell=lambda *a: None):
    """Arms held out are as deep as they are wide. From the front and the side alone the outlines leave every arm as deep as all that is behind and before the body at its height, a rucksack too, for nothing but a picture from halfway round shows air there. With those an arm may be half as deep again, and what floats before or behind it goes: every outline that could tell has the body there."""
    views, joints = found["views"], found["joints"]; whole = level({k: q for k, q in pictures.items() if k in views}); way = np.sort([around.side_now(views[k]) % 180 for k in whole])
    if joints is None or not whole: return
    halfway = np.diff(np.r_[way, way[0]+180]).max() < 50
    n = min(whole, key=lambda k: abs(np.sin(np.radians(around.side_now(views[k]))))); q, view = whole[n], views[n]; right, deep = view.turn[0]*[1, 1, 0], view.turn[1]*[1, 1, 0]; flat = lambda p: np.stack((p @ right, p[..., 2]), -1); size = np.exp(view.v[3])
    for side in ("left", "right"):
        a = np.array([joints[f"{side}_{k}_joint"] for k in HANDS]); run = a[2]-a[1]; run /= np.linalg.norm(run); up = a[0]-a[1]; up /= np.linalg.norm(up); path = np.vstack((a[0]+12*up, a, a[2]+26*run)); u = flat(path); long = np.linalg.norm(np.diff(u, axis=0), axis=1); at = np.r_[0, np.cumsum(long)]; along = np.diff(u, axis=0)/long[:, None]
        out = np.stack((-along[:, 1], along[:, 0]), 1); out *= np.sign(out[:, 1:]+1e-9)        # the upper side of the arm, which looks away from the body
        # how far it goes on either side of that line, from the shoulder to the finger tips
        s = np.arange(12, at[3]+22, .5); k = np.clip(np.searchsorted(at, s)-1, 0, 3); mid = np.stack([np.interp(s, at, path[:, j]) for j in range(3)], 1); steps = np.arange(0, 22, .2); reach = {}
        for way_ in (1, -1):
            line = mid[:, None]+way_*steps[None, :, None]*(out[k][:, :1]*right+out[k][:, 1:]*[0, 0, 1])[:, None]; dots = q.on(view(line.reshape(-1, 3))); gone = (map_coordinates(q.away, [dots[:, 1]-.5, dots[:, 0]-.5], order=1, mode="nearest") > 0).reshape(len(s), -1); reach[way_] = np.where(gone.any(1), steps[gone.argmax(1)], 22.)
        top, low = reach[1], reach[-1]; arm = s < at[3]; free = (low < 2.2*np.minimum(top, 9)+2) & (top < 14); tied = np.flatnonzero(~free & arm); start = tied[-1]+1 if len(tied) else 0      # from there on the backdrop shows between it and the body
        if s[min(start, len(s)-1)] > at[2]+.5*long[2]: tell("slim", side, "hangs"); continue
        w = (top+low)/2; c = (top-low)/2; base = float(np.median(w[start:start+12])); w[:start] = np.minimum(np.maximum(top[:start], .8*base), 1.3*base); c[:start] = top[:start]-w[:start]; w = gaussian_filter1d(np.maximum(w, 1.), 3); c = gaussian_filter1d(c, 3); thick = np.where(s > at[3]+3, np.minimum(w, 4.5), w)
        trunk = mid[start]-low[start]*(out[k[start]][0]*right+out[k[start]][1]*np.array([0, 0, 1.])); middle = flat(np.mean([joints["left_shoulder_1_joint"], joints["right_shoulder_1_joint"]], 0)); edge = abs(trunk @ right-middle[0]); beyond_ = np.sign(u[1][0]-middle[0])
        for grid, F in [field.body, *([field.top] if field.top else [])]:
            i = np.flatnonzero(F.ravel() < 2.5); p = grid.at[i]; v = flat(p); d = []; share = (v[:, 0]-middle[0])*beyond_-edge; keep = share > -1; i, p, v, share = i[keep], p[keep], v[keep], share[keep]
            if not len(i): continue
            for j in range(4): t = ((v-u[j]) @ along[j]); d.append(np.hypot(np.maximum(np.maximum(-t, t-long[j]), 0), (v-u[j]) @ out[j]))
            j = np.argmin(d, 0); t = np.clip(((v-u[j])*along[j]).sum(1), 0, long[j])+at[j]; off = ((v-u[j])*out[j]).sum(1)-np.interp(t, s, c); W, D = np.interp(t, s, w)*1.06+.3, np.interp(t, s, thick)*1.06+.3; back = p @ deep-np.stack([np.interp(t, at, path[:, a_]) for a_ in range(3)], 1) @ deep
            tube = np.where(near := np.abs(off) < W+2.5, (np.hypot(off/W, back/D)-1)*np.minimum(W, D), np.abs(back)-D)-12*(1-around.smooth(-1, 4, share))
            if halfway:
                near &= t >= s[start]; full = np.zeros(F.size, bool); full[i] = near & (F.ravel()[i] < 0); name, many = label(full.reshape(F.shape)); name = name.ravel()[i]; mine = np.bincount(name[tube < 0], minlength=many+1) > 0
                D = 1.5*D+1.5; tube = np.where((name > 0) & ~mine[name], 1., np.where(near, (np.hypot(off/(W+2.5), back/D)-1)*np.minimum(W, D), -99)); f = F.ravel(); f[i] = np.maximum(f[i], tube); F[...] = f.reshape(F.shape); continue
            new = np.where(near | (t < s[start]), tube, -99); f = F.ravel(); f[i] = np.maximum(f[i], new); F[...] = f.reshape(F.shape)
        tell("slim", side, "from", round(float(s[start]-12), 1), "trunk", round(float(edge), 1), "wide", w[::12].round(1).tolist())
