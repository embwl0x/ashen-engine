"""A figure laid over its own pictures, each from the very camera it was found to have.

Ashen draws the figure once from every one of those cameras and holds each drawing against its picture: the outline, the
marks of the face, the light and how sharp it is. What differs is gathered into places, called by the part of the body
they lie on, the worst first. So nobody has to go looking for what is wrong, and nobody has to believe it either: every
one of them can be looked at close, the picture and the figure side by side."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, label, map_coordinates, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from .around import POOL, REACH, STEPS, brim, notice
from .match import View
from .schema import Problem
from .shared import font, whole

GREY = np.array([.3, .5, .2]); LEAST = {"line": .5, "light": .07, "marks": .22, "sharp": .45, "torn": .1}      # what a viewer would notice: centimetres, a share of full light, centimetres on a face, and how much of the detail
SHOWN = 6                                             # how many places an answer names


def written(here, code, pictures, found):
    """The cameras, the outlines and the marks of the face, kept beside the figure."""
    names = [n for n in pictures if n in found["views"]]; views = [found["views"][n] for n in names]; marks = {n: np.asarray(q, float).round(2).tolist() for n, q in (found.get("marks") or {}).items() if n in names}
    with whole(here/"overlay.npz") as new: np.savez_compressed(new, key=code, names=json.dumps(names), v=np.stack([v.v for v in views]), far=np.array([v.far for v in views]), mid=np.stack([v.mid for v in views]), marks=json.dumps(marks), **{f"own{i}": np.packbits(pictures[n].mask > .5, axis=1) for i, n in enumerate(names)}, size=np.array([[pictures[n].wide, pictures[n].tall] for n in names]))


class Laid:
    """Every picture with the figure drawn from the same place."""

    def __init__(self, here, name, figure):
        self.here, self.name, self.figure = here, name, figure
        with np.load(here/"overlay.npz") as z:
            self.names = json.loads(str(z["names"])); self.size = z["size"]; self.marks = {k: np.array(q) for k, q in json.loads(str(z["marks"])).items()}
            self.views = {n: View(v, float(f), m) for n, v, f, m in zip(self.names, z["v"], z["far"], z["mid"])}; self.own = {n: np.unpackbits(z[f"own{i}"], axis=1, count=int(self.size[i][0])).astype(bool) for i, n in enumerate(self.names)}

        near = {n for n, m in self.own.items() if m[-3:].any(0).mean() > .12}; self.close = near if len(near) > 2 else set(); self.head = self.close or set(self.names)      # the head is held against close pictures, the body against whole ones
        self.body = set(self.names)-self.close if len(self.names)-len(self.close) > 2 else set(self.names)

    def picture(self, n):
        w, h = self.size[self.names.index(n)]; im = ImageOps.exif_transpose(Image.open(self.here/"around"/n)).convert("RGB"); return np.asarray(im if im.size == (w, h) else im.resize((int(w), int(h)), Image.LANCZOS))

    def drawn(self, names, most=1344):
        """The figure from the cameras of these pictures, and where it covers the backdrop. One draw for all of them: nothing but the camera moves."""
        from .figures import load, stage
        from .quality import resolve
        from .render import Drawing
        from .scene import Shot
        k = self.figure.height/170; keys = {"eye": [], "target": [], "fov": [], "roll": []}; back = {"horizon": [], "zenith": []}; K = len(names); at = [round(i/8, 4) for i in range(2*K)]
        for i, t in enumerate(at):
            n = names[i % K]; v = self.views[n]; w, h = self.size[self.names.index(n)]; far = v.far; mid, _ = v.line(np.array([w/2, h/2])); eye = v.mid+v.turn.T @ np.array([0, -far, 0]); d = mid-eye; d /= np.linalg.norm(d); right = np.cross(d, [0, 0, 1]); right /= np.linalg.norm(right); up = np.cross(right, d); own = v.turn[0]
            keys["eye"].append([t, (eye*k).tolist()]); keys["target"].append([t, (mid*k).tolist()]); keys["fov"].append([t, float(np.degrees(2*np.arctan(max(w, h)/2/np.exp(v.v[3])/far)))]); keys["roll"].append([t, float(np.degrees(np.arctan2(-(own @ up), own @ right)))]); [q.append([t, [0, 0, 0] if i < K else [1, 1, 1]]) for q in back.values()]
        plan = stage(self.name, self.figure, [{"life": 0}], aspect="square", duration=at[-1]+1); plan["objects"].pop("ground"); plan["camera"] = {"eye": keys["eye"][0][1], "target": keys["target"][0][1], "fov": keys["fov"][0][1]}
        plan["light"] = {"direction": [0, -.6, .7], "power": .05, "ambient": .03, "fog": 0, "clouds": 0, "horizon": [0, 0, 0], "zenith": [0, 0, 0]}; plan["tracks"] = {**{f"camera.{a}": q for a, q in keys.items()}, **{f"light.{a}": q for a, q in back.items()}}
        made = load(self.name); mover = made.mover; rest = made.stance, mover.stance; S = int(min(most, self.size.max())); options = {"quality": "film", "subframes": 2, "shutter": 0, "samples": 4, "bloom": 0, "detail": 0}; how, settings = resolve(options, "preview", "hd", S, S, 1, 60); out = {}      # as a film shows it, or thin cloth looks darker than it will
        try:
            made.stance = mover.stance = {"turns": {}}                   # its arms where they were in the pictures
            with Drawing(Shot(plan), how, settings, (S, S), action="preview") as draw: seen = [np.asarray(draw(t)()).copy() for t in at]
        finally: made.stance, mover.stance = rest
        most_ = .92 if (made.rest.worn.seen["own"][:, 0, 2] > 0).any() else .43      # through thin cloth some of the backdrop shows
        def cut(i):
            n = names[i]; w, h = (int(q) for q in self.size[self.names.index(n)]); M = max(w, h); x, y = (M-w)//2, (M-h)//2; a, b = (np.asarray(Image.fromarray(q[..., :3]).resize((M, M), Image.LANCZOS))[y:y+h, x:x+w] for q in (seen[i], seen[i+K])); lit = (b.astype(int)-a).max(2); return n, (a, lit < most_*np.percentile(lit[::4, ::4], 99.5))
        return dict(POOL.map(cut, range(K)))

    def places(self):
        """Points on the body with a name, in centimetres."""
        k = self.figure.height/170; out = {}; L = {l.name: l.joints/k for l in self.figure.limbs}; chin = self.figure.chin; most = 170 if chin is None else chin+30
        for n, q in L.items():
            side = n.split("_")[0]+" "
            if "arm" in n: out.update({side+w: p for w, p in (("shoulder", q[0]), ("upper arm", (q[0]+q[1])/2), ("elbow", q[1]), ("forearm", (q[1]+q[2])/2), ("wrist", q[2]), ("hand", q[-1]))})
            elif "leg" in n: out.update({side+w: p for w, p in (("hip", q[0]), ("thigh", (q[0]+q[1])/2), ("knee", q[1]), ("shin", (q[1]+q[2])/2), ("ankle", q[2]), ("foot", q[-1]))})
            elif n == "body": out.update({"hips": q[0], "waist": (q[0]+q[1])/2 if len(q) > 1 else q[0], "chest": q[-1]-[0, 0, 5]})
        if "head" in L and chin is not None: x, y = L["head"][-1][:2]; f = y-10; out.update({"collar": np.array([L["head"][0][0], L["head"][0][1], chin-8]), "neck": np.array([x, y-1, chin-3]), "chin": np.array([x, f, chin]), "mouth": np.array([x, f-1, chin+4]), "nose": np.array([x, f-1, chin+7]), "eyes": np.array([x, f, chin+10]), "forehead": np.array([x, f, chin+15]), "hair": np.array([x, y, chin+20]), "back of the head": np.array([x, y+9, chin+10]), "nape": np.array([x, y+6, chin+1]), **{f"{s} ear": np.array([x+z*7.5, y, chin+8.]) for s, z in (("right", -1), ("left", 1))}, **{f"{s} jaw": np.array([x+z*5.5, y-4, chin+2.5]) for s, z in (("right", -1), ("left", 1))}, "buns": np.array([x, y+4, chin+27])})
        self.above = {"neck", "chin", "mouth", "nose", "eyes", "forehead", "hair", "back of the head", "nape", "right ear", "left ear", "right jaw", "left jaw", "buns"}
        return out or {"top": np.array([0, 0, .8*most]), "middle": np.array([0, 0, .5*most]), "foot": np.array([0, 0, .1*most])}

    def called(self, n, px, spots):
        """The part of the body a place in a picture lies on: the nearest, and of two behind each other the one in front."""
        v = self.views[n]; names = list(spots); p = np.stack([spots[a] for a in names]); s = np.exp(v.v[3]); far = np.linalg.norm(v(p)-px, axis=1)/s-.25*((p-p.mean(0)) @ v.eye); return names[int(far.argmin())]

    def compared(self, n, drawn, spots):
        """What differs in one picture: numbers for the whole of it, and the places."""
        g, b = drawn; a = self.own[n]; v = self.views[n]; H = max(1, int(np.exp(v.v[3])/14)); s = float(np.exp(v.v[3]))/H; rgb = self.picture(n)[::H, ::H]/255.; g = g[::H, ::H]/255.; a, b = a[::H, ::H], b[::H, ::H]; h, w = a.shape; inn = np.zeros_like(a); e = max(3, int(.4*s)); inn[e:-e, e:-e] = True
        A, B = (distance_transform_edt(~m)-distance_transform_edt(m) for m in (a, b)); ea, eb = (m & ~binary_erosion(m) & inn for m in (a, b)); miss = np.concatenate((np.abs(B[ea]), np.abs(A[eb])))/s; fit = {"line": float(np.minimum(miss, 3).mean()) if len(miss) > 50 else 0.}; out = []
        def gathered(m, much, kind, least):
            tag, many = label(m); size = np.bincount(tag.ravel(), minlength=many+1)/s**2
            for i in np.argsort(-size[1:])[:4]+1:
                if size[i] < least: continue
                y, x = np.nonzero(tag == i); q = np.array([x.mean(), y.mean()]); out.append(dict(kind=kind, picture=n, place=self.called(n, q*H, spots), size=float(size[i]), off=float(np.quantile(np.abs(much[y, x]), .8)), sign=float(np.sign(np.median(much[y, x]))), near=[int(q[0]*H), int(q[1]*H), int(max(14*s, 2.2*max(np.ptp(x), np.ptp(y)))*H)]))
        solid_ = lambda m: gaussian_filter(m.astype(float), .3*s) > .5       # a hair is thinner than this
        more, less = solid_(b & ~a & inn), solid_(a & ~b & inn); gathered(more & (gaussian_filter((A > LEAST["line"]*s).astype(float), .2*s) > .3), A/s, "line", .25); gathered(less & (gaussian_filter((B > LEAST["line"]*s).astype(float), .2*s) > .3), -B/s, "line", .25)
        both = a & b; soft = gaussian_filter(both.astype(float), .5*s)+1e-3; ya, yb = (gaussian_filter((c @ GREY)*both, .5*s)/soft for c in (rgb, g)); d = (yb-ya); deep = both & (distance_transform_edt(both) > .5*s); fit["light"] = float(np.abs(d[both]).mean()) if both.any() else 0.
        if deep.any(): d = d-np.median(d[deep]); gathered(deep & (np.abs(d) > LEAST["light"]), d, "light", 1.5)
        fine = [np.sqrt(gaussian_filter((q-gaussian_filter(q, .25*s))**2, .8*s)) for q in (rgb @ GREY, g @ GREY)]; much = fine[1]/np.maximum(fine[0], 1e-3); inside = distance_transform_edt(both) > 1.2*s; gathered(inside & (fine[0] > .02) & (much < 1-LEAST["sharp"]), 1-much, "sharp", 4.); fit["sharp"] = float(np.clip(much[inside & (fine[0] > .012)], 0, 1.5).mean()) if (inside & (fine[0] > .012)).any() else 1.
        edge = lambda q: np.hypot(*np.gradient(gaussian_filter(q @ GREY, .1*s)))*s; torn = np.maximum(edge(g)-1.25*maximum_filter(gaussian_filter(edge(rgb), .1*s), int(1.1*s) | 1)-.05, 0)*(distance_transform_edt(both) > .6*s); torn = gaussian_filter(torn, .25*s); fit["torn"] = float(100*(torn > .025).sum()/max(both.sum(), 1))      # an edge on the figure where its picture has none near, in hundredths of all there is to see
        gathered(torn > .025, 4*torn, "torn", .12)
        return n, fit, out

    def faces(self, drawn):
        """The marks of the face as the same eyes find them in the drawing."""
        from .eyes import NAMES, PART
        out, off = [], []; words = {"contour": "jaw", "nose": "nose", "lips": "mouth", "left_eye": "eyes", "right_eye": "eyes", "left_brow": "brows", "right_brow": "brows"}
        for n, m in self.marks.items():
            if n not in drawn or -self.views[n].eye[1] < .55 or n not in self.head: continue      # from the side these eyes guess
            faces = notice(drawn[n][0]/255.)[1].get("faces") or []
            if not faces or not isinstance(faces[0].get("marks"), dict): continue
            try: c = np.concatenate([np.asarray(faces[0]["marks"][a], float).reshape(-1, 2) for a in NAMES])
            except (KeyError, ValueError): continue
            if len(c) != len(m): continue
            s = np.exp(self.views[n].v[3]); d = (c-m)/s; mid = np.median(d, 0); off.append(float(np.linalg.norm(d, axis=1).mean()))
            for i, a in enumerate(NAMES):
                e = d[PART == i]
                if a in words and (far := float(np.linalg.norm(e.mean(0)))) > LEAST["marks"]: q = m[PART == i].mean(0); x, y = e.mean(0).tolist(); out.append(dict(kind="marks", picture=n, place=words[a], size=9., off=far, sign=1., way=" and ".join([f"{abs(y):.1f} cm too {'low' if y > 0 else 'high'}"]*(abs(y) > .12)+[f"{abs(x):.1f} cm too far {'right' if x > 0 else 'left'} in the picture"]*(abs(x) > .12)), near=[int(q[0]), int(q[1]), int(14*s)]))
        return out, float(np.mean(off)) if off else None

    def lit(self, rounds=5):
        """The light along its outline, put right by what is seen: drawn, held against the pictures step by step in from the edge, and corrected. The new table, or None where nothing glows or it was right."""
        from .figures import load
        made = load(self.name)
        if not made.coat.rings[1]: return None
        even = made.coat.even; first = even[-3*STEPS:].reshape(3, STEPS, 4).copy(); now = first; most = first[0, :3, 3]; bare = lambda c: -most*np.log(1-np.minimum(c/most, .97)); light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4)
        level = [n for n in self.names if not n.startswith("over-") and abs(self.views[n].turn[1][2]) < .3]; some = [[n for n in level if (n in self.close) == near] for near in (True, False)]; some = [[q[i] for i in np.unique(np.linspace(0, len(q)-1, min(4, len(q))).round().astype(int))] for q in some]
        def along(n, im, on):
            """What a picture shows at every step in from an outline."""
            deep = (STEPS-1)*np.sqrt(np.maximum(brim(im/255., on, np.exp(self.views[n].v[3])), 0)/REACH); on = deep > 0; c = light(im/255.); out = np.full((STEPS, 3), np.nan)
            for k in range(1, STEPS):
                m = on & (np.abs(deep-k) < .5)
                if m.sum() > 300: out[k] = np.median(c[m], 0)
            return out
        real = {n: along(n, self.picture(n), self.own[n]) for q in some for n in q}; best = None
        for r in range(rounds+1):
            made.coat.even = np.concatenate((even[:-3*STEPS], now.reshape(-1, 4))).astype(even.dtype); seen = self.drawn([n for q in some for n in q]); off = [[(real[n], along(n, *seen[n])) for n in q] for q in some]
            miss = float(np.nanmean([np.abs(a-b)[2:-2] for q in off for a, b in q]))
            if best is None or miss < best[0]: best = miss, now
            if r == rounds: break
            now = now.copy()
            for near, tables in ((0, (2,)), (1, (1, 0))):              # a head is mostly skin and hair, a body mostly cloth
                if not off[near]: continue
                add = np.stack([np.nan_to_num(np.nanmean([bare(np.clip(q[i], 0, .97)) for q in off[near]], 0)) if np.isfinite([q[i] for q in off[near]]).any() else np.zeros((STEPS, 3)) for i in (0, 1)]); add = add[0]-add[1]; add -= add[-1]*np.linspace(0, 1, STEPS)[:, None]**2; add[0] = add[1]
                for j in tables: t = gaussian_filter(np.maximum(0, now[j, :, :3]+.8*add), (.5, 0), mode="nearest"); top = int(t.sum(1)[:5].argmax()); q = t[top:]; t[top:] = .5*(np.minimum.accumulate(q)+np.maximum.accumulate(q[::-1])[::-1]); now[j, :, :3] = t      # light only ever fades on its way in
        made.coat.even = self.figure.coat.even = np.concatenate((even[:-3*STEPS], best[1].reshape(-1, 4))).astype(even.dtype); return None if best[1] is first else made.coat.even

    def rimmed(self, rounds=2):
        """How strong the light along the outline is at every spot, put right by what is seen. A pale boot shines far more along its edge than the dark cloth over it. In steps of 32 for twice as much, or None where nothing glows."""
        from .figures import load
        made = load(self.name)
        if not made.coat.rings[1]: return None
        own = made.rest.worn.seen["own"]; own[..., 3] = 0; k = np.float32(170/self.figure.height); p, n = made.rest.positions*k, made.rest.normals; even = made.coat.even; most = even[-3*STEPS:-3*STEPS+3, 3].astype("f4"); names = [a for a in self.names if not a.startswith("over-")]; light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4"); bare = lambda c: -most*np.log(1-np.minimum(c/most, .97))
        dark = even.copy(); dark[-3*STEPS:, :3] = 0; made.coat.even = dark; plain = self.drawn(names); made.coat.even = even; much = np.zeros(len(p), "f4")
        some = np.arange(0, len(p), 6); far, at = cKDTree(np.c_[p[some], 1.5*n[some]]).query(np.c_[p, 1.5*n], 4, workers=-1)
        for r in range(rounds):
            seen = self.drawn(names)
            def told(a):
                v = self.views[a]; s = np.exp(v.v[3]); g, b = seen[a]; H = max(1, int(.1*s)); mine, his = (brim(c/255., m, s)[::H, ::H] for c, m in ((self.picture(a), self.own[a]), (g, b))); rim = (np.minimum(mine, his) > .12) & (np.maximum(mine, his) < 1.4) & (np.abs(mine-his) < .5); q, g, o = (bare(light(c[::H, ::H]/255.)) for c in (self.picture(a), g, plain[a][0])); want, has = (gaussian_filter(np.where(rim, np.maximum(c-o, 0).sum(2), 0), .5*s/H) for c in (q, g)); u = v(p); square = -(n @ v.turn[1]); d = (p-v.mid) @ v.turn[1]; h, w = self.own[a].shape; i = np.flatnonzero((square > -.1) & (square < .85) & (u > 1).all(1) & (u < [w-2, h-2]).all(1)); c = max(1., .4*s); cell = (u[i]/c).astype(int); wide = int(w/c)+1; cell = cell[:, 1]*wide+cell[:, 0]; front = np.full(wide*(int(h/c)+1), 1e9); np.minimum.at(front, cell, d[i]); i = i[d[i] < front[cell]+1.5]; at_ = [u[i, 1]/H-.5, u[i, 0]/H-.5]; return i, *(map_coordinates(m, at_, order=1, mode="nearest") for m in (want, has))
            up, down = np.zeros(len(p), "f4"), np.zeros(len(p), "f4")
            for i, a, b in POOL.map(told, names): up[i] += a; down[i] += b
            a, b = up[some], down[some]; tree_ = cKDTree(np.c_[p[some], 1.5*n[some]]); d, j = tree_.query(np.c_[p[some], 1.5*n[some]], 48, workers=-1); w = np.exp(-(d/1.2)**2)
            step = np.log2(((a[j]*w).sum(1)+.02)/((b[j]*w).sum(1)+.02)); w = np.exp(-(far/.6)**2)+1e-6; much = np.clip(much+((step[at]*w).sum(1)/w.sum(1)), -2, 1.25); own[..., 3] = np.round(32*much)[:, None]
        return own[..., 3].copy()

    def relit(self, rounds=3):
        """How light and what colour every spot is, put right by what is seen: the figure is drawn from every camera and held against its picture, and a throat that came out as light as the face over it gets its own shade back. What it wears and its colours, or None where nothing is off."""
        from .figures import load
        made = load(self.name); seen, look = made.rest.worn.seen, made.rest.surface; k = np.float32(170/self.figure.height); p, n = made.rest.positions*k, made.rest.normals; names = [a for a in self.names if not a.startswith("over-")]; light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4")
        thin, cut = seen["own"][:, 0, 2] > 0, seen["own"][:, 0, 0] > 0; first = seen["see"].copy(), look[:, :3].copy(); see, tone = seen["see"].astype("f4"), first[1].copy(); best = None; self.off = []; hue, bright = np.zeros((len(p), 3), "f4"), np.zeros((len(p), 1), "f4")
        def spots(a):
            """Which places a picture shows, where, and how squarely. Thin cloth hides nothing, and counts where nothing lies behind it. The cut side of a collar is in none."""
            v = self.views[a]; s = np.exp(v.v[3]); h, w = self.own[a].shape; u = v(p); d = (p-v.mid) @ v.turn[1]; square = np.where(cut, 0, -(n @ v.turn[1])); i = np.flatnonzero((square > .25) & (u > 1).all(1) & (u < [w-2, h-2]).all(1)); c = max(1., .3*s); cell = (u[i]/c).astype(int); wide = int(w/c)+1; at = cell[:, 1]*wide+cell[:, 0]; front = np.full(wide*(int(h/c)+1), 1e9); under = ~thin[i]; np.minimum.at(front, at[under], d[i][under]); ahead = minimum_filter(front.reshape(-1, wide), 2*int(np.ceil(1.2*s/c))+1).ravel(); keep = np.where(under, (d[i] < front[at]+.5) & (d[i] < ahead[at]+3.5), front[at] > 1e8); i = i[keep]; return i, u[i].astype("f4"), square[i]      # right beside an arm nobody can tell whose light it is
        where = dict(zip(names, POOL.map(spots, names)))
        # light lies on a surface in broad patches, so spots that lie together and face one way change together
        at_ = np.c_[p, 2.*n]; cell = np.unique(np.floor(np.c_[p/.5, 1.5*n, seen["own"][:, 0, 2] > 0]).astype(int), axis=0, return_inverse=True)[1].ravel(); many_ = np.bincount(cell); mid = np.stack([np.bincount(cell, at_[:, j])/many_ for j in range(6)], 1); tree = cKDTree(mid); d, near = tree.query(mid, 40, workers=-1); wide = np.exp(-(d/1.1)**2); d, to = tree.query(at_, 6, workers=-1); fine = 1/(d+.15)**2; fine /= fine.sum(1, keepdims=True)
        def broad(step, much): W = np.bincount(cell, much); V = np.stack([np.bincount(cell, much*step[:, j]) for j in range(3)], 1); w = (W[near]*wide).sum(1); V = (V[near]*wide[..., None]).sum(1)/np.maximum(w, 1e-6)[:, None]*np.clip(w/(many_[near]*wide).sum(1)/.3, 0, 1)[:, None]; return (V[to]*fine[..., None]).sum(1).astype("f4")
        for r in range(rounds+1):
            drawn = self.drawn(names)
            def told(a):
                s = np.exp(self.views[a].v[3]); g, b = drawn[a]; H = max(1, int(.12*s)); q, g = light(self.picture(a)[::H, ::H]/255.), light(g[::H, ::H]/255.); both = (self.own[a] & b)[::H, ::H]; s = s/H; deep = distance_transform_edt(both) > .9*s; soft = lambda c: gaussian_filter(c*deep, .55*s); many = soft(np.ones(deep.shape, "f4")); step = np.stack([np.log((soft(q[..., j])+.004*many+1e-6)/(soft(g[..., j])+.004*many+1e-6)) for j in range(3)], -1); i, u, square = where[a]; at = [u[:, 1]/H-.5, u[:, 0]/H-.5]
                return i, square**2*np.clip(map_coordinates(many, at, order=1, mode="nearest")*2, 0, 1), np.stack([map_coordinates(step[..., j], at, order=1, mode="nearest") for j in range(3)], 1)
            total, much, apart = np.zeros((len(p), 3), "f4"), np.zeros(len(p), "f4"), np.zeros(len(p), "f4")
            for i, w, step in POOL.map(told, names): step = np.clip(step, -1.2, 1.2); total[i] += w[:, None]*step; much[i] += w; apart[i] += w*step.mean(1)**2
            step = total/np.maximum(much, 1e-3)[:, None]*np.clip(much/.6, 0, 1)[:, None]; off = float(np.abs(step[much > .6]).mean()); self.off.append(round(off, 3))
            if best is None or off < best[0]: best = off, seen["see"].copy(), look[:, :3].copy()
            if r == rounds: break
            mean = total.mean(1)/np.maximum(much, 1e-3); apart = np.maximum(apart/np.maximum(much, 1e-3)-mean**2, 0); step *= (mean**2+.002)[:, None]/(mean**2+.002+2*apart)[:, None]      # no two pictures have the feet in one spot, and where they do not agree what is painted stays
            step = broad(step, np.minimum(much, 1.)); step[thin] = step[thin].mean(1, keepdims=True); step = .7*np.clip(step, -.5, .5);      # cloth has the backdrop in it, whose color is not its own
            mean = step.mean(1, keepdims=True); hue = np.clip(hue+step-mean, -.2, .2)      # in what is nearly black a trace of another color would grow into a stain
            see = np.clip(see*np.exp(mean), 0, 255); bright = bright+mean; tone = first[1]*np.exp(bright+hue); tone /= np.maximum(tone.max(1, keepdims=True)/.97, 1); self.put(made, see, tone)
        self.put(made, best[1], best[2]); return None if best[0] >= self.off[0] else (best[1], best[2])

    def put(self, made, see, tone):
        """What a figure wears, changed in place. The last bit of how light a spot is tells whether a raised arm pulls it out of the armpit, and stays."""
        from . import figures
        held = made.rest.worn.seen["see"]; made.rest.worn.seen["see"] = np.clip(np.round(see/2)*2, 0, 254).astype("u1") | held & 1; look = made.rest.surface; was = look.flags.writeable; look.setflags(write=True); look[:, :3] = tone; look.setflags(write=was)

    def judged(self):
        """The places, worst first, each with where it shows most, and the numbers for the whole."""
        some = self.names; self.last = drawn = self.drawn(some); spots = self.places(); each = list(POOL.map(lambda n: self.compared(n, drawn[n], spots), some)); marks, off = self.faces(drawn); every = [q for n, _, o in each for q in o if n in (self.head if q["place"] in self.above else self.body)]+marks; told = {}
        for q in every: told.setdefault((q["kind"], q["place"], q["sign"]), []).append(q)
        weigh = lambda q: q["off"]/LEAST[q["kind"]]*min(3., q["size"]**.5); worth = {"line": 1., "marks": 1.6, "light": .7, "sharp": .5, "torn": 1.6}; face = {"chin", "mouth", "nose", "eyes", "brows", "jaw", "right jaw", "left jaw", "forehead"}
        out = []
        for (kind, place, sign), q in told.items():
            top = max(q, key=weigh); each_ = {}; [each_.__setitem__(a["picture"], max(weigh(a), each_.get(a["picture"], 0))) for a in q]; many = len([n for n in self.marks if n in self.head and -self.views[n].eye[1] > .55] if kind == "marks" else self.head if place in self.above else self.body); value = worth[kind]*sum(min(a, 6) for a in each_.values())/max(3, many)*(1.6 if place in face else 1.);      # one picture alone may show something else than the rest
            top = sorted((a for a in q if weigh(a) >= .999*each_[a["picture"]]), key=weigh)[len(each_)//2]; off_, stem = top["off"], Path(top["picture"]).stem
            says = {"line": f"{off_:.1f} cm too {'wide' if sign > 0 else 'thin'}", "light": f"too {'light' if sign > 0 else 'dark'}", "marks": top.get("way") or f"{off_:.1f} cm off", "sharp": "smeared, the picture is sharper", "torn": "a tear or an edge that is not in the picture"}[kind]
            out.append((value, dict(place=place, what=says, picture=top["picture"], pictures=len({a["picture"] for a in q}), near=f"{stem} {place}", at=top["near"])))
        fit = {k: round(float(np.mean([f[k] for _, f, _ in each])), 3) for k in ("line", "light", "sharp", "torn")}
        if off is not None: fit["face"] = round(off, 3)
        self.each = {n: f for n, f, _ in each}; self.found = [q for _, q in sorted(out, key=lambda q: -q[0])]; return self.found[:SHOWN], fit

    def tile(self, n, box, wide, drawn=None):
        """One place four times: the picture, the figure, half and half, and both outlines."""
        g, b = (drawn or self.last)[n]; a = self.picture(n); x, y, w = box; r = w/2; high = int(wide*1.); H, W = a.shape[:2]; half = a.copy(); c = int(np.clip(x, 0, W)); half[:, c:] = g[:, c:]; line = a//3+30; t = max(1, int(w/420))
        for m, col in ((self.own[n], (255, 220, 0)), (b, (255, 40, 40))): e = m & ~binary_erosion(m, iterations=t); line[e] = col
        row = Image.new("RGB", (4*wide, high)); [row.paste(Image.fromarray(q).crop((int(x-r), int(y-r), int(x+r), int(y+r))).resize((wide-4, high-4), Image.LANCZOS), (i*wide+2, 2)) for i, q in enumerate((a, g, half, line))]; d = ImageDraw.Draw(row)
        for i, word in enumerate((Path(n).stem[:34], "the figure", "half and half", "yellow: picture, red: figure")): d.text((i*wide+10, high-12), word, font=font(max(15, wide//32), word), fill="white", stroke_width=3, stroke_fill="black", anchor="lb")
        return row

    def page(self, out, wide=480):
        """The worst places under each other, with their words."""
        rows = []
        for i, q in enumerate(out):
            row = self.tile(q["picture"], q["at"], wide); word = f"{i+1}. {q['place']}: {q['what']}"; ImageDraw.Draw(row).text((10, 10), word, font=font(24, word), fill=(255, 225, 120), stroke_width=3, stroke_fill="black", anchor="la"); rows.append(row)
        page = Image.new("RGB", (4*wide, sum(r.height for r in rows) or 40)); y = 0
        for r in rows: page.paste(r, (0, y)); y += r.height
        return page

    def closer(self, near):
        """A place by name, in one picture or in those that see it best, as large as the page allows."""
        spots = self.places(); words = str(near).lower().strip(); stems = {Path(n).stem.lower(): n for n in self.names}; one = next((stems[s] for s in sorted(stems, key=len, reverse=True) if words.startswith(s)), None) or next((n for s, n in stems.items() if len(words.split()[0]) > 1 and s.startswith(words.split()[0])), None) if words else None
        place = words[len(Path(one).stem):].strip() if one and words.startswith(Path(one).stem.lower()) else " ".join(words.split()[1:]) if one else words
        more = {"face": ("eyes", "chin"), "head": ("hair", "chin"), "brows": ("eyes", "eyes"), "jaw": ("left jaw", "right jaw")}
        if place and place not in spots and place not in more: raise Problem("near", f"Name a picture, a place, or both, such as '{Path(self.names[0]).stem} {next(iter(spots))}'. Places: {', '.join([*spots, *(m for m in more if all(a in spots for a in more[m]))])}")
        at = lambda n: self.views[n](np.mean([spots[a] for a in more[place]], 0) if place in more else spots[place])
        if one and not place: w, h = self.size[self.names.index(one)]; some = [(one, [int(w/2), int(h/2), int(max(w, h))])]
        else:
            across = 26 if place in ("face", "head", "hair", "buns", "collar", "chest", "waist", "hips") else 18; fits = []
            for n in [one] if one else self.names:
                w, h = self.size[self.names.index(n)]; x, y = at(n); s = float(np.exp(self.views[n].v[3])); p = spots[more[place][0]] if place in more else spots[place]; facing = float((p-np.mean(list(spots.values()), 0)*[1, 1, 0]-[0, 0, p[2]]) @ self.views[n].eye)
                if one or (0 < x < w and 0 < y < h): fits.append((min(s, 30)/30+facing/12, n, [int(x), int(y), int(across*s)]))
            some, turns = [], []
            for _, n, box in sorted(fits, key=lambda q: -q[0]):
                e = self.views[n].eye
                if all(e @ o < .9 for o in turns): turns.append(e); some.append((n, box))
                if len(some) == 4: break
            if not some: raise Problem("near", f"No picture shows the {place}")
        drawn = self.drawn([n for n, _ in some], 2048); wide = 960 if len(some) == 1 else 640; rows = [self.tile(n, box, wide, drawn) for n, box in some]; page = Image.new("RGB", (4*wide, sum(r.height for r in rows))); [page.paste(r, (0, i*r.height)) for i, r in enumerate(rows)]
        if len(some) == 1: two = Image.new("RGB", (2*wide, 2*wide)); [two.paste(page.crop((i*wide, 0, (i+1)*wide, wide)), (i % 2*wide, i//2*wide)) for i in range(4)]; page = two
        return page, [n for n, _ in some]
