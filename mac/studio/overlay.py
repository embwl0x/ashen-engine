"""A figure laid over its own pictures, each from the very camera it was found to have.

Ashen draws the figure once from every one of those cameras and holds each drawing against its picture: the outline, the
marks of the face, the light and how sharp it is. What differs is gathered into places, called by the part of the body
they lie on, the worst first. So nobody has to go looking for what is wrong, and nobody has to believe it either: every
one of them can be looked at close, the picture and the figure side by side."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, label, maximum_filter

from .around import POOL, REACH, STEPS, notice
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
        made = load(self.name); mover = made.mover; rest = made.stance, mover.stance; S = int(min(most, self.size.max())); options = {"quality": "standard", "samples": 4}; how, settings = resolve(options, "preview", "hd", S, S, 1, 60); out = {}
        try:
            made.stance = mover.stance = {"turns": {}}                   # its arms where they were in the pictures
            with Drawing(Shot(plan), how, settings, (S, S), action="preview") as draw: seen = [np.asarray(draw(t)()).copy() for t in at]
        finally: made.stance, mover.stance = rest
        def cut(i):
            n = names[i]; w, h = (int(q) for q in self.size[self.names.index(n)]); M = max(w, h); x, y = (M-w)//2, (M-h)//2; a, b = (np.asarray(Image.fromarray(q[..., :3]).resize((M, M), Image.LANCZOS))[y:y+h, x:x+w] for q in (seen[i], seen[i+K])); return n, (a, (b.astype(int)-a).max(2) < 110)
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

    def lit(self, rounds=2):
        """The light along its outline, put right by what is seen: drawn, held against the pictures step by step in from the edge, and corrected. The new table, or None where nothing glows or it was right."""
        from .figures import load
        made = load(self.name)
        if not made.coat.rings[1]: return None
        even = made.coat.even; first = even[-3*STEPS:].reshape(3, STEPS, 4).copy(); now = first; most = first[0, :3, 3]; bare = lambda c: -most*np.log(1-np.minimum(c/most, .97)); light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4)
        level = [n for n in self.names if not n.startswith("over-") and abs(self.views[n].turn[1][2]) < .3]; some = [[n for n in level if (n in self.close) == near] for near in (True, False)]; some = [[q[i] for i in np.unique(np.linspace(0, len(q)-1, min(4, len(q))).round().astype(int))] for q in some]
        def along(n, im, on):
            """What a picture shows at every step in from an outline."""
            deep = (STEPS-1)*np.sqrt(distance_transform_edt(on)/np.exp(self.views[n].v[3])/REACH); c = light(im/255.); out = np.full((STEPS, 3), np.nan)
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
                for j in tables: now[j, :, :3] = np.maximum(0, now[j, :, :3]+.8*add)
        made.coat.even = self.figure.coat.even = np.concatenate((even[:-3*STEPS], best[1].reshape(-1, 4))).astype(even.dtype); return None if best[1] is first else made.coat.even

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
