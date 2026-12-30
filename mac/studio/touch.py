"""Touch-ups: what many pictures of someone cannot agree on, drawn once and put back from exactly there.

Ashen draws the figure as it is now, from a few cameras of its own. An image tool draws the same views again with clean
hair and clothes. Saved under the names given, they go back on the figure from the very cameras they were drawn over, only
at the heights they were asked for, so a face that is right stays as it is. The second round is drawn over the first, so
both show the same thing where they meet. The third shows the arms up, to the side and straight. It is worn only as an arm goes up."""
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .shared import put

START = "over-"
#        name, side, above level, middle of the picture above the chin and its width in centimetres, from and to above the chin, how much it is worn before the others, what is asked for
VIEWS = (((("right", 72, 16), (-10, 60), (-37, 6), 1.2, "clothes"), (("left", -72, 16), (-10, 60), (-37, 6), 1.2, "clothes"), (("crown", 0, 42), (20, 39), (9, 60), .4, "hair")),
         ((("chest", 0, 15), (-4, 54), (-28, 6), 2.2, "clothes"), (("back", 180, 15), (-4, 54), (-28, 6), 2., "clothes"), (("nape", 180, 35), (20, 39), (9, 60), .5, "hair")))
LIFTED = ((("arm", 62, 0), (-3, 64), "up"), (("arm-back", 122, 0), (-3, 64), "up"), (("arm-high", 90, 0), (2, 60), "high"))     # one arm from ahead and from behind: side as for the right arm, above its joint and the width. One more has both from the front, where a forearm hides neither
INNER = (("inner", 15, 0), ("inner-in", -40, 5))   # one bent arm from ahead and from the side of the body, as for the right arm: the inside of the sleeve and into its cuff
SLEEVE = 46                                      # centimetres such a picture is wide
UP = {"do": "cheer", "at": 1.4}
BENT = {"bend": .62, "at": 0.}                   # both forearms up and the palms ahead, the hands this share of an arm away from the shoulders
HIGH = {"reach": .97, "at": 0.}                  # straight up, by this share of its length. Only so the skin shows that goes from the top of the shoulder down to the armpit
FAR = 300.
ASK = {"clothes": "Make the shoulders, the collar, the chest and the upper arms clean and crisp: whole edges, straight seams, every button, strap and badge once, no smears, no doubled lines and no stray patches. Where cloth and skin are mixed up, put them right as the other pictures have them. Leave the face and the hair exactly as they are.",
       "sleeve": "The arm is bent, and the inside of the sleeve, the cuff and the crook of the elbow are smeared, because no picture shows them. Draw what is really there: the cloth of the sleeve with its seams and all of its pattern, as whole and as bright as on the rest of it, folds that run together in the crook and fan out from it, the cuff or the hem as one whole crisp band all the way round, and clean bare skin beyond it. Where the arm is bare, clean skin. Every outline stays exactly where it is, of the arm, the elbow, the cuff, the wrist and the hand. If the tool moves one, give it this one picture alone. Leave the face, the hair, the chest and the hands exactly as they are.",
       "hair": "Make the hair clean: fine crisp strands that run one way, each bun, braid or curl one whole shape, no smears and no patches. The outline of the hair stays. Leave the face and the clothes exactly as they are.",
       "arm": "The arm is up, and the shoulder, the armpit, the upper arm and the side below the armpit are only a blur, because no picture shows them. Draw what is really there. On clothes: what the other pictures show of how they are made. Where those show a seam round the arm, one clear seam there, the seam under the sleeve and the side seam. Where those show none, none: the cloth and its pattern run on without a break from the chest and the back over the shoulder into the sleeve, and from the armpit down the side. Folds only as that cloth has them. On bare skin: a plain, clean armpit, and the edge of the clothes beside it whole. An edge or a band across the top of the arm that no other picture shows is a fault of this one: paint it out. No blur, no smears, no torn or doubled edges. The outline stays. Leave the face, the hair, the collar and the hands exactly as they are."}

FADE = 3.                                        # centimetres over which what a picture with the arms up shows gives way to the others


def bends(c): return "bend" in c.get("pose", {})


def camera(here, name):
    """The camera a picture was drawn over, by the name it was saved under."""
    file = here/"over"/(Path(name).stem+".json"); return {k: v for k, v in json.loads(file.read_text()).items() if k != "with"} if file.is_file() else None


def stands(here):
    """The whole pictures the figure is made from, as it says itself, or None when it does not."""
    if not (here/"worn.npz").is_file() or not (here/"overlay.npz").is_file(): return None
    with np.load(here/"worn.npz") as w, np.load(here/"overlay.npz") as o:
        if str(w["key"]) != str(o["key"]): return None
        close = {q["name"] for q in json.loads(str(w["pictures"])) if q["close"]}; return [n for n in json.loads(str(o["names"])) if n not in close]


def dated(here, names):
    """One from before a touch-up said which whole pictures it was drawn with has those of the figure that wears it."""
    old = {f: c for n in names if (f := here/"over"/(Path(n).stem+".json")).is_file() and "with" not in (c := json.loads(f.read_text()))}
    if old and (on := stands(here)): [put(f, json.dumps({**c, "with": on})) for f, c in old.items()]


def gone(here, name, names):
    """The whole pictures a touch-up was drawn with that are not there any more. Without them the body lies elsewhere, and what was drawn over it does not fit."""
    file = here/"over"/(Path(name).stem+".json"); return [n for n in json.loads(file.read_text()).get("with", []) if n not in names] if file.is_file() else []


def posed(here, names):
    """Those of the pictures that show a pose of their own, not how the figure stands."""
    return [n for n in names if (c := camera(here, n)) and "pose" in c]


def armed(here):
    """How the arms of the figure were made whole, or 0 where they were not. What was drawn over other arms does not lie on these."""
    if not (here/"worn.npz").is_file(): return 0
    with np.load(here/"worn.npz") as z: return int(z["whole_arms"]) if "whole_arms" in z else 0


def fitting(here, names):
    """Those with the arms up that were drawn over the arms it has now."""
    now = armed(here); return [n for n in lifts(here, names) if camera(here, n).get("arms", 0) == now]


def lifts(here, names):
    """Those with the arms up, over whatever arms."""
    return [n for n in posed(here, names) if not bends(camera(here, n))]


def inside(here, names):
    """Those that show the inside of its sleeves, on the arms it has now."""
    now = armed(here); return sorted(n for n in posed(here, names) if bends(c := camera(here, n)) and c.get("arms", 0) == now)


def rounds(figure, at):
    """Every view worth drawing over, round by round: its name, its camera and what is asked for."""
    k = figure.height/170; out = [[(what, dict(side=side, tip=tip, far=FAR, at=[float(at[0]), float(at[1]), figure.chin+z], size=1/wide, band=[figure.chin+b for b in band], pull=pull), ask) for (what, side, tip), (z, wide), band, pull, ask in some] for some in VIEWS]
    arms = [l.joints[0]/k for l in figure.limbs if "arm" in l.name]
    if figure.rest.join is not None and UP["do"] in figure.mover.can(): out.append([("arm-front", dict(side=0, tip=0, far=FAR, at=[float(at[0]), float(at[1]), float(np.mean([j[2] for j in arms])-3)], size=1/98, pose=UP), "arm"), *((f"{what}-{'right' if j[0] < at[0] else 'left'}", dict(side=side if j[0] < at[0] else -side, tip=tip, far=FAR, at=[float(j[0]), float(j[1]), float(j[2]+z)], size=1/wide, pose=UP if how == "up" else HIGH), "arm") for (what, side, tip), (z, wide), how in LIFTED for j in arms)])
    if (figure.piece == 5).any(): out.append([(f"{what}-{l.name[:-4]}", dict(side=side*way, tip=tip, far=FAR, at=mid, size=1/SLEEVE, pose=BENT), "sleeve") for l, way, mid in bent_arms(figure) for what, side, tip in INNER])
    return out


def bent_arms(figure):
    """Each arm, which side it is on and the middle of it as it bends in a greeting."""
    k = figure.height/170; R, T = figure.standing(0., (), folded(figure, BENT["bend"]), 0.); out = []
    for l in figure.limbs:
        if "arm" not in l.name or l.kind in ("finger", "ulna"): continue
        a = figure.start[figure.named[l.name]]; s, e, h = (R[a+i] @ l.joints[i]+T[a+i] for i in range(3)); out.append((l, 1 if s[0] < 0 else -1, ((s+2*e+h)/4/k).round(3).tolist()))
    return out


def reached(figure, share):
    """Both arms straight up from their own shoulders."""
    out = {}
    for l in figure.limbs:
        if "arm" in l.name and l.kind not in ("finger", "ulna"): j = l.joints; side = np.sign(j[1][0]-j[0][0]) or 1; out[l.name] = {"at": ((j[0]+[0, 0, share*np.linalg.norm(np.diff(j[:4], axis=0), axis=1).sum()])*100).round(2).tolist(), "elbow": [float(side), 0, 0]}
    return out


def folded(figure, share):
    """Both arms bent as in a greeting: the elbows down, the palms ahead."""
    out = {}
    for l in figure.limbs:
        if "arm" in l.name and l.kind not in ("finger", "ulna"): j = l.joints; side = np.sign(j[1][0]-j[0][0]) or 1; out[l.name] = {"at": ((j[0]+share*np.linalg.norm(np.diff(j[:3], axis=0), axis=1).sum()*np.array([.62*side, -.75, .02]))*100).round(2).tolist(), "palm": [0, -1, .1]}
    return out


def seen_from(name, figure, c, back):
    """A scene of the figure alone before such a camera, and the axes of that camera."""
    from .figures import stage
    k = figure.height/170; turn = np.radians([-c["side"], c["tip"]]); mid = np.array(c["at"]); out = np.array([np.sin(turn[0])*np.cos(turn[1]), -np.cos(turn[0])*np.cos(turn[1]), np.sin(turn[1])]); right = np.array([np.cos(turn[0]), np.sin(turn[0]), 0])
    pose = c.get("pose", {}); how = {"do": pose["do"]} if "do" in pose else {"pose": reached(figure, pose["reach"])} if "reach" in pose else {"pose": folded(figure, pose["bend"])} if "bend" in pose else {}
    plan = stage(name, figure, [{"life": 0, **how}], aspect="square"); plan["camera"] = dict(eye=((mid+out*c["far"])*k).round(5).tolist(), target=(mid*k).round(5).tolist(), fov=float(np.degrees(2*np.arctan(.5/c["size"]/c["far"])))); plan["objects"].pop("ground")
    plan["light"] = {"direction": [0, -.6, .7], "power": .05, "ambient": .03, "fog": 0, "clouds": 0, "horizon": back, "zenith": back}; return plan, right, np.cross(out, right), out


def wanted(name, figure, reading, here):
    """The next views to be drawn over, each drawn now, or none when all are there."""
    from .figures import load
    from .render import glimpse
    from .scene import Shot
    if getattr(figure, "chin", None) is None or "head" not in figure.named: return []
    late = {*posed(here, reading["around"])}-{*fitting(here, reading["around"]), *inside(here, reading["around"])}; have = {Path(n).stem for n in (*reading["around"], *reading["without"]) if n not in late}; made = load(name); k = made.height/170; todo = next((left for some in rounds(figure, made.limbs[made.named["head"]].joints.mean(0)[:2]/k) if (left := [v for v in some if START+v[0] not in have])), [])
    if not todo: return []
    on = stands(here); rest, mover = made.stance, made.mover; was = mover.stance; (here/"over").mkdir(exist_ok=True); out = []
    level = [(n, a) for n, a in reading["around"].items() if not n.startswith(START)]
    edge = np.asarray(Image.open(here/"around"/min(level, key=lambda q: abs(q[1]))[0]).convert("RGB").resize((64, 64)), float)[:12, [*range(8), *range(56, 64)]]/255; back = (np.median(edge, (0, 1))**2.2).round(4).tolist()      # before the backdrop of its own pictures
    try:
        for what, c, ask in todo:
            up = "pose" in c; made.stance = mover.stance = was if up else {"turns": {}}      # its arms where they were in the pictures
            stem = START+what; guide = here/"over"/f"{stem}.jpg"; put(guide, glimpse(Shot(seen_from(name, figure, c, back)[0]), at=c["pose"]["at"] if up else 0, size="1024x1024", quality="film"), quality=95); put(here/"over"/f"{stem}.json", json.dumps({**c, **({"back": back, "who": made.mover.built[1], **({"arms": now} if (now := armed(here)) else {})} if up else {}), **({"with": on} if on else {})}))
            near = [n for n, _ in sorted(level, key=lambda q: abs((q[1]-c["side"]+180) % 360-180))[:2]]; first = f" Give it the same seams and folds as {out[-1]['save_as']}, drawn just before, which I give you too." if up and out and out[-1]["side"]*c["side"] > 0 else ""
            out.append(dict(side=c["side"], save_as=f"{stem}.jpg", over=str(guide.resolve()), draw=f"Draw {guide.name} again from exactly the same camera, with everything at the same place and the same size. {ASK[ask]} Take the look from {' and '.join(near)}, which I give you as well.{first} The same light and brightness, no bright rim round the figure, the same plain backdrop."))
    finally: made.stance, mover.stance = rest, was
    return out


def light(c): return np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4")


@contextmanager
def performing(figure, who):
    """The figure as the one that performed under a picture. Everybody does a cheer their own way, told apart by their joints, and new hands would make somebody else of them."""
    mover, seen = figure.mover, ("_seen", "_asked", "_times"); was = mover.built; forget = lambda: [figure.__dict__.pop(k, None) for k in seen]
    if who is None or who == was[1]: yield; return
    try: mover._built = (was[0], who, *was[2:]); forget(); yield
    finally: mover._built = was; forget()


def lifted(name, figure, c, size=1024):
    """The figure as the camera of a view with a pose sees it: the picture, where every point of it lies there and how far ahead, and how much it faces the lens."""
    from .render import Drawing, resolve
    from .scene import Shot
    k = figure.height/170; mid = np.array(c["at"]); plan, right, up, out = seen_from(name, figure, c, c.get("back", [0, 0, 0]))
    how, settings = resolve({"quality": "film", "subframes": 2, "shutter": 0, "samples": 4, "bloom": 0, "detail": 0}, "preview", "hd", size, size, 1, 60); shot = Shot(plan); shot.meshes.update({q: figure for q in shot.meshes if q.startswith("figure")})
    with performing(figure, c.get("who")), Drawing(shot, how, settings, (size, size), action="preview") as draw: seen = np.asarray(draw(c["pose"]["at"])()).copy()[..., :3]; p, n = draw.renderer.bent(figure.rest); n = np.nan_to_num(n)      # a point without a face of its own faces nowhere
    q = p/k-mid; near = q @ out; scale = c["far"]/(c["far"]-near); at = np.stack((.5+c["size"]*scale*(q @ right), .5-c["size"]*scale*(q @ up)), 1); toward = mid+out*c["far"]-p/k; toward /= np.linalg.norm(toward, axis=1, keepdims=True); return seen, at, near, (n*toward).sum(1)


def raised(name, figure, here, names, tell=lambda *a: None):
    """What pictures with the arms up show of places that no other picture can, worn only as an arm goes up. The cloth
    under an arm lies on itself for as long as the arm hangs, so what is there is known from nowhere else."""
    from types import SimpleNamespace
    from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter, grey_closing, minimum_filter
    from scipy.spatial import cKDTree
    from .around import smooth
    from .crew import hands
    tags = figure.rest.join[1]; hid = (tags >> 2)/63.; tag = tags & 3; k = figure.height/170; p = figure.rest.positions/k; arms = [l.joints[0]/k for l in figure.limbs if "arm" in l.name]; far = np.stack([np.linalg.norm(p-j, axis=1) for j in arms], 1)
    near = (tag > 0)*np.where(tag == 1, (1-smooth(20, 28, far.min(1)))*(1-smooth(3, 6, p[:, 2]-np.array([j[2] for j in arms])[far.argmin(1)])), 1-smooth(40, 46, far.min(1)))      # a neck and a collar other pictures show
    under = np.flatnonzero((tag == 1) & (hid > .3)); m = np.flatnonzero((tag == 1) & (near > 0))      # so they do the chest and the back. What lay under the arm is new, and the side that it hung before
    if len(m): near[m] *= np.maximum(1-smooth(2, 5, cKDTree(p[under]).query(p[m], workers=hands())[0]) if len(under) else 0, 1-smooth(.45, .75, np.abs(figure.rest.normals[m, 1])))
    side = np.sign([j[0]-np.mean([a[0] for a in arms]) for j in arms])[far.argmin(1)]; S = 1024; seen = np.zeros((len(p), len(names)), figure.rest.worn.seen.dtype); W = np.zeros((len(p), len(names)), "f4"); straight = np.zeros_like(W); coats, start = [], []
    for i, l in enumerate(q for q in figure.limbs if "arm" in q.name):      # the outside of an arm other pictures show, with all that is sewn on it
        way = l.joints[1]-l.joints[0]; way /= np.linalg.norm(way); out = np.array([np.sign(way[0]) or 1., 0, 0]) if abs(way[0]) < .95 else np.array([0, 0, 1.]); out -= way*(out @ way); m = (tag > 1) & (far.argmin(1) == i); near[m] *= 1-smooth(-.1, .35, figure.rest.normals[m] @ (out/np.linalg.norm(out)))*smooth(4, 7, (p[m]-arms[i]) @ way)*(1-smooth(.1, .4, hid[m]))
    for j, n in enumerate(names):
        c = camera(here, n); new = light(np.asarray(Image.open(here/"around"/n).convert("RGB").resize((S, S), Image.LANCZOS), "f4")/255); now, at, deep, faces = lifted(name, figure, c, S); now = light(now/255.)
        inside = (at > .004).all(1) & (at < .996).all(1); cell = (np.clip(at, 0, .9999)*256).astype(int); cell = cell[:, 1]*256+cell[:, 0]; front = np.full(256*256, -1e9); np.maximum.at(front, cell[inside], deep[inside]); free = inside & (deep > front[cell]-1.2)
        lost = np.zeros(256*256); m = free & (hid > .2) & (tag > 0); np.maximum.at(lost, cell[m], hid[m]); lost = np.kron(lost.reshape(256, 256), np.ones((4, 4)))      # what is new there says nothing about the light
        body = np.zeros(256*256, bool); body[cell[inside]] = True; body = np.pad(binary_closing(np.pad(body.reshape(256, 256), 8, "edge"), iterations=3)[8:-8, 8:-8], 1, "edge"); rim = distance_transform_edt(body)[1:-1, 1:-1]/(c["size"]*256)      # how far inside its outline, in centimetres
        ok = (np.kron(rim, np.ones((4, 4))) > .8) & (gaussian_filter(lost, 6) < .05); soft = lambda a: gaussian_filter(a, 40)
        step = np.log((now+.004)/(new+.004)); usual = np.median(step[ok], 0) if ok.any() else np.zeros(3); ok = ok & (np.abs(step-usual).max(2) < .35); more = soft(ok.astype("f4")); gain = np.exp(usual+np.stack([soft((step[..., a]-usual[a])*ok) for a in range(3)], -1)/(more+.1)[..., None])      # where it shows another thing than before, cloth for skin, that says nothing about the light
        tell(n, "light", np.round(np.exp(usual), 2)); new = np.clip(new*np.clip(gain, .5, 2), 0, 1)
        spot = (np.clip(at, 0, .9999)*256).astype(int); clear = smooth(1.5, 4.5, rim[spot[:, 1], spot[:, 0]])      # the light along its outline belongs to that view
        ahead = grey_closing(np.maximum(front, deep[inside].min()-20).reshape(256, 256), 7); brim = distance_transform_edt(ahead-minimum_filter(ahead, 3) < 6)/(c["size"]*256); clear *= np.where(tag > 1, smooth(.4, 1.4, brim[spot[:, 1], spot[:, 0]]), 1)      # an arm drawn a little thinner than it is would wear the cheek behind it
        w = free*smooth(.25, .6, faces)*clear*(np.where(tag > 1, 1-smooth(22, 27, far.min(1)), 1) if c["side"] else 1);      # from the side a forearm goes past the head, and its picture would give it hair
        own = side*np.sign(c["side"]) <= 0; m = np.flatnonzero(inside & (near > 0) & own & (deep > front[cell]-6)); there = np.c_[at[m]/c["size"], deep[m]]; about = w[m][cKDTree(there).query(there, range(1, min(40, len(m))+1), workers=hands())[1]].mean(1) if len(m) else w[m]      # in the crease between the two it shows what lies round it
        W[:, j] = .6*w*near*(tag > 1); W[m, j] = np.maximum(w[m], smooth(.05, .35, about)*(1-smooth(22, 27, far.min(1)[m])))*near[m];      # past the chest it sees the front of the other arm, which the forearm hides from its own side
        straight[:, j] = np.clip(faces, 0, 1); seen["at"][:, j] = np.round((np.clip(at, -.5, 1.5)+.5)/2*65535); dark = np.where(new < .0031308, new*12.92, 1.055*np.maximum(new, 1e-9)**(1/2.4)-.055); coats.append(np.dstack((np.round(dark*255), np.full((S, S), 255))).astype("u1")); start.append([c["side"], c["size"]*S, S, S])
    much = np.minimum(W.max(1)/.25, 1); W = (W*(.5+.5*straight))**12      # two drawn by hand never have their lines at the very same place, so each place shows the one that saw it best
    like = np.c_[p, 3*figure.rest.normals]      # where they end and others show the cloth too, the one turns into the other bit by bit. In a crease no other does
    for part, wide in ((tag == 1, FADE), (tag > 1, .3*FADE)):      # an arm is too thin for a broad one
        on, off = (np.flatnonzero(part & q) for q in (much > 0, (much <= 0) & (far.min(1) < 30) & (hid < .1)))
        if len(on) and len(off): much[on] *= np.maximum(smooth(0, wide, cKDTree(like[off]).query(like[on], range(1, min(12, len(off))+1), workers=hands())[0].mean(1)), smooth(.1, .4, hid[on]))
    seen["face"] = np.round(255*W/np.maximum(W.sum(1, keepdims=True), 1e-30)*much[:, None]); tell("raised", int((much > 0).sum()), "points"); return SimpleNamespace(pictures=coats, start=np.array(start, "f4"), seen=seen)


def keep(here, more, code, corners):
    """Beside the figure, only for the points that wear them and those next to them, for a triangle at the edge asks all its three where it lies."""
    from .shared import whole
    for old in here.glob("raised-[0-9][0-9].png"): old.unlink()
    on = more.seen["face"].any(1); by = np.asarray(corners).reshape(-1, 3); by = by[(by < len(on)).all(1)]; on[by[on[by].any(1)]] = True; on = np.flatnonzero(on)
    for j, a in enumerate(more.pictures): put(here/f"raised-{j:02d}.png", Image.fromarray(a), compress_level=1)
    with whole(here/"raised.npz") as new: np.savez(new, key=code, on=on, seen=more.seen[on], start=more.start)


def record(here, code):
    if (here/"raised.npz").is_file():
        with np.load(here/"raised.npz") as z:
            if str(z["key"]) == code: return {k: z[k] for k in z.files}


def renumber(here, code, to, undo=None):
    """Follow only this figure's points back through the old mouth and on through a new fit."""
    from .shared import said, whole
    from .sides import counted
    if not (here/"raised.npz").is_file() and not (here/"sleeves.npz").is_file() or not (here/"reading.json").is_file(): return
    names = counted(here, said(here/"reading.json"))["around"]
    r = next((r for some in (fitting(here, names), lifts(here, names)) if (r := record(here, told(here, str(code), some))) is not None), None); z = worn_inside(here, str(code), names)
    if undo is not None:
        many, went = undo; back = np.full(many, -1); back[went] = to[:len(went)] if to is not None else np.arange(len(went)); to = back
    if z is not None:
        on = np.where(z["on"] < len(to), to[np.minimum(z["on"], len(to)-1)], -1); ok = on >= 0
        with whole(here/"sleeves.npz") as file: np.savez(file, **dict(z, on=on[ok], at=z["at"][ok], face=z["face"][ok]))
    if r is None: return
    r["seen"] = r["seen"][r["on"] < len(to)]; r["on"] = r["on"][r["on"] < len(to)]      # what comes after is hair, which grows anew
    on = to[r["on"]]; i = np.argsort(on); i = i[on[i] >= 0]
    with whole(here/"raised.npz") as file: np.savez(file, **dict(r, on=on[i], seen=r["seen"][i]))


def kept(here, many, code):
    """What `keep` wrote for just this figure and these pictures, or None."""
    from types import SimpleNamespace
    if (z := record(here, code)) is None: return None
    rows = z["seen"]; seen = np.zeros((many, rows.shape[1]), rows.dtype); on = z["on"] < many; seen[z["on"][on]] = rows[on]; start = z["start"]
    return SimpleNamespace(pictures=[np.asarray(Image.open(p)) for p in sorted(here.glob("raised-[0-9][0-9].png"))], start=start, seen=seen)


def told(here, code, names):
    """What the pictures with a pose of their own are, on just this figure."""
    h = sha256(code.encode()); [h.update(n.encode()+(here/"around"/n).read_bytes()+json.dumps(camera(here, n)).encode()) for n in sorted(names)]; return h.hexdigest()


def lift(here, name, figure, code, names, tell=lambda *a: None):
    """Put the pictures with the arms up on a figure that has none of them yet. True when there is something new.

    `figure` has the hands it performs with, as when those pictures were drawn, or its forearms lie elsewhere."""
    names = sorted(fitting(here, names))
    if not names or figure.rest.join is None or (getattr(figure.coat, "raised", None) is not None and figure.coat.fits): return False      # those over older arms make way
    keep(here, raised(name, figure, here, names, tell), told(here, code, names), figure.rest.corners); return True


def sleeves(name, figure, here, names, tell=lambda *a: None):
    """What pictures of bent arms show of the inside of a sleeve. An arm that hangs hides that from every other picture. Unlike what a raised arm bares, it is worn always."""
    from copy import copy
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter, maximum_filter
    from scipy.spatial import cKDTree
    from .around import smooth
    from .crew import hands
    S = 1024; k = figure.height/170; cloth = figure.piece == 5; on = np.flatnonzero(cloth); P = figure.rest.positions/k; p = P[on]; W = np.zeros((len(on), len(names)), "f4"); AT = np.zeros((len(on), len(names), 2), "u2"); coats, start = [], []
    plain = copy(figure); plain.coat = copy(figure.coat); plain.coat.rings = np.array([figure.coat.rings[0], 0, *figure.coat.rings[2:]]); plain.rest = copy(figure.rest); plain.rest.worn = copy(figure.rest.worn); plain.rest.worn.set = plain.coat
    def rim(q, c):
        """How far inside the outline of a picture each of its places lies, in centimetres."""
        full = binary_fill_holes(np.pad(gaussian_filter(q.sum(2), 1.5) > .35, 1)); return distance_transform_edt(np.pad(full, 2, "edge"))[3:-3, 3:-3]/(c["size"]*S)
    for j, n in enumerate(names):
        c = camera(here, n); new = light(np.asarray(Image.open(here/"around"/n).convert("RGB").resize((S, S), Image.LANCZOS), "f4")/255); now, at, deep, faces = lifted(name, figure, c, S); bare = light(lifted(name, plain, c, S)[0]/255.) if figure.coat.rings[1] else None; now = light(now/255.)
        within = (at > .004).all(1) & (at < .996).all(1); cell = (np.clip(at, 0, .9999)*512).astype(int); cell = cell[:, 1]*512+cell[:, 0]; front = np.full(512*512, -1e9); np.maximum.at(front, cell[within], deep[within]); front = front.reshape(512, 512); free = within & (deep > maximum_filter(front, 3).ravel()[cell]-.9)
        l = min((l for l in figure.limbs if "arm" in l.name and l.kind not in ("finger", "ulna")), key=lambda l: np.linalg.norm(l.joints[0]/k-c["at"])); J = l.joints/k; u, v = J[1]-J[0], J[2]-J[1]; long, low = np.linalg.norm(u), np.linalg.norm(v); a, b = (p-J[0]) @ u/long, (p-J[1]) @ v/low
        spot = (np.clip(at, 0, .9999)*S).astype(int); see = lambda q: q[spot[:, 1], spot[:, 0]]; trunk = (figure.piece == 0) & free & (faces > .5) & (P[:, 2] < J[0, 2]-2); gain = np.median(np.log((see(new)[trunk]+.004)/(see(now)[trunk]+.004)), 0) if trunk.sum() > 50 else np.zeros(3)
        new = np.clip(new/np.exp(gain), 0, 1); worn = new if bare is None else np.clip(bare*np.exp(np.clip(np.log((new+.004)/(now+.004)), -1.6, 1.6)), 0, 1)      # the glow round a figure of light is added as it is drawn, so its coat must not have it too
        off = np.abs(rim(new, c)-rim(now, c))*(rim(new, c) < 2.5); good = 1-smooth(.3, .8, gaussian_filter(off, 6)); step = maximum_filter(front, 27).ravel()[cell][on]-deep[on]; lean = np.sqrt(np.maximum(1-faces[on]**2, 0))/np.maximum(faces[on], .15)
        ok = smooth(.55, .95, see(good)[on])*(1-smooth(0, 1., step-1.2-1.4*lean))      # nothing from where its outline was drawn elsewhere, and nothing beside the edge of what lies before it
        away = 1. if bare is not None else smooth(.2*long, .4*long, np.linalg.norm(p-J[1], axis=1))      # round the point of an elbow no other picture sees any better. A figure of light has nothing but glow along its edge
        if bare is not None: ok *= smooth(.6, 2.4, see(rim(new, c))[on])
        W[:, j] = ok*free[on]*(np.sign(p[:, 0]) == np.sign(J[0, 0]))*smooth(.1+.12*away, .34+.26*away, faces[on])*smooth(.06*long, .24*long, a)*(1-smooth(.6*low, .8*low, b)); AT[:, j] = np.clip((np.clip(at[on], -.5, 1.5)+.5)/2*65535+.5, 0, 65534)
        dark = np.where(worn < .0031308, worn*12.92, 1.055*np.maximum(worn, 1e-9)**(1/2.4)-.055); coats.append(np.dstack((np.round(dark*255), np.full((S, S), 255))).astype("u1")); start.append([c["side"], c["size"]*S, S, S]); tell(n, "light", np.exp(gain).round(2), "places", int((W[:, j] > .3).sum()))
    much = np.minimum(W.max(1)/.6, 1); few = slice(None, None, 4); tree = cKDTree(p[few]); mean = lambda q, r: np.array([q[few][i].mean() if len(i) else 0. for i in tree.query_ball_point(p, r, workers=hands())]); much = mean(smooth(.45, .9, mean(much, .6)), 1.3)*smooth(0, .15, W.max(1))      # whole patches, no crumbs
    like = np.c_[p, 3*figure.rest.normals[on]]; off = mean((W.max(1) < .05).astype("f4"), .8) > .5      # and where they end the one turns into the other bit by bit
    if off.any(): much *= smooth(0, .5*FADE, cKDTree(like[off]).query(like, range(1, min(12, int(off.sum()))+1), workers=hands())[0].mean(1))
    lead = (W*np.array([1. if "-in-" in n else .55 for n in names], "f4"))**6      # no two drawings have the same folds, so the one that looks into the crook has them
    share = lead/np.maximum(lead.sum(1, keepdims=True), 1e-30); keep = much > .004; all_ = np.zeros(len(P), bool); all_[on] = keep; by = np.asarray(figure.rest.corners).reshape(-1, 3); by = by[(by < len(P)).all(1)]; all_[by[all_[by].any(1)]] = True; keep = all_[on]; much = np.where(much > .004, much, 0)      # a triangle at the edge asks all its three corners where it lies
    return dict(on=on[keep], at=AT[keep], face=np.round(255*share[keep]*much[keep, None]).astype("u1"), start=np.array(start, "f4")), coats


def sleeve(here, name, figure, code, names, tell=lambda *a: None):
    """Put the pictures of bent arms on a figure that does not wear them yet. True when there is something new."""
    from .shared import whole
    names = inside(here, names); key = told(here, code, names)
    if not names or worn_inside(here, code, names) is not None: return False
    found, coats = sleeves(name, figure, here, names, tell)
    (here/"sleeves.npz").unlink(missing_ok=True)      # should this end halfway, nothing says that they belong together
    for old in here.glob("sleeve-[0-9][0-9].png"): old.unlink()
    for j, a in enumerate(coats): put(here/f"sleeve-{j:02d}.png", Image.fromarray(a), compress_level=1)
    with whole(here/"sleeves.npz") as new: np.savez(new, key=key, **found)
    return True


def worn_inside(here, code, names):
    """What `sleeve` wrote for just this figure and these pictures, or None."""
    names = inside(here, names)
    if not names or not (here/"sleeves.npz").is_file() or not all((here/"around"/n).is_file() for n in names): return None
    with np.load(here/"sleeves.npz") as z: return {q: z[q] for q in z.files} if str(z["key"]) == told(here, code, names) and len(z["start"]) == len(list(here.glob("sleeve-[0-9][0-9].png"))) else None


def sleeved(here, out, coats, code, names):
    """The coat of a kept figure with what bent arms show of its sleeves, as more pictures after its own."""
    if (z := worn_inside(here, code, names)) is None: return coats
    old = out["seen"]; many, more, on = old.shape[1], len(z["start"]), z["on"]; seen = np.zeros((len(old), many+more), old.dtype); seen[:, :many] = old; row = seen[on]; m = z["face"].astype(int).sum(1)/255
    face = row["face"].astype(int); face[:, :many] = np.round(face[:, :many]*(1-m[:, None])); face[:, many:] = z["face"]; best = face.argmax(1); face[np.arange(len(on)), best] += np.where(m > 0, 255-face.sum(1), 0); row["face"] = np.clip(face, 0, 255)
    row["at"][:, many:], row["see"][:, many:], row["own"][:, many:] = z["at"], 159, row["own"][:, many-1:many]; row["own"][:, 1] = np.round(row["own"][:, 1]*(1-m[:, None])); seen[on] = row      # 159 is as light as the picture itself
    even = out["even"].reshape(-1, 12, 4); one = np.zeros((more, 12, 4), "f4"); one[..., :3] = 1; first = len(out["start"]); rings = out["rings"].copy(); rings[0] = first+more
    out.update(seen=seen, start=np.concatenate((out["start"], z["start"])).astype("f4"), even=np.concatenate((even[:first], one, even[first:])).reshape(-1, 4).astype("f4"), rings=rings); return [*coats, *(np.asarray(Image.open(p)) for p in sorted(here.glob("sleeve-[0-9][0-9].png")))]
