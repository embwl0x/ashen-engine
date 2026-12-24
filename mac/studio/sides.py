"""The guide from pictures taken all round someone to a figure that moves. One command does all of it:

    ./run.sh agent bring FOLDER

The names say which side each picture shows, such as `front.jpg`, `right-90.jpg` or `back_left_135.png`. Ashen works out
the rest, says which side it has not seen and hands over the words to have that picture drawn."""
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import around
from .around import MOST, POOL, Around, Limb, side_of, turned
from .schema import Problem

VERSION = 6                                      # a figure made by an older one is made again
KINDS = (".png", ".jpg", ".jpeg", ".webp")
WIDEST = 60                                      # degrees between two whole pictures before one more is worth having


def pictures_in(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in KINDS and not p.name.startswith(".") and not re.search(r"contact.?sheet|thumbnail|preview", p.name, re.I))


def given(folder):
    """The pictures of a folder when they show one thing from all round, by the sides in their names. None when they do not."""
    files = pictures_in(folder); sides = {p: side_of(p.stem) for p in files}; told = {round(turned(a)/20) % 18 for a in sides.values() if a is not None}
    return sides if len(told) > 3 and sum(a is not None for a in sides.values()) >= .7*len(files) else None


def words(side):
    a = abs(round(side)); way = "right" if side > 0 else "left"
    if a < 8: return "straight from the front"
    if a > 172: return "straight from behind"
    if 82 <= a <= 98: return f"in exact side profile, facing the {way} edge of the picture"
    return f"turned {a} degrees from the camera towards the {way} edge of the picture"+(", so we see mostly the back" if a > 98 else "")


def ask_for(side, close=False):
    """What to tell an image tool so it draws the side that is missing."""
    body = "Head and shoulders, the same size in the frame as the other close pictures." if close else "The whole figure from the hair to the soles with a small margin, portrait format. Standing upright, both arms straight and held out to the sides at 45 degrees, fingers together, feet shoulder-width apart, so the backdrop shows between the arms and the body and between the legs."
    return f"The same person as in the pictures I give you, seen {words(side)}. Nothing else changes, as if only the camera walked round: the same face, hair, clothes, pose and light. {body} Level camera far away with a long lens. Plain dark backdrop, no floor, no shadow, no text."


def key(here, reading):
    h = sha256(json.dumps([VERSION, reading["around"]], sort_keys=True).encode()); [h.update((here/"around"/n).read_bytes()) for n in sorted(reading["around"])]; return h.hexdigest()


def load(here, reading, tell=lambda *a: None):
    """The figure of a folder, made once and kept."""
    code, file = key(here, reading), here/"worn.npz"
    if file.is_file():
        with np.load(file) as z:
            if str(z["key"]) == code: return kept(here, z, reading)
    names = sorted(reading["around"]); some = dict(zip(names, POOL.map(lambda n: around.Picture(here/"around"/n, reading["around"][n]), names))); empty = [n for n, q in some.items() if q.empty]
    if empty: raise Problem("set", f"Nothing stands out from the backdrop in {', '.join(empty)}. Use a plainer picture, or leave it out with set {json.dumps({empty[0]: None})}")
    if all(q.close for q in some.values()): raise Problem("picture", "All of these are cut off below. Add pictures that show the whole figure, from top to toe")
    out, coats, order, found, field = around.dressed(some, tell); made = dict(out=out, coats=coats, field=field); figure = Around(made, reading.get("height", 1.7)); [old.unlink() for old in here.glob("coat-*.png")]
    list(POOL.map(lambda i: Image.fromarray(coats[i]).save(here/f"coat-{i:02d}.png", compress_level=1), range(len(coats)))); limbs = [dict(name=l.name, on=l.on, joints=l.joints.tolist(), radii=l.radii.tolist()) for l in out["limbs"]]
    seen = [dict(name=n, side=round(-float(out["start"][i][0]), 1), close=bool(some[n].close)) for i, n in enumerate(order)]
    np.savez(file, key=code, limbs=json.dumps(limbs), pictures=json.dumps(seen), bind=figure.bind, **{k: out[k] for k in ("p", "n", "f", "colour", "seen", "start", "even", "rings", "skin", "piece")}); figure.pictures = seen
    return figure


def kept(here, z, reading):
    out = {k: z[k] for k in ("p", "n", "f", "colour", "seen", "start", "even", "rings", "piece")}; out["skin"] = int(z["skin"]); out["limbs"] = [Limb(q["name"], dict(on=q["on"]), np.array(q["joints"]), np.array(q["radii"])) for q in json.loads(str(z["limbs"]))]
    figure = Around(dict(out=out, coats=list(POOL.map(lambda p: np.asarray(Image.open(p)), sorted(here.glob("coat-*.png")))), bind=z["bind"]), reading.get("height", 1.7)); figure.pictures = json.loads(str(z["pictures"])); return figure


def gaps(pictures, close):
    """The sides nobody has seen, widest first: the middle of each gap and how wide it is."""
    a = sorted(q["side"] for q in pictures if q["close"] == close)
    if not a: return []
    return sorted(((turned(x+((y-x) % 360 or 360)/2), (y-x) % 360 or 360) for x, y in zip(a, a[1:]+a[:1])), key=lambda g: -g[1])


def beside(name, figure, here, moves):
    """Every whole picture over the figure from the same side, then the figure in motion."""
    from .figures import font, stage, views
    from .render import render
    from .scene import Shot
    some = sorted((q for q in figure.pictures if not q["close"]), key=lambda q: q["side"]); some = [some[i] for i in np.unique(np.linspace(0, len(some)-1, min(6, len(some))).round().astype(int))]
    plan = stage(name, figure, [{"life": 0} for _ in some]); far = -plan["camera"]["eye"][1]
    for i, q in enumerate(some): item = plan["objects"][f"figure_{i}"]; item["rotation"] = [0, 0, q["side"]-float(np.degrees(np.arctan2(item["position"][0], far)))]      # turned so the lens sees exactly that side
    take = render(Shot(plan), "preview", {"at": 0, "size": "hd", "quality": "film"}, "0"*20); drawn = Image.open(take["file"]).convert("RGB"); lit = np.flatnonzero(np.abs(np.asarray(drawn, float)-np.asarray(drawn, float)[:, :3].mean(1, keepdims=True)).sum(2).max(1) > 90); drawn = drawn.crop((0, max(0, lit[0]-20), drawn.width, min(drawn.height, lit[-1]+20))) if len(lit) else drawn
    wide = drawn.width/len(some); shown = [ImageOps.contain(Image.open(here/"around"/q["name"]).convert("RGB"), (int(wide)-6, 600)) for q in some]; top = Image.new("RGB", (drawn.width, max(i.height for i in shown)+26)); d = ImageDraw.Draw(top)
    for i, (q, im) in enumerate(zip(some, shown)): top.paste(im, (int((i+.5)*wide-im.width/2), 0)); n = Path(q["name"]).stem; d.text(((i+.5)*wide, top.height-6), f"{n if len(n) < 20 else n[:8]+'..'+n[-9:]}, {q['side']:.0f}°", font=font(15), fill="white", anchor="mb")
    rows = [top, drawn, views(name, figure, moves)[1]]; page = Image.new("RGB", (drawn.width, sum(r.height for r in rows))); y = 0
    for r in rows: page.paste(r, (0, y)); y += r.height
    return page


def advance(source, change=None, height=None, way="cli", ask=None, tell=lambda *a: None):
    """Take a folder of pictures, or the figure made of it, one step further."""
    from .figures import HOME, font
    path = Path(source).expanduser(); fresh = path.is_dir(); name = (re.sub(r"[^a-z0-9_-]+", "-", path.resolve().name.lower()).strip("-_")[:40] or "figure") if fresh else source; here = HOME/name; file = here/"reading.json"; say = lambda **q: ask("bring", picture=name, **q)
    reading = json.loads(file.read_text()) if file.is_file() else None
    if fresh and (reading is None or "around" not in reading or reading.get("from") != str(path.resolve())):
        if reading is not None: name = f"{name[:33]}-around"; here = HOME/name; file = here/"reading.json"; reading = json.loads(file.read_text()) if file.is_file() else None
    if fresh:
        old = (reading or {}).get("around", {}); out = (reading or {}).get("without", []); files = pictures_in(path); names = {re.sub(r"[^A-Za-z0-9_.-]+", "-", p.stem)+".jpg": p for p in files}; (here/"around").mkdir(parents=True, exist_ok=True)
        def bring_in(n):
            p, to = names[n], here/"around"/n
            if to.is_file() and to.stat().st_mtime >= p.stat().st_mtime: return
            im = ImageOps.exif_transpose(Image.open(p)); im = Image.alpha_composite(Image.new("RGBA", im.size, "black"), im.convert("RGBA")).convert("RGB"); im.thumbnail((2048, 2048), Image.LANCZOS); im.save(to, quality=96, subsampling=0)
        list(POOL.map(bring_in, names)); reading = {"from": str(path.resolve()), "height": (reading or {}).get("height", 1.7), "around": {n: old.get(n, side_of(Path(n).stem)) for n in names if n not in out}, "without": out}
    if height: reading["height"] = height
    for n, q in (change or {}).items():
        match = [k for k in [*reading["around"], *reading["without"]] if n in (k, Path(k).stem) or Path(n).stem == Path(k).stem]
        if not match: raise Problem(f"set.{n}", "Name one of the pictures: "+", ".join(sorted(reading["around"])))
        if q is None: reading["around"].pop(match[0], None); reading["without"] = sorted({*reading["without"], match[0]})
        elif isinstance(q, (int, float)) and abs(q) <= 360: reading["around"][match[0]] = turned(q); reading["without"] = [k for k in reading["without"] if k != match[0]]
        else: raise Problem(f"set.{n}", "Give the side in degrees: 0 from the front, 90 facing the right edge of the picture, -90 the left, 180 from behind. null leaves the picture out")
    file.write_text(json.dumps(reading, indent=1)+"\n"); sheet = here/"sheet.png"; unsaid = sorted(n for n, a in reading["around"].items() if a is None); answer = dict(figure=name, look=str(sheet), sides={n: a if a is None else round(a) for n, a in reading["around"].items()})
    if unsaid or len(reading["around"]) < 4 or len(reading["around"]) > MOST:
        names = sorted(reading["around"]); across = min(6, max(1, len(names))); page = Image.new("RGB", (across*300, -(-len(names)//across)*340)); d = ImageDraw.Draw(page)
        for i, n in enumerate(names): im = ImageOps.contain(Image.open(here/"around"/n), (292, 300)); x, y = i % across*300, i//across*340; page.paste(im, (x+(300-im.width)//2, y)); a = reading["around"][n]; d.text((x+150, y+320), f"{n}: {'which side?' if a is None else f'{a:.0f}°'}", font=font(15), fill="#ffd166" if a is None else "white", anchor="mm")
        page.save(sheet); few = f"A figure takes 4 to {MOST} pictures and here are {len(names)}. "*(not 4 <= len(names) <= MOST)
        return dict(step="1 of 2: say the sides", do=few+(f"Look at the sheet and give the side of {', '.join(unsaid)} in degrees with `change`: 0 from the front, 90 facing the right edge of the picture, -90 facing the left edge, 180 from behind. null leaves one out." if unsaid else "Leave some out with null, or put more in the folder and run this again."),
                    change=say(set={(unsaid or names or ['front.jpg'])[0]: 90}), next=say(), ready=False, **answer)
    figure = load(here, reading, tell); can = figure.mover.can(); liked = [m for m in ("walk", "wave", "cheer", "dance", "look", "hop", "sway", "turn") if m in can][:4]; beside(name, figure, here, liked).save(sheet); missing = []
    for close in (False, True): missing += [dict(side=round(a), gap=round(w), draw=ask_for(a, close)) for a, w in gaps(figure.pictures, close) if w > WIDEST][:2]
    from .agent import save
    from .figures import stage
    lead = liked[0]; scene = save(dict(stage(name, figure, [{"do": [{"move": lead, "from": .5, "to": 3.5}]}], aspect="square"), duration=4)); notes = figure.report["notes"]
    more = f" No picture shows it from {missing[0]['side']}°, the middle of a gap of {missing[0]['gap']}°. It will do as it is. For a better one give `missing[0].draw` to an image tool with the nearest pictures, put the result in the folder and run this again." if missing else ""
    return dict(step="2 of 2: alive", do="Look at the sheet: your pictures, the figure from the same sides under them, and the figure in motion. If a picture was read from the wrong side, send its degrees with `change`. Otherwise it is done, and `next` films it."+(" Worth knowing: "+" ".join(notes) if notes else "")+more,
                change=say(set={sorted(reading["around"])[0]: 0}), next=ask("render", scene=scene), ready=True, can=can, joints=figure.report["joints"], missing=missing, scene=scene, use={"json": {"shape": "figure", "figure": name, "do": lead, "material": "floor"}, "python": f's.bring("{name}", do="{lead}")'}, **answer)
