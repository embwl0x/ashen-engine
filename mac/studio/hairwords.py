"""Hair in plain words. Each word stands for its cause, so any sentence of them is a haircut nobody had to foresee.

    read("two loose fishtail braids with wispy bangs, dark red")

A word is a length, a bend, a state, a colour, a cut, or something that is tied. Words that go before a noun belong to it."""
from difflib import get_close_matches
import re

from .haircut import HAIR, KNOTS

# How long hair is that ends there, in cm from the root.
ENDS = dict(ear=13, cheek=17, jaw=20, chin=22, neck=26, shoulder=33, collarbone=38, chest=46, bust=46, armpit=44, elbow=62, rib=54, back=56, waist=68, hip=82, thigh=100, knee=128)
# What a word does to the whole head.
CAUSES = {**{k: dict(curl=v) for k, v in dict(straight=0, wavy=.5, waves=.5, curly=.8, curls=.8, coily=1.3, coils=1.3, kinky=1.45, spirals=.95).items()},
    **{k: dict(wave=.85, pitch=3.4, clump=.9, curl=.85) for k in ("ringlets", "ringlet", "corkscrew", "corkscrews", "spiral")}, "crimped": dict(wave=.22, pitch=1.6, curl=.6),
    "sleek": dict(curl=0, loose=.4, volume=.8), "smooth": dict(loose=.4), "neat": dict(loose=.5), "tidy": dict(loose=.5), "messy": dict(loose=2.3), "tousled": dict(loose=2.2, curl=.5),
    "frizzy": dict(loose=2.6), "windswept": dict(loose=2.2, sweep=.8), "wild": dict(loose=2.6, volume=1.5), "bedhead": HAIR["bedhead"], "wet": dict(wet=.65), "damp": dict(wet=.3), "soaked": dict(wet=1), "greasy": dict(wet=.35), "dry": dict(wet=0),
    "slick": dict(sweep=1.05, wet=.5, loose=.3), "slicked": dict(sweep=1.05, wet=.5, loose=.3), "swept": dict(sweep=.95), "combed": dict(sweep=.9, loose=.5),
    "voluminous": dict(volume=1.6), "full": dict(volume=1.4), "bouncy": dict(volume=1.4), "fluffy": dict(volume=1.5, loose=1.8), "flat": dict(volume=.6), "fine": dict(thickness=.8), "sparse": dict(density=.5), "thinning": dict(density=.55, recession=2.2), "receding": dict(recession=2.6),
    "layered": dict(layers=.5), "layers": dict(layers=.5), "feathered": dict(layers=.6, blunt=0), "choppy": dict(layers=.45, clump=.85, loose=1.6),
    "highlights": dict(streaks=.5), "streaks": dict(streaks=.6), "streaked": dict(streaks=.6), "greying": dict(grey=.35), "graying": dict(grey=.35)}
# Cuts, as causes too.
CUTS = {**HAIR, "crop": HAIR["cropped"], "pixie": dict(length=7, layers=.35, shaved=.35, sweep=.2, curl=.2, clump=.7), "lob": dict(length=30, curl=.2, blunt=.9), "shag": dict(length=26, layers=.65, curl=.5, loose=1.7, clump=.75),
    "mullet": dict(length=32, layers=.88, shaved=.3, curl=.35), "mohawk": dict(length=11, strip=4.5, shaved=1, fade=0, sweep=.3, volume=1.6, lift=2.6, curl=.1), "quiff": dict(length=9, sweep=1, volume=1.7, shaved=.7, curl=.2, lift=1.5), "pompadour": dict(length=13, sweep=1.1, volume=2, shaved=.7, curl=.15, lift=1.7),
    "bowl": dict(length=14, blunt=1, curl=0, part=0, fringe=dict(like="blunt")), "pageboy": dict(length=24, blunt=1, curl=.1, fringe=dict(like="blunt")), "crew cut": dict(length=2.4, shaved=.9), "taper": dict(length=6, shaved=.8), "bald": dict(length=0),
    "spiky": dict(length=6, lift=2.2, clump=.9, volume=1.5, curl=0, sweep=.1), "spikes": dict(length=6, lift=2.2, clump=.9, volume=1.5, curl=0, sweep=.1), "moustache": dict(moustache=2.3), "beard": dict(beard=5), "stubble": dict(stubble=1), "undercut": {**HAIR["undercut"], "sweep": .9}}
# What is tied, the words before it saying where and how.
TIED = {**{k: dict(like="tail") for k in ("ponytail", "tail")}, "pigtail": dict(like="tail", two=1), "bunches": dict(like="tail", two=1), "bun": dict(like="bun"), "topknot": dict(like="bun", at="crown"), "chignon": dict(like="bun", at="low"), "updo": dict(like="bun", size=4.5),
    **{k: dict(like="braid") for k in ("braid", "plait")}, "fishtail": dict(like="braid", strands=5), "twist": dict(like="twist"), "cornrow": dict(like="rows"), "row": dict(like="rows"), **{k: dict(like="locs") for k in ("loc", "dread", "dreadlock")}}
PLACE = dict(high="high", low="low", top="crown", crown="crown", middle="middle", nape="nape", back="middle", left="left", right="right", front="front", centre="middle", center="middle")
COLORS = dict(black="#15110f", brown="#4a2f20", brunette="#3b2519", chestnut="#5d3420", auburn="#6e2f1c", red="#8c2f16", ginger="#a5552a", copper="#a5512a", blond="#c4a06a", blonde="#c4a06a", golden="#c59a50", platinum="#e0d6bf", strawberry="#c07c50", sandy="#a98a5e", honey="#b0824a",
    grey="#8f8d8a", gray="#8f8d8a", silver="#b9b9b8", white="#e2e0da", pink="#d8709a", blue="#2f57b0", navy="#1c2a58", green="#2f7d4a", purple="#69348f", violet="#7443a0", teal="#1f7f84", turquoise="#2b9ea0", orange="#c95a1c", yellow="#d8b32e", lavender="#a78fc4", burgundy="#4f1420")
NUMBER = {**{w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}, "single": 1, "pair": 2, "double": 2, "twin": 2, "couple": 2, "several": 6, "many": 12}
FILL = set("a an the her his their its of hair haircut hairstyle hairdo style cut worn tied tie pulled put up down to at in into is are length long-ish and with on it that each both very really quite so rather some little bit slightly natural hanging falling gathered held set as by like strand strands cm centimetres centimeters inches inch part parting parted".split())
MUCH = dict(very=1.35, really=1.35, super=1.4, extra=1.35, extremely=1.6, slightly=.55, little=.6, bit=.6, softly=.7, somewhat=.75)


def read(text, notice=None):
    """The fields of hair that a sentence means. What nobody understands goes into `notice`, else it is a Problem that names it."""
    text = text.lower().strip()
    if text in HAIR: return dict(HAIR[text])
    told = re.sub(r"(\d+(?:\.\d+)?)\s*(cm|mm|inch(?:es)?|in|\")(?![a-z])", lambda m: f" {float(m[1])*dict(cm=1, mm=.1).get(m[2], 2.54):g}cm ", text)
    told = re.sub(r"\bshort (back|top)? ?(and )?sides\b", "faded", told)
    told = re.sub(r"\bcrew[- ]cut\b", "crew-cut", re.sub(r"\bhalf[- ]up(?:[ -,]*half[- ]down)?\b", "half-up", told))
    parts = re.split(r"\s*(?:,|;|\.(?!\d)|\bwith\b|\band\b|\bbut\b|\bplus\b)\s*", re.sub(r"\b(without|no|not)\b", r", \1", told))
    out, ties, lost, color, half = {}, [], [], None, False
    for part in parts:
        words = re.findall(r"#[0-9a-f]{6}|\d+(?:\.\d+)?cm|\d+|[a-z']+", part.replace("crew-cut", "crewcut").replace("half-up", "halfup"))
        said, off, much, noun, k = {}, False, 1., None, 0           # `said` waits for its noun
        left = set(words)
        while k < len(words):
            w = words[k]
            k += 1
            nxt = words[k] if k < len(words) else ""
            one = w[:-1] if w.endswith("s") and w[:-1] in TIED else w
            if w in ("without", "no", "not"): off = True
            elif w in MUCH: much = MUCH[w]
            elif w.startswith("#"): color = w
            elif w.endswith("cm") and w[0].isdigit(): said["length"] = float(w[:-2])
            elif w.isdigit() or w in NUMBER:
                said["strands" if nxt.startswith("strand") else "count"] = int(w) if w.isdigit() else NUMBER[w]
            elif w in ("fringe", "bangs", "bang"):
                out["fringe"] = False if off else dict(like=said.pop("fringe", "blunt"))
                if "length" in said or "size" in said: out["fringe"]["level"] = 1.5+2.5*(said.pop("length", 9) < 9)-1.5*(said.pop("size", 1) > 1)
                noun, off = "fringe", False
            elif w in ("curtain", "wispy"): said["fringe"] = w
            elif w == "blunt" and {"bangs", "fringe"} & left: said["fringe"] = "blunt"
            elif w == "blunt": out["blunt"] = 1
            elif w in ("part", "parting", "parted", "parts"):
                at = said.pop("at", None)
                right = "right" in words
                out["part"] = 0 if off or {"middle", "centre", "center", "central"} & left else (-1 if right else 1)*(4.6 if "deep" in left else 3.2)
                if off: out["sweep"] = 1
                if at in ("left", "right", "middle"): words = [q if q not in ("left", "right", "middle", "centre", "center") or i < k else "the" for i, q in enumerate(words)]
                noun, off = "part", False
            elif w == "deep" and {"part", "parting", "parted"} & left: pass
            elif w in ("shaved", "shaven", "undercut") and {"side", "sides", "left", "right", "back"} & left:
                out.update(shaved=1, fade=0)
                if one_ := {"left", "right"} & left: out["shavedOn"] = min(one_)
                words = [q if q not in ("side", "sides", "left", "right", "back") else "the" for q in words]
                noun = "sides"
            elif w in ("each", "both", "either") and nxt.startswith("side"):
                said["count"], k = 2, k+1
            elif w in ("side", "sides") and "swept" in left: out["part"] = 3.6
            elif w in ("side", "sides") and noun == "tie" and not {"left", "right"} & left: said["at"] = "side"
            elif w in ("side", "sides") and {"left", "right", "part", "parting", "parted"} & left: pass
            elif w in ("faded", "tapered"): out["shaved"] = .9
            elif w == "crewcut": out = {**CUTS["crew cut"], **out}
            elif w == "halfup":
                half = True
            elif w == "half" and nxt in ("bun", "ponytail", "braid"): said["take"] = "top"
            elif w == "space" and nxt.startswith("bun"): said.update(count=2, at="space")
            elif w == "box" and nxt.startswith(("braid", "twist")): said["patches"] = 1
            elif w in ("french", "dutch", "crown", "halo", "milkmaid") and nxt.startswith(("braid", "plait", "of")): said["kind"] = {"halo": "crown", "milkmaid": "crown"}.get(w, w)
            elif w in ("braided", "plaited", "twisted", "rope") and (nxt.rstrip("s") in TIED or nxt in ("into",)): said["lay"] = "twist" if w in ("twisted", "rope") else "braid"
            elif w in ("braided", "plaited"): ties.append({**dict(like="braid"), **said}); said = {}
            elif w == "strand" or w == "strands": pass
            elif w == "fishtail" and nxt.startswith(("braid", "plait")): said["strands"] = 5
            elif one in TIED:
                if off: out["tie"] = []; off = False; continue
                if grip := said.pop("grip", None): out.setdefault("loose", .5 if grip == "tight" else 1.8)
                ties.append(tied(one, w != one, said, ties))
                said, noun = {k_: v for k_, v in said.items() if k_ == "length"}, "tie"
            elif w in ENDS or w.rstrip("s") in ENDS and w not in ("backs",):
                if w == "back" and ("sweep" in out or {"slicked", "combed", "swept", "brushed", "pulled"} & left): out["sweep"] = max(out.get("sweep", 0), .95)
                elif w == "back" and not {"mid", "length", "down", "long"} & left: said["at"] = "middle"
                else: out["length"] = ENDS.get(w) or ENDS[w.rstrip("s")]
            elif w == "mid": pass
            elif w in ("long", "short", "tiny", "big", "large", "small", "huge", "tight", "loose", "thick", "thin"):
                if w in ("long", "short"): said["length"] = ("x", {"long": 1.5, "short": .62}[w]**much)
                elif w in ("tight", "loose") : said["grip"] = w
                elif w in ("thick", "thin"): said["heavy"] = w
                else: said["size"] = dict(tiny=.55, small=.75, big=1.35, large=1.35, huge=1.75)[w]
                much = 1.
            elif w in PLACE and (w not in ("top", "crown", "back") or nxt or k > 1): said["at"] = PLACE[w]
            elif w == "side" and (nxt.rstrip("s") in TIED or nxt in ("part", "parting", "swept", "fringe", "bangs")):
                if nxt.rstrip("s") in TIED: said["at"] = "side"
                elif nxt not in ("part", "parting"): out.setdefault("part", 3.4); said["fringe"] = "curtain" if nxt != "swept" else said.get("fringe", "curtain")
            elif w == "crew" or w in CUTS:
                row = CUTS[w]
                if off: off = False; out.update({k_: 0 for k_ in row if k_ in ("beard", "moustache", "stubble", "shaved")}); continue
                out, noun = scaled({**row, **out}, said), "cut"
                said = {}
            elif w in CAUSES:
                row = dict(CAUSES[w])
                if off: row = {k_: 0 if k_ in ("curl", "wet", "streaks", "layers", "grey") else 1 for k_ in row if k_ not in ("wave", "pitch", "clump")}
                elif much != 1: row = {k_: 1+(v-1)*much if k_ in ("loose", "volume", "density", "thickness") else v*much for k_, v in row.items()}
                if grip := said.pop("grip", None) if w in ("curls", "waves", "coils", "ringlets", "curly", "wavy") else None:
                    if "pitch" in row: row["pitch"] *= .6 if grip == "tight" else 1.5
                    else: row["curl"] *= 1.35 if grip == "tight" else .72
                if (size := said.pop("size", 0) if w in ("curls", "waves", "ringlets", "coils") else 0): row["volume"] = 1.3; row["curl"] = row["curl"]/size**.5
                out.update({k_: min(v, 1) if k_ in ("wet", "layers", "grey") else v for k_, v in row.items()})
                off, much = False, 1.
            elif w in COLORS or w in ("dark", "light", "pale", "bright", "dyed", "ash", "salt", "pepper"):
                if w == "salt": out["grey"] = .5; color = color or COLORS["black"]
                elif w in COLORS:
                    if color is None or color == "": color = tone(COLORS[w], said.pop("tone", None))
                    elif noun != "streaks": color = mixed(color, COLORS[w])
                elif w != "pepper": said["tone"] = w
            elif w == "hair" or w in ("lengths", "length", "on") or w in FILL:
                if w == "hair" or w == "length": out, said = scaled(out, said), {k_: v for k_, v in said.items() if k_ not in ("length", "grip", "heavy", "size")}
            else: lost.append(w)
        if noun == "tie" and ties:                                 # what follows a tie still belongs to it, as in "a bun at the nape"
            for k_ in ("at", "count", "strands"):
                if k_ in said and ties[-1]["like"] not in ("rows", "crown"): ties[-1][k_] = said.pop(k_)
            if "size" in said: ties[-1]["size"] = 3.4*said.pop("size")
        if noun != "tie" or "length" in said: out, said = scaled(out, said), {}
    if half: ties = [{"take": "top", **q} for q in ties[:1]]+ties[1:] or [dict(like="tail", at="high", take="top")]
    if len(ties) > 1 and "take" not in ties[0]:                    # locs, plaits and rows can be gathered once more
        rows_, *more = ties
        if rows_["like"] in ("locs", "braids", "twists") and more[0]["like"] in ("tail", "bun"): ties = [{**{k_: v for k_, v in q.items() if k_ != "like"}, **rows_, "at": q.get("at", "middle"), "end": "wind" if q["like"] == "bun" else "fall"} for q in spread(more[0])]
        elif rows_["like"] == "rows" and more[0]["like"] == "tail": ties = [rows_]
        elif rows_["like"] == "rows" or more[0]["like"] == "rows" or rows_["like"] in ("french", "dutch", "crown"): lost.append(f"{rows_['like']} with {more[0]['like']}")
    ties = [q for one in ties for q in spread(one)]
    if out.get("shaved") == 1 and "strip" not in out: out.setdefault("length", 13)
    if ties:
        out.setdefault("length", 33 if ties[0]["like"] in ("tail", "braid", "twist", "french", "dutch", "braids", "twists", "locs") else 28 if ties[0]["like"] != "rows" else 10)
        for k_ in ("ponytail", "braid", "bun", "rows"): out.pop(k_, None)
        out["tie"] = ties
        if ties[0]["like"] == "locs": out["clump"] = .9
    if color: out["color"] = color
    if out.get("fringe") is False: out.pop("fringe")
    if lost:
        near = {w: get_close_matches(w, sorted({*CAUSES, *CUTS, *TIED, *COLORS, *ENDS, *PLACE, "fringe", "bangs", "curtain", "wispy", "part", "long", "short", "french braid", "dutch braid", "box braids"}-{w}), 2, .55) for w in dict.fromkeys(lost)}
        said_ = "; ".join(f"{w}: try {' or '.join(q)}" if q else f"{w}: say it as a length, a bend, a colour, a cut or a tie" for w, q in near.items())
        if notice is None:
            from .schema import Problem
            raise Problem("hair", f"Not understood in \"{text}\": {said_}. See describe hair")
        notice["not_understood"] = said_
    return out


def tied(name, more, said, before):
    """One tie from its noun and the words before it."""
    q = dict(TIED[name])
    if kind := said.get("kind"): q["like"] = kind
    if said.get("patches") or name == "twist" and more and said.get("count", 9) > 4 or name == "braid" and more and said.get("count", 2) > 4: q["like"] = {"braid": "braids", "twist": "twists"}[q["like"]]
    if q["like"] in ("locs", "braids", "twists") and "count" in said and said["count"] > 4: q["patches"] = said["count"]
    elif q["like"] == "rows":
        if "count" in said: q["count"] = said["count"]
    elif said.get("count") or q.pop("two", 0) or more and q["like"] in ("bun", "braid", "tail", "twist", "french", "dutch"): q["count"] = said.get("count", 2)
    q.pop("two", None)
    if "at" in said and q["like"] not in ("rows", "crown"): q["at"] = said["at"]
    for k in ("strands", "take", "lay"):
        if k in said: q[k] = said[k]
    if "size" in said and q["like"] == "bun": q["size"] = 3.4*said["size"]
    elif "size" in said or "heavy" in said: q["wide"] = 1.05*(said.get("size") or dict(thick=1.35, thin=.7)[said["heavy"]])
    return q


def spread(q):
    """Two of one kind sit left and right of the head, more go round it."""
    q = dict(q)
    count = q.pop("count", 1) if q["like"] != "rows" else 1
    at = q.get("at")
    if q["like"] in ("french", "dutch") and count > 1: return [{**q, "over": "sides" if count == 2 else "back", **({} if count == 2 else dict(count=count))}]
    if q["like"] in ("locs", "braids", "twists", "crown", "rows"): return [q]
    if at == "side": q["at"] = [60, 5]
    if at == "space": q["at"] = "high"
    if count < 2: return [q]
    up = {"space": 55, "high": 48, "crown": 60, "low": -8, "nape": -16}.get(at, 14)
    if count == 2: ways = (90, -90) if up > 40 else (70, -70) if up > 0 else (38, -38)
    else: ways = [(i-(count-1)/2)*min(70, 260/count) for i in range(count)]
    size = dict(size=2.9) if q["like"] == "bun" and "size" not in q else {}
    return [{**q, **size, "at": [round(a), up]} for a in ways]


def scaled(out, said):
    """What was said of the whole head: long, short, tight, big."""
    out = dict(out)
    if (long := said.pop("length", None)) is not None:
        if isinstance(long, tuple):
            alone = "length" not in out
            out["length"] = round((30 if alone else out["length"])*long[1]*(1 if long[1] > 1 or not alone else .45), 1)
        else: out["length"] = long
    if (grip := said.pop("grip", None)): out["loose"] = .5 if grip == "tight" else 1.7
    if (heavy := said.pop("heavy", None)): out.update(density=1.35 if heavy == "thick" else .65, volume=out.get("volume", 1)*(1.2 if heavy == "thick" else .8))
    if (size := said.pop("size", None)): out["volume"] = round(out.get("volume", 1)*size, 2)
    return out


def tone(ink, how):
    c = [int(ink[i:i+2], 16) for i in (1, 3, 5)]
    if how == "dark": c = [.5*v for v in c]
    elif how in ("light", "pale", "bright"):                       # hair keeps its hue as it gets lighter, and goes to white only from there
        k = min(1.65, 225/max(c))
        c = [k*v+.45*(1.65/k-1)*(235-k*v) for v in c]
    elif how == "ash": c = [.7*v+.3*sum(c)/3 for v in c]
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, v))) for v in c)


def mixed(a, b): return "#%02x%02x%02x" % tuple((int(a[i:i+2], 16)+int(b[i:i+2], 16))//2 for i in (1, 3, 5))


def styled(value, notice=None):
    """Hair as somebody gives it, a length, a colour, words or fields, as fields."""
    if isinstance(value, bool) or value is None: return {}
    if isinstance(value, (int, float)): return dict(length=value)
    if isinstance(value, str): return dict(color=value) if value.startswith("#") and len(value) == 7 else read(value, notice)
    q = {k: v for k, v in value.items() if k != "like"}
    base = read(value["like"], notice) if isinstance(value.get("like"), str) else {}
    q = {**base, **q}
    if "tie" in q: q["tie"] = tie_fields(q["tie"])
    if isinstance(f := q.get("fringe"), str): q["fringe"] = read(f if f.endswith(("fringe", "bangs")) else f+" fringe").get("fringe", False)
    return q


CUT = {"like", "tie", "bun", "ponytail", "braid", "rows", "locks", "clump", "length", "shaved", "strip"}


def restyled(old, new):
    """What somebody wears once `new` is said of their hair. Dyed or parted anew it keeps its cut and its ties, cut or tied anew only its colour."""
    old, said = styled(old), styled(new)
    cut = said.keys()-{"color", "grey"} if isinstance(new, (str, int, float)) else CUT & new.keys()
    return {**({k: v for k, v in old.items() if k == "color"} if cut else old), **said}


def tie_fields(value):
    """One tie or several, in words or fields, as rows for plan()."""
    out = []
    for q in value if isinstance(value, list) else [value] if value else []:
        said = q if isinstance(q, str) else q.get("like", "tail")
        if said in KNOTS: rows = [dict(like=said)]
        else:
            rows = read(said).get("tie")
            if not rows:
                from .schema import Problem
                raise Problem("hair.tie", f"\"{said}\" ties nothing. Try high ponytail, low bun, two braids, "+", ".join(KNOTS))
        out += [{**row, **({} if isinstance(q, str) else {k: v for k, v in q.items() if k != "like"})} for row in rows]
    return out
