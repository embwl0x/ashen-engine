"""Answers about Ashen itself: `./run.sh agent describe s.text` or a question in plain words. Everything comes from what
is running here (the methods of a shot, the fields of a scene, the actions, the guides and the examples), so an answer
always fits this copy and nobody has to open the source."""
from difflib import get_close_matches
from functools import lru_cache
from importlib import import_module
import inspect
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]

# Scene fragments used by both the JSON shot and its Python example.
EFFECTS = {
    "weather":dict(weather="storm"),
    "water":dict(water="sea"),
    "volume":dict(volumes=dict(fire=dict(like="campfire",position=[-.7,0,0]))),
    "group":dict(materials=dict(finish=dict(color="#456680")),objects=dict(assembly={"build":1, "break":1.5,
        "objects":dict(block=dict(shape="box",material="finish"))})),
}


def effect(name, scene):
    if name=="group":
        group = scene["objects"]["assembly"]
        block = group["objects"]["block"]
        color = scene["materials"][block["material"]]["color"]
        return f'with s.group(build={group["build"]}, breaks={group["break"]}): s.add("{block["shape"]}", "{color}")'
    if name=="volume":
        return f's.volume({scene["volumes"]["fire"]!r})'
    return f's.{name}({scene[name]!r})'


# One line that works for everything a Python shot can call. s is the shot and t the time in seconds.
EXAMPLES = {
    **{name:effect(name,scene) for name,scene in EFFECTS.items()},
    "camera": "s.camera((0, -5+t, 1.6), (0, 0, 1), 40)",
    "box": 's.box("#456680")',
    "cylinder": 's.cylinder("#456680")',
    "sphere": 's.sphere("#456680")',
    "ring": 's.ring("#d8a24a", metallic=.9)',
    "fly": 's.fly((-8, -9, 3), (6, 3, 2), "hero", via=[(-2, -6, 2)], at=[1.5])',
    "orbit": "s.orbit(6, 30+12*t, 15, (0, 0, 1))",
    "light": "s.light(time=17.5)",
    "lamp": 's.lamp((1, -1, 2.4), "#ffb070", 12, aim=(0, 0, 1), spread=50, show=True)',
    "add": 's.add("sphere", "#d8a24a", (0, 0, 1), .5, roughness=.2, metallic=1)',
    "blow": 's.blow("desk", at=.5, hit=(0, 0, .75), like="hammer")',
    "marks": 's.marks(3)',
    "swarm": 's.swarm("sphere", [(x, y, .1) for x in range(-5, 6) for y in range(12)], scale=.1, color="#7fd0ff", emission=2)',
    "mesh": 's.mesh([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [(0, 1, 2)], "#ffffff")',
    "crowd": 's.crowd(24, who="winter", path=[[-7,0],[7,0]])',
    "measured": 's.measured("wave")',
    "person": 's.person((0, 0, 0), heading=20, cut="bun", smile=.4)',
    "bring": 's.bring("fox", (0, 0, 0), do=["wave"])',
    "place": 's.place("citadel")',
    "sculpt": 's.sculpt("traveler", do="wave", heading=10)',
    "model": 's.model("robot", (0, 0, 0), heading=30)',
    "text": 's.text("ASHEN", (0, 0, 0), .6, color="#ffd9a0", metallic=1, roughness=.25)',
    "title": 's.title("Chapter one", "bottom left", .04)',
    "picture": 's.picture("examples/places/citadel/picture.png", (0, 1, .5), 1.6, glow=1)',
    "floor": 's.floor("#8a8f96")',
    "float": 's.float(boat)',
    "city": 's.land("fjord"); s.city(town="harbour")',
    "building": 's.building(height=120, style="glass", seed=3)',
    "car": 's.car(color="#be1b15")',
    "land": 's.land("alps")',
    "plant": 's.plant("oak")',
    "season": 's.season("autumn")',
    "world": 's.world("after rain")',
    "ground": 's.ground("meadow")',
    "cover": 's.cover(s.plant("fir"), on="floor", count=500, seed=3)',
}
OWN = {"u": ("How far the shot has come, from 0 at its start to 1 at its end.", "s.camera((2-4*s.u, -8, 1.8), (0, 0, 1))"),
       "t": ("The time in seconds, the same t that build gets.", 's.add("sphere", pos=(0, 0, 1+.2*s.t))'),
       "duration": ("How long the shot lasts in seconds, from DURATION.", "left = s.duration-s.t"),
       "scene": ("The Core scene behind the shot, for what has no call of its own. scene.objects lists all that was added.", "s.scene.objects[-1].casts_shadow = False"),
       "view": ("The camera as it stands now, with eye, target, fov, near, far and roll.", "x, y, z = s.view.eye"),
       "meshes": ("Every mesh so far by the name of its object.", 'points = s.meshes["planet"].positions')}
# What a shot imports for itself: where it lives, what it is for, its calls and a shot that works.
HELPERS = {
    "studio.body": ("Measured people in smooth suits. Try describe body athlete.", ("body","stride","walkers","Body.pose","Body.draw","Body.join","Body.distance"),
                    'from studio.body import body\nDURATION = 3\nb = body("athlete",head=True)\ndef build(s,t):\n    s.camera((1,-4,1),(0,0,.95),31)\n    b.pose(t/1.04,walk=True).draw(s)'),
    "studio.cloth": ("Cloth and strands that hang, blow in the wind and slide over bodies. Simulated once, then posed at any time.",
                     ("sheet", "weave", "rib", "triangles", "Cloth", "Cloth.step", "Cloth.record", "Fabric", "Fabric.mesh"), """from functools import cache
import numpy as np
from studio.cloth import Cloth, Fabric, sheet, triangles, weave

DURATION = 4
POINTS, QUADS = sheet(1.5, 1, 31, 21)

@cache
def banner():
    links, give = weave(POINTS, QUADS)
    free = np.ones(len(POINTS)); free[:31] = 0          # the top row stays where it is
    cloth = Cloth(POINTS+[0, 0, 2], links, faces=triangles(QUADS), freedom=free, give=give, weight=.45/len(POINTS))
    return cloth.record(DURATION, wind=lambda t: (.6, 2+2*np.sin(2*t), 0)), Fabric(QUADS, len(POINTS))

def build(s, t):
    s.camera((-1.5, -4, 1.6), (0, 0, 1.5), 36)
    s.light(time=15)
    pose, fabric = banner()
    s.add(fabric.mesh(pose(t), "#a02018"))"""),
    "studio.swarm": ("A rotation of its own for every copy of s.swarm.", ("turns",), """import numpy as np
from studio.swarm import turns

PLACES = np.array([(x, y, 0) for x in range(-3, 4) for y in range(5)], float)

def build(s, t):
    s.camera((0, -7, 3), (0, 1, 0), 40)
    s.light(time=15)
    s.swarm("box", PLACES, turns((0, 0, 1), np.arange(len(PLACES))*.2+t), scale=.3)"""),
}
SHOT = {
    "DURATION": "How long the shot lasts, in seconds. DURATION = 6",
    "ASPECT": 'wide, square or portrait. ASPECT = "wide"',
    "CUTS": "Movies find camera cuts by themselves. Name the seconds only when the scene changes and the camera stays. CUTS = [2, 4.5]",
    "build": "def build(s, t): draws one moment. It runs for every sample, so make everything from t and nothing from the last frame.",
    "HAND": 'Changes laid over the shot by name, before any call runs. HAND = {"town": {"neon": .6}, "tube-1, tube-2": {"color": "#00c0ff"}, "light": {"haze": .2}, "crowd.12": False}. '
            "A name is what name= says, or camera, light, world, or item3 as the stage counts what has no name. A comma goes between several names and * stands for any part of one. "
            "Something you called light yourself is objects.light. What HAND sets stays still where the script moves it.",
    "COMMON": "Metal functions the other hooks can call.",
    "SKY": "Metal that paints the sky.",
    "MOVE": "Metal that bends the points of copies on the graphics card, as wind does to grass. tag tells objects apart, data has the numbers a swarm gave each copy.",
    "MATERIAL": "Metal that changes color, roughness, glow or clearness of a surface before it is lit. tag tells objects apart, data has the numbers a swarm gave each copy.",
    "SURFACE": "Metal that changes the lit color of a surface.",
    "POST": "Metal that changes the finished picture. uv runs from 0 to 1.",
    "SOUNDTRACK": "Sound that belongs to this shot, as in --mix.",
}
ALIKE = {"word": "text title", "words": "text title", "letter": "text", "logo": "picture text", "caption": "title", "subtitle": "title", "credit": "title",
         "dent": "blow marks", "scratch": "blow claw", "scar": "blow marks", "crater": "blow stone", "chip": "blow brittle", "gouge": "blow claw", "strike": "blow", "punch": "blow", "gunshot": "blow bullet", "bullet": "blow", "hammer": "blow",
         "shatter": "break hit", "fracture": "break pieces", "assemble": "build pieces beat", "collapse": "break pieces",
         "photo": "picture", "image": "picture", "jpg": "picture", "png": "picture", "screen": "picture glow", "video": "movie film", "blur": "focus aperture lens",
         "longer": "whole shots", "chrome": "metallic roughness", "bokeh": "focus aperture lens", "dof": "focus aperture lens", "depth": "focus aperture", "glow": "emission bloom", "shine": "emission metallic roughness", "neon": "emission lamp",
         "sky":"light bodies layers", "planet":"bodies ring", "mist":"layers fog", "underwater":"light water", "fog": "fog air", "haze": "light fog", "visibility": "light haze", "daylight": "light time", "cloud": "light clouds", "beam": "air lamp", "hologram": "clear material", "transparent": "transmission clear glass", "see-through": "transmission clear glass",
         "people": "crowd person", "crowd": "crowd", "meadow": "plant grass cover", "grove": "plant cover", "grass": "plant cover wind", "forest":"plant cover", "tree":"plant", "rocks":"plant boulder", "many": "swarm copies", "instance": "swarm copies", "duplicate": "copies", "clone": "copies", "fence": "copies along", "follow": "tracks", "chase": "follow tracks", "human": "person sculpt", "character": "person sculpt bring",
         "waterfall":"land falls", "stream":"land brook", "reed":"ground shore", "leaf":"plant whorl", "mountain":"land alps",
         "flag": "cloth", "banner": "cloth", "curtain": "cloth", "woman": "person sculpt", "man": "person sculpt", "talk": "speech mouth", "lipsync": "speech mouth", "walk": "motion route move", "fbx": "model", "glb": "model export", "gltf": "model export", "usdz": "export", "usd": "export", "blender": "export model", "unity": "export", "unreal": "export", "godot": "export", "threejs": "export", "iphone": "export usdz",
         "flight": "fly camera", "drone": "fly camera bank", "avoid": "fly clearance",
         "orbit": "around way", "circle": "around", "keyframe": "tracks", "row": "copies", "grid": "copies", "blocked": "seen hides", "occluded": "seen hides", "hidden": "seen hides", "cutoff": "found framing",
         "spectacles": "glasses", "eyeglasses": "glasses", "wrinkle": "skin age", "blemish": "skin", "freckle": "skin", "smoke": "smoke plume", "chimney": "smoke",
         "music": "soundtrack sound score", "audio": "sound soundtrack", "song": "sound soundtrack", "voice": "speech dialogue", "slow-motion": "speed fps", "slowmo": "speed fps",
         "sides": "several folder pictures", "angles": "several folder pictures sides", "turnaround": "several folder pictures sides", "4k": "size", "resolution": "size", "fast": "quality draft", "shake": "camera", "zoom": "fov camera", "join": "film shots", "edit": "film patch",
         "transition": "fade dissolve cut film", "folder": "film pictures", "rain": "spray swarm", "snow": "swarm dust", "particle": "sparks swarm dust", "ocean": "water", "sea": "water",
         "cyberpunk": "neon city", "futuristic": "neon glass city", "medieval": "timber gothic town", "skyscraper": "skyline city", "downtown": "city", "suburb": "town village", "lake": "land water fjord", "snowcapped": "land alps snow",
         "mirror": "reflection metallic", "color": "material color", "colour": "material color", "sun": "light", "night": "light stars zenith", "shader": "hook material surface metal"}
PLAIN = set("a an the i to do does how can of in on for and or my me is it its with make want what which use using get have from be that this so at by as add put set "
            "ashen shot scene there some them where you your into out up".split())


def words(text):
    out = []
    for w in re.findall(r"[a-z0-9][a-z0-9-]*", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower().replace("_", " ")):
        for end in () if w == "glasses" else ("ings", "ing", "ies", "es", "s", "ed"):
            if len(w) > len(end)+3 and w.endswith(end) and not w.endswith("ss"):
                w = w[:-len(end)]+("y" if end == "ies" else ""); break
        if w.endswith("y") and len(w) > 3: w = w[:-1]+"i"               # copy and copies, body and bodies
        out.append(w.rstrip("e") if len(w) > 4 else w)
    return out


def shown(value):
    return f"({', '.join(f'{v:g}' for v in value)})" if isinstance(value, tuple) and all(isinstance(v, (int, float)) for v in value) else repr(value)


def called(name, f, skip=()):
    """How something is called, with all it takes, and what it says about itself."""
    given, star = [], False
    for p in inspect.signature(f).parameters.values():
        # What is skipped is only ever said by name. Leaving out one that is said by its place would move the rest.
        if p.name == "self" or p.name in skip and p.kind is p.KEYWORD_ONLY:
            continue
        if p.kind is p.KEYWORD_ONLY and not star:
            given.append("*"); star = True
        given.append(("**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else "")+p.name+("" if p.default is p.empty else "="+shown(p.default)))
    return f"{name}({', '.join(given)})", " ".join((inspect.getdoc(f) or "").split())


def helper(where):
    """What a shot can import, with every call in it."""
    about, calls, example = HELPERS[where]
    out = []
    for name in calls:
        f = import_module(where)
        for word in name.split("."):
            f = getattr(f, word)
        out.append(". ".join(filter(None, called(name, f))))
    return {"about": about, "import": f"from {where} import "+", ".join(n for n in calls if "." not in n), "calls": out, "example": example}


def method(name, skip=()):
    """How to use something on s, with a line that works."""
    if name in OWN:
        return {"name": "s."+name, "about": OWN[name][0], "example": OWN[name][1]}
    from .direct import Stage
    call, text = called("s."+name, getattr(Stage, name), skip)
    out = {"call": call, "example": EXAMPLES[name]}
    if text:
        out["about"] = text
    if name in ("box","cylinder","sphere","ring"):
        out["about"] = SIZES[name][0]
    if name == "person":
        from .schema import PERSON
        out["settings"] = {k: v.get("default", "auto") for k, v in PERSON["properties"].items()}
        out["motion"] = "idle, walk (1.12 m/s), run (2.53 m/s) or route=[{'walk':2}, {'turn':90}]. See describe person FIELD for ranges."
    if name == "add":
        from .direct import OWN as special
        from .schema import SHAPES
        out["shapes"] = [k for k in SHAPES if k not in special]
    if name in ("floor","water","text","mesh","swarm","title"):
        source = passed(name)
        skip = {"shape","tube","seed","count","splashes","drop"}
        if name != "mesh": skip.update(("pos","scale","rot"))
        if name == "water": skip.update(("shadow","reflection"))
        skip.update(inspect.signature(getattr(Stage, name)).parameters)
        out["options"] = {k: p.default for k,p in inspect.signature(source).parameters.items()
                          if p.default is not p.empty and k not in skip}
    return out


# What fits in a frame: size at scale one, distance back, height of eye and of target.
SIZES = {
    "sphere": ("Ball centred at pos, radius 1 m. Scale is its radius in metres.", 4, 1, 0),
    "ring": ("Flat torus in XY centred at pos, radius 1 m to the tube centre. Scale is that radius. Rotate 90 about X to stand it up.", 3, 2, 0),
    "box": ("1 m cube standing on pos, the centre of its base. Scale is the full size in metres: width X, depth Y, height Z.", 2.6, 1.3, .5),
    "cylinder": ("Upright drum standing on pos, the centre of its base. Scale is the full size in metres: width X, depth Y, height Z, all 1 at first.", 2.4, 1.3, .5),
    "plant": ("An oak stands 10 m tall, its root at position.", 19, 1.6, 5),
    "terrain": ("2 m square, valley along Y at Z=0. Ridges rise toward X=±1. Look along +Y from inside the tile. Start with Z scale below half the X scale for an open sky.", 13, .62, 2.65),
    "building": ("Stands on position. Use build or break, groups and copies.", 202, 42, 58),
    "car": ("4.7 m long, 1.9 m wide. kind takes a name or a row of your own, see describe car sports. Use along on its position track.", 6, 1.4, .77),
    "city": ("In JSON give one of town, size, height, traffic, people, bustle, wet, snow, square or blocks. Without them it is a small tile of plain towers, 2 m square.", 46, 2.1, 6),
    "sparks": ("Looping 1 s fountain from position toward +Z, about .5 m high. Give it emission.", 1.4, .38, .25),
    "mug": ("Hollow cup, base at position, .16 m high, radius .048 m, handle at +X.", .35, .18, .08),
    "carrier": ("Hollow bowl, base at position, .16 m high, radius .15 m, handles at ±X.", .55, .28, .07),
    "bottle": ("Open bottle, base at position, .246 m high, radius .045 m. Neck points up.", .5, .16, .12),
    "key": ("Skeleton key lying flat in XY, .12 m long, teeth toward +X.", .14, .16, 0),
    "pool": ("Rippling square, 3 m across in XY, centred at position. Scale XY for footprint.", 2.5, 1.6, 0),
    "spray": ("Droplets arc up about .2 m from splash XY in local metres. Needs splashes.", .55, .21, .09),
    "reeds": ("Grass rooted on a 1 m square in XY, .16 to .65 m tall. Bends with wind.", 1.4, .45, .29),
    "dust": ("Drifting specks in a 1 m cube rising from position. Wind moves them in XY.", 1.7, .55, .45),
    "smoke": ("Soft plume rising about 1 m along Z, blown by XY wind.", 2.2, .67, .55),
    "crowd": ("", 7, 1.6, 1), "measured": ("", 3.6, 1.2, 1), "person": ("", 3.6, 1.2, .87), "text": ("", 4, .54, .3), "picture": ("", 2.6, 1, .95),
    "figure": ("Height from the picture import, front toward -Y. The fox is .9 m tall.", 2, .6, .44),
    "sculpture": ("Parts in cm, placed in metres. The traveler stands facing -Y.", 3.8, 1.15, .9),
    "model": ("Size and front come from the import. First run ./run.sh agent bring robot.glb and use its name.", 4, 1.4, .85),
    "place": ("Use the picture's eye height in metres. For citadel it is 2.2.", 0, 2.2, 2.2),
}


def recipe(name):
    """One small scene in each language, with the fields that belong to this shape."""
    from .direct import OWN, Stage
    from .schema import OBJECT, SHAPES, USED_BY
    shape = next((k for k,v in OWN.items() if v == name), name)
    kind = shape if shape in SHAPES else "sphere"
    about, back, high, aim = SIZES.get(kind, ("", 4, 1, 0))
    call = OWN.get(shape, name if name in methods() else "add")
    skip = {k for k,allowed in USED_BY.items() if kind not in allowed} if shape in SHAPES else set()
    out = method(call, skip if call=="add" or call in ("box","ring","sphere","cylinder") else ())
    if shape in SHAPES:
        params = inspect.signature(getattr(Stage, call)).parameters
        defaults = {k: p.default for k,p in params.items() if p.default is not p.empty}
        defaults.update(position=[0]*3, rotation=[0]*3, scale=[1]*3, casts_shadow=kind!="smoke",
                        count={"city":225,"sparks":512}.get(kind,256), person={}, life=None if kind=="sculpture" else 1)
        out["fields"] = {k: "required" if k in ("shape","material",kind) and k!="person" else defaults.get(k)
                         for k in OBJECT if k!="objects" and k not in skip}
        if kind in ("building","car"):
            out["fields"]["material"] = None
        if about: out["about"] = about+(" "+out["about"] if kind in OWN else "")
        if call == "add":
            out.pop("shapes")
            out["example"] = f's.add("{kind}", "#456680")'
    eye, target = (round(.23*back,3), -back, high), (0, 0, aim)
    if kind == "place": target = (0, 8, aim)
    if kind == "city": eye, target = (0,-back,high), (0,0,aim)
    if kind == "terrain": eye, target = (0,-back,high), (0,14,aim)
    material = dict(color="#456680",roughness=.55)
    item = dict(shape=kind, material="finish")
    scene = dict(version="1", duration=2, light=dict(time=15), camera=dict(eye=eye, target=target, fov=38),
                 materials=dict(finish=material), objects=dict(subject=item))
    line, extra = out["example"], ""
    if kind == "land":
        from .land import LANDS
        out["rows"] = list(LANDS)
        out["fields"].update(material=None,land="alps")
        eye,target = (0,-90,3),(0,2600,700)
        scene["camera"].update(eye=eye,target=target)
        scene["light"].update(time=10)
        item.pop("material")
        item.update(land="alps")
    if kind == "plant":
        item.pop("material")
        item.update(kind="oak")
        out["fields"]["material"] = None
        scene["materials"].pop("finish")
    if kind == "terrain":
        item.update(position=[0,6,-.8],scale=[24,30,9],seed=14)
        material.update(color="#274249")
        line = 's.add("terrain", "#274249", (0,6,-.8), (24,30,9), seed=14)'
        extra = EXAMPLES["water"]
        scene.update(EFFECTS["water"])
    if kind == "city":
        item.update(seed=8,wet=True,blocks={"1,1":"park"})
        scene["light"] = dict(time=18.4)
    if kind in ("building","city"):
        from .urban import STYLES,TOWNS,ROOMS,ROOFS,PARTS,DISTRICTS,SIGNS,LIGHTS,ROOFTOP,STACK
        from .schema import WARES,LAID
        from .traffic import FLOW
        out["rows"] = {k:list(v) for k,v in dict(building=STYLES,town=TOWNS,room=ROOMS,roof=ROOFS,part=PARTS,block=DISTRICTS,sign=SIGNS,lights=LIGHTS,rooftop=ROOFTOP,stack=STACK,flow=FLOW,ware=WARES,laid=LAID).items()}
    if kind=="building": item.update(height=120,style="glass",seed=3)
    if kind=="car": item.update(color="#be1b15")
    if kind == "ring": material.update(color="#d8a24a", metallic=.9)
    if kind == "crowd":
        item.pop("material")
        item.update(count=24,who="winter",path=[[-7,0],[7,0]])
        out["fields"].update(material=None,count=40)
    if kind == "measured":
        item.update(goal="wave")
        out["fields"].update(material=None,physique="athlete")
    if kind == "person": material.update(color="#286776")
    if kind == "text": material.update(color="#ffd9a0", metallic=1, roughness=.25)
    if kind in ("mug","carrier","bottle","key"):
        material.update(color="#efa959",metallic=.85,roughness=.22)
        line = f's.add("{kind}", "#efa959", metallic=.85, roughness=.22)'
    if kind in ("sparks","dust"):
        material.update(color="#ffac42", emission=4)
        line = f's.add("{kind}", "#ffac42", emission=4)'
    if kind in ("pool","spray"):
        item["splashes"] = [dict(at=0,xy=[0,0])]
        line = f's.add("{kind}", "#456680", splashes=[{{"at":0,"xy":[0,0]}}])'
        out["preview"] = "--at .12"
    if kind in OWN:
        item.update({"person":dict(rotation=[0,0,20],person=dict(cut="bun",smile=.4)), "text":dict(text="ASHEN",size=.6),
                     "picture":dict(picture="examples/places/citadel/picture.png",width=1.6,glow=1,position=[0,1,.5]),
                     "figure":dict(figure="fox",do=["wave"]), "sculpture":dict(sculpture="traveler",do="wave",rotation=[0,0,10]),
                     "place":dict(place="citadel"), "model":dict(model="robot",rotation=[0,0,30])}.get(kind,{}))
    if shape not in SHAPES:
        eye, target = (0,-5,1.6), (0,0,1)
        scene["camera"] = dict(eye=eye,target=target,fov=40)
        item.update(position=[0,0,1],scale=[.5]*3)
        material.update(color="#d8a24a",roughness=.2,metallic=1)
        if name=="fly":
            scene["objects"] = dict(hero=scene["objects"].pop("subject"))
            scene["camera"] = dict(eye=(-8,-9,3),target=target,fov=45,fly=dict(to=(6,3,2),subject="hero",via=[(-2,-6,2)],at=[1.5]))
        if name in EFFECTS: scene.update(EFFECTS[name])
        if name not in ("mesh","add","swarm","group"): extra = EXAMPLES["add"]
        if name=="lamp": scene["lamps"] = dict(key=dict(position=[1,-1,2.4],color="#ffb070",power=12,aim=target,spread=50,show=True))
        if name=="light": scene["light"] = dict(time=17.5)
        if name=="orbit": scene["tracks"] = {"camera.eye":[[2,{"around":target,"turn":24}]]}
        if name=="camera": scene["tracks"] = {"camera.eye":[[0,eye],[2,[0,-3,1.6]]]}
        if name=="swarm": item.update(position=[-1,0,1],scale=[.1]*3,copies=dict(count=11,step=[.2,0,0]))
        if name=="title": item.update(shape="text",text="Chapter one")
        if name in ("title","mesh","swarm"):
            out["alternative"] = "Python only. JSON shows "+{"title":"solid letters","mesh":"a stock shape","swarm":"a row with copies"}[name]+"."
    if name in ("plant","ground"):
        from .grow import KINDS,GROUNDS
        out["rows"] = list(KINDS if name=="plant" else GROUNDS)
    if name=="world":
        from .schema import WORLDS
        out["rows"] = list(WORLDS)
        scene.update(world="after rain",camera=dict(eye=(-2,-40,1.9),target=(1,0,5.5),fov=42))
        scene.pop("light")
        scene["objects"]["subject"] = dict(shape="city",material="finish",seed=5,height=22)
        return dict(out,json=scene,python='DURATION = 2\ndef build(s,t):\n    s.camera((-2,-40,1.9),(1,0,5.5),42)\n    '+line+'\n    s.city(seed=5,height=22)')
    if name=="season":
        from .grow import SEASONS
        out["rows"] = list(SEASONS)
        scene["season"] = "autumn"
        scene["objects"]["subject"] = dict(shape="plant",kind="oak",height=2)
        extra = 's.plant("oak", height=2)'
    if name=="ground":
        scene["objects"]["subject"] = dict(shape="box",material="finish",position=[0,0,-.05],scale=[120,120,.05],ground="meadow")
        scene["materials"]["finish"] = dict(made="grass")
    if name=="cover":
        eye,target = (0,-42,14),(0,0,4)
        scene["camera"] = dict(eye=eye,target=target,fov=42)
        scene["objects"]["subject"] = dict(shape="plant",kind="fir",cover=dict(on="base",count=500,seed=3))
        scene["materials"].pop("finish")
        extra = ""
    if name in ("blow","marks"):
        eye, target = (.1,-.4,1), (0,0,.75)
        scene["camera"] = dict(eye=eye,target=target,fov=40)
        scene["light"] = dict(time=17)
        scene["materials"]["finish"] = dict(made="oak")
        scene["objects"] = dict(desk=dict(shape="box",material="finish",scale=[1.2,.8,.75],blows=[{"at":.5,"hit":[0,0,.75],"like":"hammer"}]))
        extra = 's.box(scale=(1.2,.8,.75), made="oak", name="desk")'
        if name=="marks":
            scene["marks"] = 3
            extra += "\n    "+EXAMPLES["blow"]
        out["rows"] = list(books()["blow"])
        out["preview"] = "--at 1"
    if name=="float":
        extra = 's.water("lake")\n    boat = s.box("#d8a24a", scale=(.6,1,.2))'
        out["alternative"] = "Python only. Use s.float after s.water to follow the waves."
    if name=="fly": extra = extra[:-1]+', name="hero")'
    camera = "" if name in ("camera","orbit","fly") else f"s.camera({eye}, {target}, {scene['camera']['fov']})"
    light = "" if name=="light" else f's.light(time={scene["light"]["time"]})'
    grounded = name=="cover" or kind in ("plant","car","building","mug","carrier","bottle","key","box","cylinder","person","measured","crowd","sculpture","figure","reeds","text")
    if grounded or name=="floor":
        scene["objects"]["base"] = dict(shape="box",material="base",position=[0,0,-.05],scale=[120,120,.05],casts_shadow=True)
        scene["materials"]["base"] = dict(color="#384453" if grounded else "#8a8f96",roughness=.55)
    lines = [camera, light, 's.floor("#384453")' if grounded else "", extra, line]
    if name!="float": out["json"] = scene
    out.update(example=line, python="DURATION = 2\ndef build(s, t):"+"".join("\n    "+q for q in lines if q))
    return out


def rang(schema):
    if "enum" in schema:
        return "one of "+", ".join(map(str, schema["enum"])) if schema.get("type") != "boolean" else " or ".join(str(q).lower() for q in schema["enum"])
    if "anyOf" in schema:
        return " or ".join(dict.fromkeys(filter(None, map(rang, schema["anyOf"]))))
    if "minimum" in schema:
        return f"{schema['minimum']} to {schema.get('maximum', 'any')}"
    return schema.get("type", "")


def passed(name):
    """What takes the settings that a call of a shot only passes on."""
    from .direct import Stage
    from .swarm import Swarm
    from .titles import title
    return {"swarm": Swarm, "title": title}.get(name, Stage.add)


def methods():
    from .direct import Stage
    return [k for k in vars(Stage) if k in EXAMPLES]


def names():
    """All that a shot can say after s."""
    return [*methods(), *OWN]


def shot():
    """Everything a Python shot can use, on one page."""
    about = {}
    for name in names():
        about["s."+name] = method(name)["example"]
    return {"file": 'DURATION = 6\n\ndef build(s, t):\n    s.camera((0, -5, 1.6), (0, 0, 1))\n    s.light(time=15)\n    s.add("sphere", "#d8a24a", (0, 0, 1+.2*t), .5, metallic=1)',
            "s": about, "beside build": SHOT, "more": "./run.sh agent describe s.text gives every argument. A question in plain words works too.",
            "draw": "./run.sh shot FILE.py preview --at 0"}


def fields(schema, path, deep=0):
    """Every described field below a schema with its path."""
    for name, q in schema.get("properties", {}).items():
        yield f"{path}.{name}", q
        if deep < 4:
            for one in (q, q.get("items") or {}, q.get("additionalProperties") if isinstance(q.get("additionalProperties"), dict) else {}, *q.get("anyOf", [])):
                yield from fields(one, f"{path}.{name}"+(".NAME" if one is q.get("additionalProperties") else ""), deep+1)


def prose(text):
    """Markdown as plain words: a link keeps what it says, pictures and tags go, and code stays as it is."""
    plain = lambda m: m[0] if m[0][0] == "`" else m[1] or " "
    return " ".join(re.sub(r"`[^`]*`|!\[[^\]]*\]\([^)]*\)|<[^>]+>|\[((?:`[^`]*`|[^\]`])*)\]\([^)]*\)", plain, re.sub(r"```.*?```", " ", text, flags=re.S)).split())


def short(text, most):
    """The start of a text, up to a whole word and never inside a piece of code."""
    if len(text) <= most:
        return text
    text = text[:most]
    return (text[:text.rindex("`")] if text.count("`") % 2 else text).rsplit(" ", 1)[0]+" …"


@lru_cache(maxsize=1)
def library():
    """All there is to know, as (kind, name, words, answer)."""
    from .agent import ACTIONS, SECTIONS, inputs
    from .schema import SHAPES
    out = []
    for name in SHAPES:
        q = recipe(name)
        out.append(("shape", name, f"{name} {name} {name} {q['about']}", {"about":q["about"], "example":q["example"], "more":"./run.sh agent describe object "+name}))
    for name in methods():
        q = method(name)
        out.append(("shot", "s."+name, f"{name} {name} {name} {q['call']} {q.get('about', '')} {' '.join(q.get('settings', ()))}", q))
    for name, text in SHOT.items():
        out.append(("shot", name, f"{name} {name} {text}", {"about": text}))
    for name, (text, _) in OWN.items():
        out.append(("shot", "s."+name, f"{name} {text}", method(name)))
    for name in HELPERS:
        q = helper(name)
        out.append(("shot", name, f"{name} {name} {' '.join(HELPERS[name][1]*2)} {q['about']} {' '.join(q['calls'])}", q))
    for name, entry in ACTIONS.items():
        out.append(("action", name, f"{name} {name} {name} {entry[0]}", {"about": entry[0], "more": f"./run.sh agent describe {name}"}))
        for field, q in inputs(name)["properties"].items():
            if q.get("description") and name in ("render", "film", "bring", "sculpt", "watch", "score", "export"):
                out.append(("action", f"{name} {field}", f"{field} {field} {name} {q['description']}", {"about": q["description"], "more": f"./run.sh agent describe {name} {field}"}))
    seen = set()
    for section in ("scene", "way", "filmed"):
        for path, q in fields(SECTIONS[section], section):
            text = q.get("description")
            if text and (path.split(".")[-1], text) not in seen:
                seen.add((path.split(".")[-1], text))
                out.append(("film.json" if section == "filmed" else "scene.json", path.split(".", 1)[1], f"{path.replace('.', ' ')} {path.split('.')[-1]} {text}", {"about": text, "takes": rang(q)}))
    for file in sorted(ROOT.glob("*.md")):
        if file.stem in ("CONTRIBUTING", "QUALITY", "AGENTS", "README", "LINUX", "WINDOWS"):
            continue
        top, head, lines, fence = file.stem.title(), None, [], False
        for line in [*file.read_text(encoding="utf-8").splitlines(), "# end"]:
            fence ^= line.startswith("```")
            if line.startswith("#") and not fence:
                body = "\n".join(lines).strip()
                if head and body:
                    code = re.search(r"```(\w*)\n(.*?)```", body, re.S)
                    example = code and code[2].strip()
                    if code and code[1] == "json" and example[0] == '"':       # part of a scene, given as an object of its own
                        example = "{"+example+"}"
                    anchor = re.sub(r"[^\w -]", "", head.lower()).strip().replace(" ", "-")
                    q = {"about": short(prose(body), 600), **({"example": example} if code else {}), "read": f"{file.name}#{anchor}"}
                    out.append(("guide", f"{top}: {head}", f"{head} {head} {head} {body}", q))
                head, lines = line.lstrip("# ").strip(), []
            else:
                lines.append(line)
    for file in sorted((ROOT/"examples").glob("*.py")):
        about = re.match(r'\s*"""(.*?)"""', file.read_text(encoding="utf-8"), re.S)
        if about:
            text = " ".join(about[1].split())
            out.append(("example", f"examples/{file.name}", f"{file.stem} {text}", {"about": short(text, 400), "draw": f"./run.sh shot examples/{file.name} preview --at 1"}))
    for title, book in filled().items():
        for name, row in book.items():
            inside = " ".join(re.findall(r"[a-z]+", json.dumps(row, default=str).lower()))
            out.append(("row", f"{title} {name}", f"{name} {name} {name} {title} {inside}", {"about": f"A row of {title}: every field of it is open, and a row of your own works the same way.", "more": f"./run.sh agent describe {title} {name}"}))
    return [(kind, name, words(text), answer) for kind, name, text, answer in out]


def filled():
    """The rows that are filled in already, by what they are of. None of these lists is closed."""
    from .urban import STYLES, TOWNS, ROOMS, SIGNS
    from .land import LANDS
    from .nature import VOLUMES, WATERS, WEATHERS
    from .grow import KINDS
    from .marks import STRIKERS
    from .motor import MOTORS
    return dict(blow=STRIKERS, car=MOTORS, town=TOWNS, building=STYLES, room=ROOMS, sign=SIGNS, land=LANDS, plant=KINDS, volume=VOLUMES, water=WATERS, weather=WEATHERS)


@lru_cache(maxsize=1)
def books():
    """Every table of filled rows by what its rows are."""
    from .urban import STYLES, TOWNS, ROOMS, ROOFS, PARTS, DISTRICTS, SIGNS, LIGHTS, ROOFTOP, STACK
    from .schema import WARES, LAID, SKIES, WORLDS, CLOUDS
    from .traffic import FLOW
    from .nature import VOLUMES, WATERS, WEATHERS, VOLUME_BASE, WATER_BASE, WEATHER_BASE
    from .body import PEOPLE, GRIP, GOALS, RIGS, PACES, PADS, UNDER
    from .grow import GROUNDS, SEASONS
    from .matter import ROWS
    from .act import VERBS
    from .haircut import HAIR
    def presets(base, rows):
        return {name:{k:v for k,v in {**base,**row}.items() if v is not None} for name,row in rows.items()}
    return dict(filled(),body=PEOPLE,grip=GRIP,goal=GOALS,building=STYLES,town=TOWNS,room=ROOMS,roof=ROOFS,part=PARTS,block=DISTRICTS,sign=SIGNS,lights=LIGHTS,rooftop=ROOFTOP,stack=STACK,flow=FLOW,ware=WARES,laid=LAID,
                volume=presets(VOLUME_BASE,VOLUMES), water=presets(WATER_BASE,WATERS), weather=presets(WEATHER_BASE,WEATHERS),
                ground=GROUNDS,season=SEASONS,sky=SKIES,light=SKIES,world=WORLDS,cloud=CLOUDS,clouds=CLOUDS,made=ROWS,material=ROWS,rig=RIGS,gait=PACES,pad=PADS,under=UNDER,verb=VERBS,hair=HAIR)


def props(spec):
    """The fields of a schema, whichever of its forms it takes."""
    out = dict(spec.get("properties", {}))
    for one in spec.get("anyOf", ()):
        out.update(props(one))
    return out


@lru_cache(maxsize=1)
def things():
    """The fields of everything that has a name and fields, from its schema, its rows and its call together."""
    from .agent import SECTIONS
    from .direct import Stage
    from .schema import SCENE, OBJECT, TOWN, CITY, VEHICLE, GROW
    out = {}
    def add(name, more):
        out.setdefault(name, set()).update(more)
    for title, book in books().items():
        for row in book.values():
            add(title, row if isinstance(row, dict) else ())
    for name, spec in (*SECTIONS.items(), *SCENE["properties"].items(), *OBJECT.items(), ("town", TOWN), ("city", TOWN), ("car", VEHICLE), ("plant", GROW)):
        add(name, props(spec))
    add("city", CITY)
    for name in methods():
        add(name, (k for k, p in inspect.signature(getattr(Stage, name)).parameters.items() if k != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)))
    for title, book in books().items():
        for row in book:
            if row not in out:                  # a row has the fields of its kind, as in alps.snow
                out[row] = out[title]
    return out


def unknown(path):
    """Say so when a path such as town.storeys asks for a field that nothing of that name has."""
    head, *rest = path.removeprefix("s.").split(".")
    if rest and rest[0] in books().get(head, ()):      # through a row, as in town.hill.storeys
        head, *rest = rest
    known = things().get(head)
    if not known or not rest or rest[0] in known or rest[0] in books().get(head, ()):
        return
    word = rest[0]
    near = get_close_matches(word, sorted(known), 3, .6)
    elsewhere = sorted(name for name, fields in things().items() if word in fields and name in (*books(), *methods()))[:3]
    from .schema import Problem
    raise Problem("field", f"No field {word} in {head}. "+("Try "+", ".join(near) if near else "It has "+", ".join(sorted(known)))
                  +(f". {word} is a field of {', '.join(elsewhere)}" if elsewhere else ""))


def ask(question, most=4):
    """The best answers to a question in plain words."""
    from .urban import TOWNS, ROOMS
    from .schema import CITY, TOWN, TOLD, SAID
    from .body import PEOPLE, GRIP, GOALS, kit
    if question=="verb" or question.startswith("verb "):
        from .act import VERBS, PACE, read
        from .schema import DEED, SITES
        if question!="verb":
            notice = {}
            row = read(question[5:],notice=notice)
            return dict(row=row,read_as=notice) if notice else dict(row=row)
        return dict(schema=DEED,sites=SITES,rows=VERBS,pace=PACE,python='s.person(do=["sit on the stool","drink from the cup"])')
    from .body import RIGS, PACES, PADS, UNDER, jointed
    from .schema import RIG, PACE as GAIT, PAD, UNDER as BONED
    from .hair import COATS
    for key,rows,schema in (("rig",RIGS,RIG),("gait",PACES,GAIT),("pad",PADS,PAD),("under",UNDER,BONED)):
        if question==key: return dict(schema=schema,rows=rows,about=jointed.__doc__,python='s.person(rig="dog",do=["walk"])',**(dict(coats=COATS) if key=="rig" else {}))
        if question.startswith(key+" ") and question[len(key)+1:] in rows: return dict(row=rows[question[len(key)+1:]])
    if question in RIGS: return dict(row=RIGS[question],python=f's.person(rig="{question}")')
    if question=="goal":
        from .schema import INTENT
        return dict(schema=INTENT,rows=GOALS,python='s.measured("wave")',json=dict(shape="measured",goal="wave"))
    if question in ("body","studio.body"):
        from .schema import PHYSIQUE
        return dict(helper("studio.body"),schema=PHYSIQUE,rows=PEOPLE,grips=GRIP,goals=list(GOALS),bones=kit().bones)
    dotted = re.fullmatch(r"[\w-]+(\.[\w-]+)+", question.strip())      # a path to a field, not words
    where,_,key = re.sub(r"(?<!\d)\.|\.(?!\d)"," ",question.lower()).partition(" ")
    if where=="room" and not key:
        return dict(python='s.building(style=dict(rooms=["shop","flat"]))',names=list(ROOMS),more="describe room shop")
    if where=="town" and not key:
        return dict(python='s.land("fjord"); s.city(town="harbour")',more="describe town harbour",names=list(TOWNS))
    if where in ("town","city") and (dotted or key not in TOWNS):
        # A field of the town itself, or of the city it stands in.
        if where=="city" and key in SAID: about,value,takes,fields_ = "",SAID[key],CITY[key],{key:SAID[key]}
        elif key in TOLD:
            (about,value),takes = TOLD[key],TOWN["anyOf"][1]["properties"][key]
            fields_ = {"town":{key:value} if key=="like" else {"like":"village",key:value}}
        else: takes = None
        if takes is not None: return dict(field=key,about=about or takes["description"],takes=rang(takes),json=fields_,
                              python="s.city("+", ".join(f"{k}={v!r}" for k,v in fields_.items())+")")
    if where=="town" and key not in TOWNS and not dotted:
        wish = set(re.findall(r"\w+",key))-{"a","the","of","by","on","in","for","with","town"}
        changes = {"wet":dict(wet=True),"rich":dict(wealth=1),"poor":dict(wealth=.18),
                   "dense":dict(density=.94),"neon":dict(neon=.86,technology=.94),"shops":dict(trade=1)}
        fields = {k:v for word,d in changes.items() if word in wish for k,v in d.items()}
        for word in ("rich","poor"):
            for end,k in (("above","above"),("below","wealth")):
                if word+" "+end in key: fields[k] = changes[word]["wealth"]
        def score(name):
            town = TOWNS[name]
            return len(wish & {name,*town,*town.get("reasons",{}),*(word.lower() for word in town.get("trades",[]) if isinstance(word,str))})
        name = max(TOWNS,key=score)
        if fields: return dict(use="town",row={**TOWNS[name],**fields})
        if score(name): key = name
        else:
            # A new word is a new town. A word that is a field, or all but one of a town's, is asked for as a field.
            if any(key in fields for fields in things().values()) or get_close_matches(key, things()["town"], 1, .8):
                unknown("town."+key)
            return dict(use="town",row=dict(reasons={key:[0,0]},trades=[key.upper()]))
    for title,book in books().items():
        label = key if where==title else question
        if label in book and (where==title or title not in ("ware","laid") and "goods" not in book[label]):      # a shop for music is not music
            return {"name":label,"use":{"building":"style","part":"parts","room":"rooms","block":"blocks"}.get(title,title),"row":book[label]}
    from .cast.people import WHO, PATTERN, CLOTH, portrait, person, garment
    from . import hair,haircut,hairwords
    HAIR = haircut.HAIR
    if question in hair.COATS: return dict(use=hair.fur.__doc__,rig=f'coat="{question}" or coat=dict(like="{question}",length=3) on a rig or a segment',row=hair.COATS[question])
    if where=="hair" and not key: return dict(use=hair.__doc__,cuts=list(HAIR)+[k for k in hairwords.CUTS if k not in HAIR],more="describe hair tie, describe hair <any words>")
    if where=="hair" and key in ("tie","ties","fringe","fringes"):
        return dict(tie=dict(rows=haircut.KNOTS,at=haircut.PLACES,over=haircut.OVER,take="all top back front left right sides"),fringe=["blunt","curtain","wispy",dict(like="blunt",level=1.5)],
                    about=haircut.ties.__doc__,example=dict(hair=dict(length=30,tie=dict(like="bun",at="high",take="top",lay="braid"),fringe="curtain")))
    patterns = dict(who=WHO,wear=PATTERN,made=CLOTH,hair=HAIR)
    field = "made" if where=="fabric" else where
    name = key.strip() if key and field in patterns else question.lower().strip()
    from . import sculpture
    from .head import FEEL, MEASURES, kit, phrase
    from .face import WISH,condition
    if where=="wish" and key: return dict(wish=condition(key))
    if name=="wish": return dict(rows=WISH,measures=MEASURES,units="First point minus second along X, Y or Z (0, 1, 2), in spreads. Repeat a point for its position. Multi-PIE 0–67, then back, forehead, crown, helix, lobe, pinna, cheek and cheekbone.",example={"wish":{"jaw":1.6,"custom":[27,8,2,-1]}})
    if name=="feel": return dict(use=phrase.__doc__,feel=FEEL,shapes=list(kit()[3]),example={"feel":{"like":"joy","brows":.4}})
    if where=="feel" or name in FEEL: return {"feel":phrase(key if where=="feel" else name)}
    if name in ("who","clothes","garments"):
        people = ["person"]
        for n in sculpture.names():
            try:
                if portrait(n): people.append(n)
            except (ValueError,KeyError,OSError): continue
        return dict({k:list(v) for k,v in patterns.items()},sculptures=people,example="describe who 45",walk='s.crowd(2, path=[[-4,0],[4,0]], together=2, who="coat")',panel='s.sculpt("dragon",do="fly",wear="cape")')
    if name in patterns.get(field,{}): return {field:patterns[field][name]}
    if field=="wear" and any(x in PATTERN for x in name.replace(","," ").split()): return {"wear":garment(name)}
    if rows:={k:v[name] for k,v in patterns.items() if name in v}: return rows
    if where=="who" and name.isdigit():
        return {"who":person(int(name),0)}
    if (where=="who" and name=="person") or name in sculpture.names():
        if q:=portrait(name): return {"who":q}
    style = {"hair","haircut","hairstyle","ponytail","pigtails","bun","buns","braid","braids","cornrows","dreadlocks",*HAIR}
    if where=="hair" or 1<len(name.split())<9 and style & set(name.split()):
        notice = {}
        row = hairwords.read(name.removeprefix("hair "),notice)
        if where=="hair" or row and not notice: return dict(hair=row,**notice)
    if dotted: unknown(question.strip())
    known = library()
    wanted = {}
    for w in re.findall(r"[a-z0-9][a-z0-9-]*", question.lower()):
        if w in PLAIN:
            continue
        for one in words(w): wanted[one] = 1.
        for other in ALIKE.get(w, ALIKE.get(w.rstrip("s"), "")).split():
            for one in words(other): wanted.setdefault(one, .55)
    every = {w for _, _, text, _ in known for w in text}
    for w in [w for w in wanted if w not in every]:                     # a slip of the pen
        for near in get_close_matches(w, every, 1, .8): wanted.setdefault(near, .7*wanted[w])
    size = sum(len(text) for *_, text, _ in known)/len(known)
    rare = {w: math.log(1+len(known)/(1+sum(w in text for _, _, text, _ in known))) for w in wanted}
    found = []
    for kind, name, text, answer in known:
        score = sum(k*rare[w]*(n := text.count(w))*2.2/(n+1.2*(.4+.6*len(text)/size)) for w, k in wanted.items())
        title = set(words(name))
        score *= 1+.25*sum(k for w, k in wanted.items() if w in title)
        if score > 0:
            found.append((score*(1.15 if kind == "shot" else 1), kind, name, answer))
    found.sort(key=lambda q: -q[0])
    best, per = [], {}
    for score, kind, name, answer in found:
        if score < .35*found[0][0] or len(best) == most:
            break
        if per.get(kind, 0) < 2:
            per[kind] = per.get(kind, 0)+1
            best.append({"where": "python shot" if kind == "shot" else kind, "name": name, **{k: v for k, v in answer.items() if k != "settings"}})
    if not best:
        return {"asked": question, "answers": [], "do": "Nothing here has that name, and nothing needs one. Say what it is made of: take the row that comes nearest and change its fields, or write your own.",
                "nearest": {title: list(book) for title, book in filled().items()}, "more": "./run.sh agent describe town neon gives one row. ./run.sh agent describe s lists what a shot can use."}
    return {"asked": question, "answers": best}


LIKE = {"ground":"floor", "plane":"floor", "cube":"box", "ball":"sphere", "torus":"ring", "disc":"cylinder",
        "waves":"water", "wave":"water", "ocean":"water", "lake":"water", "sea":"water", "grass":"reeds",
        "mountains":"land", "sky":"light", "sun":"light", "fog":"light", "wind":"light",
        "spotlight":"lamp", "point_light":"lamp", "human":"person", "character":"person", "walk":"person",
        "run":"person", "image":"picture", "logo":"picture", "label":"text", "caption":"title", "particles":"swarm"}


def nearest(name):
    from .schema import SHAPES
    choices = [*SHAPES, *methods()]
    if name in choices: return name
    if name in LIKE: return LIKE[name]
    near = get_close_matches(name, choices, 1, .55)
    return near[0] if near else None


@lru_cache(maxsize=256)
def missing(name):
    """What to say when a shot calls something s does not have."""
    near = nearest(name)
    if not near:
        answer = ask(name.replace("_", " "), 6)
        if line := answer.get("python") or answer.get("walk"):
            return f"s has no {name}. Try {line.split('; ')[-1]}"
        if answer.get("use") in methods():
            return f"s has no {name}. Try s.{answer['use']}({answer['name']!r})"
        near = next((q["name"][2:] for q in answer.get("answers",()) if q["name"].startswith("s.") and q["name"][2:] in methods()), "add")
    line = {"run": 's.person(motion="run")', "walk": 's.person(motion="walk")',
            "wind": 's.light(wind=(2,0))', "fog": 's.light(fog=.03)'}.get(name) or recipe(near)["example"]
    return f"s has no {name}. Try {line}"
