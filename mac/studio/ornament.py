"""Small things to wear or to set down: flowers, leaves, bows, clips, pins, feathers and combs, each grown from a row of measures.

A row is one of a few forms. Sizes are in centimetres. Each looks along +z with its foot at 0 and what goes in between the hairs,
a stem, a needle or teeth, below that. +y is up, so tails of a ribbon fall along -y. A new kind is a new row, and a row may be given
where the name goes: {"like":"rose","petals":40,"open":.5}. The first row of a form is what it is when nobody says."""
from hashlib import blake2b
import json

import numpy as np

from ashen_core.scene import Material

from .once import ByteCache
from .sculpt import Figure, norm

# `petals` in one spiral from the heart out, as long as `long` of the flower and as wide as `wide` of that. They leave the heart `rise`
# degrees up and end at `fall`, from the innermost to the outermost. `wrap` lays them round the heart, `cup` bends their sides up,
# `ruffle` waves the rim, `notch` cuts the tip and `tip` says how pointed they are. `heart` is what stands in the middle.
KINDS = dict(
    flower=dict(
        lily=dict(size=8, petals=6, wide=.40, rise=[62,58], fall=[-30,-38], cup=.24, ruffle=.05, tip=.62, heart="stamens", ring=True,
                  colors=["#f1f3ec","#b9cf7c","#c9812b"]),
        daisy=dict(size=5.5, petals=26, wide=.19, rise=[24,16], fall=[2,-8], cup=.10, ruffle=.015, tip=.16, heart="disc", ring=True,
                  colors=["#fbfbf6","#eef0dc","#eeb01c"]),
        rose=dict(size=6, petals=26, wide=1.05, rise=[96,38], fall=[84,-34], cup=.05, ruffle=.05, tip=.10, wrap=1, heart="bud",
                  colors=["#b4122c","#7c0a1c","#5a0614"]),
        blossom=dict(size=3.6, petals=5, wide=.92, rise=[30,26], fall=[4,0], cup=.13, ruffle=.05, tip=.12, notch=.13, heart="stamens", ring=True,
                  colors=["#f8d3dd","#d9668c","#e9c46a"]),
        frangipani=dict(size=6.5, petals=5, wide=.62, rise=[48,44], fall=[-4,-8], cup=.10, ruffle=.02, tip=.22, turn=24, heart="none", ring=True,
                  colors=["#fdfaf0","#f2b821","#f2b821"]),
        hibiscus=dict(size=10, petals=5, wide=.86, rise=[52,46], fall=[-6,-16], cup=.05, ruffle=.09, tip=.12, turn=10, heart="column", ring=True,
                  colors=["#d8273c","#6d0a20","#f4c542"]),
        poppy=dict(size=7, petals=6, wide=1.02, rise=[60,48], fall=[22,-2], cup=.10, ruffle=.07, tip=.06, wrap=.35, heart="stamens", ring=True,
                  colors=["#dd3a18","#2a0d10","#1e1a22"])),
    sprig=dict(
        leaves=dict(size=9, petals=9, wide=.36, colors=["#3f6b2c","#8fae62","#5c4a2c"]),
        olive=dict(size=10, petals=14, wide=.20, colors=["#6f8560","#b7c4a2","#5b4b33"])),
    bow=dict(
        ribbon=dict(size=11, wide=2.6, tails=12, colors=["#a51d35"])),
    clip=dict(
        bar=dict(size=6.5, wide=1.1, beads=7, colors=["#c9a15a","#f3ece0"]),
        slide=dict(size=5.5, wide=.55, beads=0, colors=["#d9dce0","#f3ece0"])),
    pin=dict(
        pearl=dict(size=1.1, long=5, colors=["#f3ece0","#c9a15a"])),
    feather=dict(
        plume=dict(size=15, wide=.17, colors=["#f0ede4","#cfc7b4","#e9e2d0"])),
    comb=dict(
        tortoise=dict(size=8, long=3.6, beads=9, colors=["#5b2f17","#f3ece0"])))
FIELDS = dict(flower={"petals","wide","rise","fall","cup","ruffle","tip","wrap","notch","turn","heart","ring","open","stem"},
             sprig={"petals","wide","open"}, bow={"wide","tails"}, clip={"wide","beads"}, pin={"long"}, feather={"wide"}, comb={"long","beads"})
SHARED = {"like","size","colors"}
HEARTS = "stamens","disc","bud","column","none"
MATTE, SILK, METAL, PEARL, WAXY = (.62,0,0), (.34,0,0), (.24,1,0), (.16,0,0), (.42,0,0)
GREEN = np.array([.085,.20,.035])


def smooth(a, b, x):
    x = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1)
    return x*x*(3-2*x)


def row(form, kind=None):
    """The whole row of one kind of a form: its name, or fields that change one."""
    said = {"like":kind} if isinstance(kind, str) else dict(kind or {})
    like = said.setdefault("like", next(iter(KINDS[form])))
    if like not in KINDS[form]: raise ValueError(f"No {form} called {like}. Choose "+", ".join(KINDS[form]))
    if wrong := sorted(said.keys()-SHARED-FIELDS[form]): raise ValueError(f"A {form} has no {wrong[0]}. It has "+", ".join(sorted(FIELDS[form]|SHARED)))
    if len(said.get("colors", ())) > paints(form): raise ValueError(f"A {form} has {paints(form)} colour{'s'*(paints(form) > 1)}")
    return {**KINDS[form][like], **said, "form":form}


class Work:
    """The parts of one thing as they are made, in centimetres."""
    def __init__(self, seed):
        self.dice, self.parts, self.count = np.random.default_rng(seed), [], 0

    def put(self, p, n, color, finish, corners):
        look = np.empty((len(p), 6), "f4")
        look[:, :3], look[:, 3:] = np.maximum(color, 0), finish
        self.parts.append((p, n, look, corners+self.count))
        self.count += len(p)

    def sheet(self, P, front, back, finish, thick):
        """A thin leaf with two sides from a grid of places, thinner towards its rim, where they meet."""
        h, w = P.shape[:2]
        n = norm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
        u, v = np.linspace(-1, 1, h)[:, None], np.linspace(-1, 1, w)[None]
        off = .5*thick*np.clip(1-np.maximum(abs(u), abs(v))**6, .02, 1)[..., None]
        i = np.arange(h*w).reshape(h, w)
        t = np.stack((i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:], i[:-1, 1:]), -1).reshape(-1, 3)
        self.put(np.concatenate((P+n*off, P-n*off)).reshape(-1, 3), np.concatenate((n, -n)).reshape(-1, 3),
                 np.concatenate([np.broadcast_to(c, P.shape) for c in (front, back)]).reshape(-1, 3), finish, np.concatenate((t, t[:, ::-1]+h*w)))

    def stick(self, line, r, color, finish, sides=8, flat=1., up=None):
        """A round stalk along a line, with a radius and a colour for every place on it. `flat` presses it, and `up` says which way."""
        line = np.asarray(line, float)
        r = np.broadcast_to(np.asarray(r, float), len(line))
        way = norm(np.gradient(line, axis=0))
        a = norm(np.cross(way, [.31,.2,.93] if up is None else up))
        b = np.cross(way, a)
        u = np.arange(sides)*2*np.pi/sides
        ring = np.cos(u)[None, :, None]*a[:, None]+flat*np.sin(u)[None, :, None]*b[:, None]
        n = norm(np.cos(u)[None, :, None]*a[:, None]*flat+np.sin(u)[None, :, None]*b[:, None])
        slope = np.gradient(r)/np.maximum(np.linalg.norm(np.gradient(line, axis=0), axis=1), 1e-9)
        n = norm(n-way[:, None]*slope[:, None, None])
        i = np.arange(len(line)*sides).reshape(-1, sides)
        j = np.roll(i, -1, 1)
        t = np.stack((i[:-1], i[1:], j[:-1], j[:-1], i[1:], j[1:]), -1).reshape(-1, 3)
        self.put((line[:, None]+ring*r[:, None, None]).reshape(-1, 3), n.reshape(-1, 3), np.repeat(np.broadcast_to(color, (len(line), 3)), sides, 0), finish, t)

    def ball(self, at, r, color, finish, steps=14, tall=1.):
        a = np.linspace(-np.pi/2, np.pi/2, steps)
        line = np.asarray(at, float)+np.outer(np.sin(a)*r*tall, [0,0,1])
        self.stick(line, r*np.maximum(np.cos(a), 1e-3), color, finish, 2*steps-6 if steps > 6 else 7)

    def figure(self):
        p, n, look, t = (np.concatenate(q) for q in zip(*self.parts))
        side = (np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]])*n[t[:, 0]]).sum(1) < 0
        t[side] = t[side][:, ::-1]
        out = Figure(p*.01, n, look, t.astype("u4").ravel())
        for a in (out.positions, out.normals, out.surface, out.corners): a.setflags(write=False)
        return out


def paints(form):
    """How many colours a form has."""
    return len(next(iter(KINDS[form].values()))["colors"])


def example(form, kind=None):
    """A row of one's own, as it is written in a shot."""
    kind = kind or next(iter(KINDS[form]))
    return json.dumps({"like":kind, "size":KINDS[form][kind]["size"], "colors":["#d04a70"]}, separators=(",", ":"))


def colors(q):
    """The colours of a row as light. Those that nobody gave are the ones of its kind, and `color` takes the place of the first."""
    given = [*([q["color"]] if q.get("color") else []), *q["colors"][bool(q.get("color")):]]
    return [np.array(Material(c).linear_rgb()) for c in given+KINDS[q["form"]][q["like"]]["colors"][len(given):]]


def petal(w, q, long, wide, rise, fall, az, foot, high, tint, throat, wrap):
    """One petal. It leaves the heart at `foot` from the middle, `rise` degrees up, and bends on its way to `fall`."""
    nu, nv, dice = 26, 9 if wide < .3*long else 17, w.dice
    u, v = 1-np.linspace(1, 0, nu)[:, None]**2, np.linspace(-1, 1, nv)[None]      # closer together where the tip is round
    a = np.radians(rise+(fall-rise)*u[:, 0]**1.3)
    step = np.diff(u[:, 0])*long
    x = np.r_[0, np.cumsum(.5*(np.cos(a[1:])+np.cos(a[:-1]))*step)][:, None]
    z = np.r_[0, np.cumsum(.5*(np.sin(a[1:])+np.sin(a[:-1]))*step)][:, None]
    # A blunt petal is widest near its end, a pointed one before the middle.
    blunt = 1-q["tip"]
    shape = (u+.03)**(.42+.5*blunt)*np.maximum(1-u**(2+4.5*blunt), 0)**(.85-.38*blunt)
    half = .5*wide*np.maximum(shape/shape.max(), .10*(1-u)+.004)
    if q.get("notch"): x, z = x+0*v, z+0*v
    side = v*half
    if q.get("notch"):
        back = q["notch"]*long*np.exp(-(v/.30)**2)*u**7
        x, z = x-back*np.cos(a)[:, None], z-back*np.sin(a)[:, None]
    phase = dice.uniform(0, 6.3, 3)
    rim = abs(v)**1.6
    lift = q["cup"]*wide*v*v*(half/(.5*wide))*(1-.45*u)-.02*wide*np.exp(-(v/.14)**2)*(1-.6*u)
    lift = lift+q["ruffle"]*wide*smooth(.15, .9, u)*rim*shape/shape.max()*np.sin(5.2*np.pi*u*(1+.1*phase[0])+phase[0]+1.6*np.tanh(3*v))+.4*q["ruffle"]*wide*smooth(.7, 1, u)*np.sin(4*v*half/half.max()+phase[1])
    lift = lift+dice.normal(0, .06)*u*side+(.25*wide*np.sin(np.radians(q.get("turn", 0)))*v*(1-.3*u))
    up = -np.sin(a)[:, None], np.cos(a)[:, None]                        # out of the petal's face
    r, h = foot+x+lift*up[0], high+z+lift*up[1]
    flat = np.stack((r+0*v, side+0*r, h+0*v), -1)
    if wrap:
        bend = side/np.maximum(foot+.55*x+.12*long, .15*long)
        round_ = np.stack((r*np.cos(bend), r*np.sin(bend), h+0*v), -1)
        flat = flat*(1-wrap)+round_*wrap
    c, s = np.cos(az), np.sin(az)
    P = flat @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    deep = np.clip(1.1*np.exp(-(u/.24)**2)+.35*np.exp(-(v/.16)**2)*(1-u)**1.4, 0, 1)[..., None]
    vein = .13*np.cos(v*np.pi*(4 if nv > 9 else 2)*(1.25-.35*u))**6*(1-.55*u)
    color = (tint*(1-deep)+throat*deep)*(1-vein[..., None])*(1-.10*rim*smooth(.1, .5, 1-u))[..., None]*dice.uniform(.93, 1.04)
    w.sheet(P, color*(1-.25*np.exp(-(u/.12)**2))[..., None], .86*color+.03*tint, MATTE, max(.012*wide, .012))


def flower(w, q):
    tint, throat, last = colors(q)
    R, opened, dice = .5*q["size"], q.get("open", 1.), w.dice
    many = int(q["petals"])
    rise, fall = q["rise"], q["fall"]
    for i in range(many):
        t = (i+.5)/many if not q.get("ring") else 1.
        az = (2*np.pi*i/many*(1 if not q.get("ring") or many < 8 else 1)+np.radians(dice.normal(0, 3))) if q.get("ring") else i*np.radians(137.508)+dice.normal(0, .08)
        shut = 1-opened
        up = rise[0]+(rise[1]-rise[0])*t**1.2
        down = fall[0]+(fall[1]-fall[0])*t**1.2
        up, down = up+(84-up)*.85*shut, down+(80-down)*.9*shut
        long = R*(1 if q.get("ring") else .62+.42*t)*dice.uniform(.95, 1.05)*(1.12 if q.get("ring") else 1)
        inner = i % 2 if q.get("ring") and many < 8 and many % 2 == 0 else (i % 3)/3
        foot = R*(.05 if q.get("ring") else .03+.26*t)+(.17*R if q.get("heart") == "disc" else 0)
        petal(w, q, long, q["wide"]*long*(.94 if inner == 0 and many == 6 else 1)*dice.uniform(.95, 1.05), up+dice.normal(0, 3), down+dice.normal(0, 5),
              az, foot, R*(.05+.05*inner if q.get("ring") else .10*(1-t)), tint, throat, q.get("wrap", 0))
    heart = q.get("heart")
    if heart == "disc":
        count = 170
        i = np.arange(count)
        r, a = .24*R*np.sqrt((i+.5)/count), i*np.radians(137.508)
        w.ball([0,0,.06*R], .25*R, .55*last, MATTE, 9, .32)
        for x, y, k in zip(r*np.cos(a), r*np.sin(a), r/(.24*R)):
            z = .06*R+.085*R*np.sqrt(max(1-.8*k*k, .1))
            w.ball([x,y,z], .021*R*(.75+.45*k), last*(.72+.4*k)*dice.uniform(.9, 1.1), MATTE, 4, 1.6)
    if heart in ("stamens", "column"):
        z = np.linspace(0, 1, 9)[:, None]
        tall = .62*R if heart == "stamens" else 1.05*R
        lean = np.array([.10*R, .04*R, 0]) if heart == "column" else np.zeros(3)
        core = np.array([0,0,1.])*tall*z+lean*z*z
        w.stick(core, R*(.030*(1-.5*z[:, 0])+.014+.012*smooth(.9, 1, z[:, 0])), throat*.6+tint*.4, WAXY)
        w.ball(core[-1], .034*R, throat*.7+.3*last, MATTE, 6)
        for k in range({5:14}.get(many, 6) if heart == "stamens" else 34):
            a = k*np.radians(137.508) if heart == "column" or many != 6 else np.radians(60*k+30+dice.normal(0, 8))
            out = np.array([np.cos(a), np.sin(a), 0])
            if heart == "column":
                u = .45+.5*k/34
                foot_, tip = np.array([0,0,1])*tall*u+lean*u*u, np.array([0,0,1])*tall*(u+.05)+lean*u*u+out*.10*R
            else: foot_, tip = out*.03*R, out*R*dice.uniform(.22, .36)+[0,0,R*dice.uniform(.42, .60)*(1.1-.35*(many == 5))]
            line = foot_*(1-z)+tip*z+out*.05*R*np.sin(np.pi*z)
            w.stick(line, .0075*R, .5*tint+.5*throat if heart == "stamens" else tint, WAXY, 5)
            d, y = norm(np.array([-np.sin(a), np.cos(a), dice.normal(0, .4)])), np.linspace(-1, 1, 6)
            w.stick(tip+np.outer(y*(.07 if many == 6 and heart == "stamens" else .022)*R, d), .024*R*np.sqrt(np.clip(1-y*y, .03, 1)), last*dice.uniform(.85, 1.1), MATTE, 6)
    if heart == "bud":
        z = np.linspace(0, 1, 10)
        w.stick(np.outer(z*.42*R, [0,0,1]), R*.10*np.sqrt(np.clip(1-z**3, .01, 1)), last, MATTE, 10)
    stem = q.get("stem", 1.2)
    z = np.linspace(0, 1, 12)
    w.stick(np.outer(-stem*z+.05*R*(1-z), [0,0,1])+np.outer(.03*stem*np.sin(2.2*z), [1,.4,0]), np.maximum(.09*R*np.exp(-(z*stem/(.16*R))**2), .028*R)+.004, GREEN, WAXY, 9)
    for k in range(5 if q["form"] == "flower" else 0):                  # the small green leaves that held the bud
        a = np.radians(72*k+20)
        blade(w, np.zeros(3), np.array([np.cos(a), np.sin(a), .25]), [0,0,1], .42*R, .14*R, GREEN*1.2, GREEN*1.6, -.25)


def blade(w, foot, way, out, long, wide, color, vein, bend):
    """A leaf from its foot along a way, folded a little along its rib, with veins that run from it to the rim."""
    way, out = norm(np.asarray(way, float)), np.asarray(out, float)
    out = norm(out-way*(out @ way))
    side = np.cross(way, out)
    u, v = np.linspace(0, 1, 15)[:, None], np.linspace(-1, 1, 9)[None]
    half = .5*wide*np.maximum((u+.02)**.62*(1-u**1.7)**.95/.62, .05*(1-u)+.01)
    lift = .16*half*v*v*2+bend*long*u*u+.05*wide*np.sin(7*u+3*v+w.dice.uniform(0, 6))*u
    P = foot+way*(u[..., None]*long)+side*(v*half)[..., None]+out*(lift+0*v)[..., None]
    rib = np.exp(-(v/.09)**2)*.9+.30*np.clip(np.cos(2*np.pi*(6.5*u-1.6*abs(v))), 0, 1)**10*(1-.5*abs(v))
    c = color*(1-rib[..., None])+vein*rib[..., None]
    w.sheet(P, c*w.dice.uniform(.85, 1.12), .7*c+.3*vein, WAXY, max(.02*wide, .012))


def sprig(w, q):
    leaf, vein, wood = colors(q)
    L, many = q["size"], int(q["petals"])
    y = np.linspace(-.5, .5, 26)
    line = np.stack((.045*L*np.sin(4.2*y+.4), L*y, .10+.02*L+L*L*(.25-y*y)/22), 1)
    w.stick(line, .010*L*(1.25-.9*(y+.5)), wood*.5+leaf*.5*(y[:, None]+.5), WAXY, 7)
    long = L*(.44 if many < 12 else .36)
    for k in range(many):
        at = -.42+.90*k/max(1, many-1)
        i = np.interp(at, y, np.arange(26))
        foot = np.array([np.interp(i, np.arange(26), c) for c in line.T])
        last = k == many-1
        s = 0 if last else (-1)**k
        turn = np.radians(w.dice.normal(46, 7)-14*(at+.5))
        way = [s*np.sin(turn), np.cos(turn) if s else 1, w.dice.uniform(.08, .34)*q.get("open", 1)]
        size = long*(.72+.45*np.sin(np.pi*(.25+.6*(at+.5))))*w.dice.uniform(.9, 1.08)*(.8 if last else 1)
        blade(w, foot, way, [0,0,1], size, q["wide"]*size, leaf, vein, -.16)


def ribbon(w, line, across, wide, color, finish, folds=0., ends=0.):
    """A strip of cloth along a line. It is gathered where it is narrow, and `ends` cuts its end to a swallowtail."""
    line, across = np.asarray(line, float), np.asarray(across, float)
    n = len(line)
    way = norm(np.gradient(line, axis=0))
    across = norm(across-way*(across*way).sum(1, keepdims=True))
    out = np.cross(way, across)
    v = np.linspace(-1, 1, 15)
    wide = np.broadcast_to(wide, n)
    full = wide.max()
    crease = folds*(1-.75*wide/full)[:, None]*np.sin(3*np.pi*v+.6)[None]+.35*folds*np.sin(1.7*np.pi*v+1.5*np.linspace(0, 2.6, n)[:, None])
    P = line[:, None]+across[:, None]*(v[None, :, None]*.5*wide[:, None, None])+out[:, None]*crease[..., None]
    if ends: P += way[:, None]*(ends*full*(abs(v)[None]-1)*smooth(.75, 1, np.linspace(0, 1, n))[:, None])[..., None]
    hem = 1-.22*(abs(v) > .86)[None, :, None]
    w.sheet(P, color*hem+0*P, color*hem*.86+0*P, finish, .045)


def bow(w, q):
    cloth, *_ = colors(q)
    L, wide = .5*q["size"], q["wide"]
    t = np.linspace(0, 1, 34)
    for s in (1, -1):
        a = 2*np.pi*(t*.96+.02)
        # Out in front and back behind, a loop that hangs a little with its own weight.
        x = s*(.30+(L-.30)*np.sin(.5*a)**.8)
        z = .55+.30*wide*np.sin(a)*(1+.1*s)+.10*L*np.sin(.5*a)
        y = -.13*L*np.sin(.5*a)**2+.10*s*np.sin(a)
        slim = wide*(.34+.66*smooth(0, .42, np.sin(.5*a)))
        ribbon(w, np.stack((x, y, z), 1), np.tile([.10*s,1,.05], (34, 1)), slim, cloth, SILK, .11*wide)
        T = q["tails"]*(1 if s > 0 else .86)
        if T <= 0: continue
        x = s*(.18+.19*T*t**1.2)+.05*T*np.sin(5.5*t+s)*t
        ribbon(w, np.stack((x, -T*t, .42+.10*wide*(1+np.sin(7*t+1.4*s))*t), 1), np.tile([1,.12*s,.25*s], (34, 1)),
               wide*(.36+.64*smooth(0, .35, t)), cloth*.93, SILK, .07*wide, .42)
    a = np.linspace(0, 2*np.pi, 26)
    ribbon(w, np.stack((0*a, .27*wide*np.cos(a), .60+.23*wide*np.sin(a)), 1), np.tile([1.,0,0], (26, 1)), .52*wide*(1-.12*abs(np.cos(a))), cloth*.97, SILK, .06*wide)


def bar(w, L, wide, thick, color, finish, bend, high=0.):
    """A plate with round ends and soft edges that follows the round of a head."""
    x = np.linspace(-1, 1, 60)
    v = np.linspace(-1, 1, 13)
    ends = np.sqrt(np.clip(1-np.maximum((abs(x)-1)*L/wide+1, 0)**2, .0009, 1))
    X, V = .5*L*x[:, None], .5*wide*v[None]*ends[:, None]
    z = high-X*X/(2*bend)
    top = z+thick*(1-.55*abs(v[None])**4)*np.minimum(1, 3*ends)[:, None]
    for h, up in ((top, 1), (z+0*V, -1)):
        P = np.stack((X+0*V, V, h+0*V), -1)
        n = up*norm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
        i = np.arange(60*13).reshape(60, 13)
        t = np.stack((i[:-1, :-1], i[1:, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:], i[:-1, 1:]), -1).reshape(-1, 3)
        w.put(P.reshape(-1, 3), n.reshape(-1, 3), np.broadcast_to(color, (780, 3)), finish, t)
    for s in (0, -1):                                                 # the edge all round
        P = np.stack((np.stack((X[:, 0], V[:, s], top[:, s]), 1), np.stack((X[:, 0], V[:, s], z[:, 0]), 1)), 1)
        i = np.arange(120).reshape(60, 2)
        t = np.stack((i[:-1, 0], i[1:, 0], i[:-1, 1], i[1:, 0], i[1:, 1], i[:-1, 1]), -1).reshape(-1, 3)
        w.put(P.reshape(-1, 3), np.tile([0,1. if s else -1.,0], (120, 1)), np.broadcast_to(color, (120, 3)), finish, t)


def clip(w, q):
    metal, bead = colors(q)
    L, wide, many = q["size"], q["wide"], int(q["beads"])
    rise = L*L/76                                                     # so that its ends lie on what its middle arches over
    bar(w, L, wide, .14, metal, METAL, 9.5, rise)
    bar(w, .92*L, .4*wide, .07, metal*.7, METAL, 9., -.15)            # the pin below, between the hairs
    r = min(.42*wide, .40*L/max(many, 1))
    for x in np.linspace(-1, 1, many)*(.5*L-1.15*r) if many > 1 else [0]*many:
        k = r*(1-.22*abs(x)/(.5*L))
        z = rise-x*x/19
        w.ball([x,0,z+.12+.72*k], k, bead, PEARL)
        a = np.linspace(0, 2*np.pi, 22)
        w.stick(np.stack((x+.86*k*np.cos(a), .86*k*np.sin(a), 0*a+z+.17), 1), .05*wide, metal, METAL, 6)


def pin(w, q):
    bead, metal = colors(q)
    r = .5*q["size"]
    w.ball([0,0,.72*r], r, bead, PEARL, 20)
    a = np.linspace(0, 2*np.pi, 22)
    w.stick(np.stack((.52*r*np.cos(a), .52*r*np.sin(a), 0*a-.06*r), 1), .10*r, metal, METAL, 7)
    z = np.linspace(0, 1, 9)
    w.stick(np.outer(-q["long"]*z, [0,0,1]), .06*(1-.75*smooth(.8, 1, z)), metal, METAL, 7)


def feather(w, q):
    vane, dark, quill = colors(q)
    L, many = q["size"], 120
    t = np.linspace(0, 1, 40)
    line = np.stack((.10*L*np.sin(1.5*t)*t, L*(t-.10)*np.cos(.35*t), .25+L*(.34*t-.13*t*t)), 1)
    w.stick(line, L*(.0085*(1-t)+.0012), quill, WAXY, 7, up=[1,0,0])
    way = norm(np.gradient(line, axis=0))
    out = norm(np.cross([1,0,0], way))
    side = np.cross(way, out)
    look = lambda f, u: np.array([np.interp(u, t, c) for c in f.T])
    v = np.linspace(0, 1, 9)
    for s in (1, -1):
        split = np.sort(w.dice.uniform(.25, .95, 4))                    # where the vane has come apart
        shift = 0.
        for k in range(many):
            u = .13+.87*k/(many-1)
            if len(split) and u > split[0]: split, shift = split[1:], shift+w.dice.uniform(-.05, .05)
            down = smooth(.30, .13, u)                                  # loose down near the root
            half = L*q["wide"]*.5*(1.2 if s > 0 else .85)*np.sin(np.pi*min(1, (u-.13)/.87*.93+.10))**.62*(1-.45*smooth(.86, 1, u))
            half *= w.dice.uniform(.96, 1.02)*(1+.25*down*w.dice.uniform(-1, 1))
            lean = 1.05-.25*down+shift+.35*smooth(.85, 1, u)
            a, b, c = look(line, u), look(side, u)*s, look(way, u)
            c, n = norm(c), look(out, u)
            d = (np.outer(np.sin(lean*(1-.25*v)), b)+np.outer(np.cos(lean*(1-.25*v)), c))
            q_ = a+np.cumsum(d, 0)*half/len(v)*1.5+np.outer(-.16*half*v*v+down*.12*half*np.sin(4*v+k), n)
            wide = L/many*.87*(1.25-.35*v)*(1-.6*down)
            band = .5+.5*np.sin(u*9+1)
            tone = vane*(1-.5*v[:, None]**3*(band > .7))+dark*.5*v[:, None]**3*(band > .7)
            e = np.cross(norm(np.gradient(q_, axis=0)), n)
            P = np.stack((q_-e*wide[:, None]*.6, q_, q_+e*wide[:, None]*.6), 1)
            tone = tone*w.dice.uniform(.88, 1.05)
            w.sheet(P, tone[:, None]*np.array([.86, 1, .86])[None, :, None], .9*tone[:, None]+0*P, MATTE, .012)


def comb(w, q):
    horn, bead = colors(q)
    L, many = q["size"], int(q["beads"])
    x = np.linspace(-1, 1, 44)
    line = np.stack((.5*L*x, .9*(1-x*x)+.25, .15+(L*L/4-(.5*L*x)**2)/19), 1)
    for y, r in ((0, .16), (.55, .10), (1.0, .20)):                     # a pierced band of three rails
        w.stick(line*[1,0,1]+np.outer(y*(.35+.65*(1-x*x)), [0,1,.45]), r*(1-.35*x**6), horn, PEARL, 10)
    for k in np.linspace(-.92, .92, 23):
        f = .35+.65*(1-k*k)
        a = np.array([.5*L*k, 0, .15+(L*L/4-(.5*L*k)**2)/19])
        w.stick(a+np.outer(np.linspace(0, f, 6), [0,1,.45])+np.outer(.12*np.sin(np.linspace(0, np.pi, 6)), [1,0,0]), .05, horn, PEARL, 6)
    for k in np.linspace(-.93, .93, 15):                                # the teeth lie along the head, under the hair
        a = np.array([.5*L*k, 0, .15+(L*L/4-(.5*L*k)**2)/19])
        z = np.linspace(0, 1, 13)
        w.stick(a+np.outer(z*q["long"], [0,-.93,-.24])-np.outer(1.1*smooth(0, .3, z), [0,0,1]), .085*(1-.8*z), horn, PEARL, 7)
    for k in np.linspace(-.86, .86, many) if many > 1 else [0]*many:
        f = .35+.65*(1-k*k)
        w.ball(np.array([.5*L*k, 0, .15+(L*L/4-(.5*L*k)**2)/19])+np.array([0,1,.45])*f+[0,.1,.16], .24*(1-.3*k*k), bead, PEARL)


MAKE = dict(flower=flower, sprig=sprig, bow=bow, clip=clip, pin=pin, feather=feather, comb=comb)
made = ByteCache(64 << 20)


def ornament(form, kind=None, color=None, seed=0):
    """A form as a mesh in metres, of a named kind or a row. Said twice it is one mesh."""
    key = form, json.dumps(kind, sort_keys=True), color, int(seed)
    if (mesh := made.get(key)) is None:
        w = Work(key[-1])
        MAKE[form](w, {**row(form, kind), "color":color})
        mesh = w.figure()
        mesh.variety = blake2b(repr(key).encode(), digest_size=9).hexdigest()       # for whoever takes it elsewhere: another colour is another thing
        mesh = made.put(key, mesh)
    return mesh
