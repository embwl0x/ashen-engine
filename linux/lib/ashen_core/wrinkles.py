"""Fine folds a sculpted face takes on with its expression: across the forehead, between the brows, at and under the eyes
and from the nose past the mouth. Only a sculpture that asks with `wrinkles` has them, and they are shading alone: no point,
colour or material changes. Where they run comes from the places of the face, so nothing is prepared by hand. How deep each
is follows how much the skin there has drawn together since rest, so a mouth, brows, lids or a shape all count.

Lines lie on the body at rest, as pores do. The skin shader gets them as short straight pieces in millimetres with the depth at
both ends, under zero for a furrow and over it for the roll of skin beside one."""
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from studio import human
from studio.bones import bent
from studio.shapes import Formed

PIECES, LINES = 128, 24                  # as linux/core.glsl has room for
STEP = .65                               # cm, the longest piece, so it does not cut under the curve of a face
APART = 9.04                             # cm from one outer corner of the eyes to the other on the usual head
# What draws each kind of line: none below the first share by which the skin has shortened, all of it from the second.
FOREHEAD, BETWEEN, CHEEK, LIDS = (.012, .11), (.012, .05), (.015, .14), (.08, .6)
KINDS = "forehead", "between", "fold", "eye", "under"


def ease(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def path(points, taper):
    """A smooth curve through points (x, z) seen from the front, in steps of at most STEP, and its taper along it."""
    q = np.asarray(points, float)
    q = np.concatenate((2*q[:1]-q[1:2], q, 2*q[-1:]-q[-2:-1]))
    out, at = [q[1:2]], [np.zeros(1)]
    for k in range(1, len(q)-2):
        a, b, c, d = q[k-1:k+3]
        t = np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(c-b)/STEP))+1))[1:, None]
        out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
        at.append(k-1+t[:, 0])
    at = np.concatenate(at)
    return np.concatenate(out), np.interp(at, np.linspace(0, len(points)-1, len(taper)), taper)


def lines(spot, u):
    """Every line as (kind, side or 0, points (x, z), taper, depth in mm, width in mm), from places of a face in centimetres. A
    furrow has a depth under zero. `u` is the size of the head against the usual one and the side is 1 for the person's left.
    No face creases quite alike on its two sides, nor quite like another, so each line lies a little aside and is a little
    deeper or fainter by numbers that come from the places of this face and stay with it."""
    own = np.random.default_rng(list(sha256(np.round([spot[k] for k in sorted(spot)], 1).tobytes()).digest()))

    def aside():
        """A small shift of a line and how much deeper than usual it is."""
        return own.uniform(-.13, .13, 2)*u, own.uniform(.8, 1.18)

    out = []
    peak, brow = spot["left brow peak"], spot["left brow inner"]
    for k, (high, deep) in enumerate(((1.2, .40), (2.15, .46), (3.1, .33))):
        x = np.linspace(-5., 5., 17)*u
        v = x/u
        up, turn, lean, much = own.uniform(-1, 1, 4)
        z = (peak[2]+spot["right brow peak"][2])/2+u*(high+.2*up-.022*(np.abs(v)-2.4)**2+.13*np.sin(1.55*v+2.1*k+1.5*turn)+.05*np.sin(3.9*v+k+3*lean))
        taper = ease(5.1, 2.3, np.abs(v+.5*turn))*ease(5.1, 4.2, np.abs(v))*(.72+.28*np.cos(2.2*v+1.7*k+2*turn))*(1+.25*lean*v/5)
        out.append(("forehead", 0, np.stack((x, z), 1), taper, deep*(1+.16*much), 1.7))
    for side, name in ((1, "left"), (-1, "right")):
        def place(label, dx=0., dz=0.):
            p = spot[f"{name} {label}"]
            return p[0]+side*dx*u, p[2]+dz*u
        brow = spot[f"{name} brow inner"]
        mid = (spot["left brow inner"][0]+spot["right brow inner"][0])/2
        low = brow[2]+u*(-.55 if side > 0 else -.45)
        shift, much = aside()
        out.append(("between", side, path([(mid+side*.42*u, low), (mid+side*.55*u, low+.9*u), (mid+side*.72*u, low+(1.85 if side > 0 else 1.5)*u)],
                                          (.35, 1, 0)), .46*much, 1.7, shift))
        # at the outer corner, three short soft rays of uneven length
        shift, much = aside()
        for (dx, dz), (mx, mz), (ex, ez), deep in (((.62, .22), (.95, .40), (1.32, .58), .20), ((.55, -.08), (1.10, -.14), (1.62, -.12), .27),
                                                   ((.55, -.40), (.80, -.62), (1.08, -.90), .17)):
            start, long = np.array(place("eye outer", dx, dz)), own.uniform(.75, 1.2)
            points = [start, start+long*(place("eye outer", mx, mz)-start), start+long*(place("eye outer", ex, ez)-start)]
            out.append(("eye", side, path(points, (.35, 1, 0)), deep*much*own.uniform(.8, 1.2), 1.1, shift))
        low = spot[f"{name} eye bottom"][2]
        inner, outer = spot[f"{name} eye inner"][0], spot[f"{name} eye outer"][0]
        under = [(inner+(outer-inner)*t+side*.12*u, low-u*(.42+.34*4*t*(1-t))) for t in (.08, .35, .65, 1.02)]
        shift, much = aside()
        out.append(("under", side, path(under, (0, 1, 1, 0)), .24*much, .9, shift))
        nose, mouth = spot[f"{name} nose side"], spot[f"{name} mouth corner"]
        fold = [(nose[0]+side*.25*u, nose[2]+.3*u), (nose[0]+side*.72*u, nose[2]-.3*u), (mouth[0]+side*.42*u, mouth[2]+1.2*u),
                (mouth[0]+side*.78*u, mouth[2]+.35*u), (mouth[0]+side*.9*u, mouth[2]-.5*u)]
        shift, much = aside()
        out.append(("fold", side, path(fold, (0, .8, 1, .6, 0)), -.6*much, 1.9, shift))
        # the cheek rolls up over it
        out.append(("fold", side, path([(x+side*.55*u, z+.22*u) for x, z in fold[:4]], (0, 1, .8, 0)), .45*much, 4.2, shift))
    for k, line in enumerate(out):
        if line[1]:
            kind, side, (q, taper), deep, width, shift = line
            out[k] = kind, side, q+shift*np.linspace(.4, 1, len(q))[:, None], taper, deep, width
    return [(kind, side, q, taper, (deep if kind == "fold" else -deep)*u, width*u) for kind, side, q, taper, deep, width in out]


def laid(sculpture):
    """The lines of a sculpture on its own skin at rest, and the few points that show how its skin is drawn. Worked out once."""
    if "folded" in sculpture.__dict__:
        return sculpture.folded
    from studio import sculpture as S
    doc = sculpture.doc
    name = S.person(doc)
    base = sculpture.meshes[name]
    spots = S.places(doc, sculpture.made, human.settled({**human.MEASURES, **doc.get("measures", {})}))
    if sculpture.push:
        spots = {k: sculpture.push(np.asarray([v]))[0] for k, v in spots.items()}
    u = abs(spots["left eye outer"][0]-spots["right eye outer"][0])/APART
    lift = np.array([0., 0., sculpture.lift])
    raw = base.raw
    # the front of the head, found by where a point is as seen from the front
    near = np.flatnonzero((raw[:, 2] > spots["left mouth corner"][2]-4*u) & (raw[:, 2] < spots["forehead"][2]+4*u) & (np.abs(raw[:, 0]) < 8*u) &
                          (raw[:, 1] < spots["left eye outer"][1]+4*u))
    tree = cKDTree(raw[near][:, [0, 2]])

    def seen(places):
        """For each place, the points of the skin around it that the eye sees there, and how far aside each is."""
        for place, i in zip(places, tree.query_ball_point(np.asarray(places, float), .22*u)):
            i = near[i] if i else near[:0]
            i = i[raw[i, 1] < raw[i, 1].min(initial=np.inf)+.6*u]
            yield i, np.linalg.norm(raw[i][:, [0, 2]]-place, axis=1)

    def front(places):
        """The point of the skin nearest each place, or -1 where there is none."""
        return np.array([i[aside.argmin()] if len(i) else -1 for i, aside in seen(places)])

    def lying(places):
        """Where places seen from the front lie on the skin, and which of them do. Their depth is a blend of the points around,
        so a line stays as smooth as it was drawn however the points of the skin are spread."""
        out, on = np.zeros((len(places), 3)), np.zeros(len(places), bool)
        for k, (i, aside) in enumerate(seen(places)):
            if len(i):
                near_ = 1/(aside*aside+(.04*u)**2)
                out[k], on[k] = (places[k][0], (raw[i, 1]*near_).sum()/near_.sum(), places[k][1]), True
        return out, on

    points, taper, share, kind, spans, widths = [], [], [], [], [], []
    for what, side, q, along, deep, width in lines(spots, u):
        at, on = lying(q)
        if on.sum() < 2:
            continue
        spans.append((sum(map(len, points)), int(on.sum())))
        widths.append(width)
        points.append((at[on]+lift)*10)
        taper.append(along[on]*deep)
        x = q[on, 0]/u
        share.append(ease(-1.5, 1.5, x) if not side else np.full(on.sum(), float(side > 0)))
        kind.append(np.full(on.sum(), KINDS.index(what)))
    # Pairs of places whose distance tells how the skin is drawn, for the left and then the right side.
    pairs = []
    for side, n in ((1, "left"), (-1, "right")):
        def place(label, dx=0., dz=0.):
            p = spots[f"{n} {label}"]
            return p[0]+side*dx*u, p[2]+dz*u
        pairs += [(place("brow peak", 0, .4), place("brow peak", 0, 4.2)),
                  (place("mouth corner"), place("eye outer", 0, -1.3)), (place("mouth corner", .2), place("eye outer", 1.0, -2.2)),
                  (place("eye top", 0, .25), place("eye bottom", 0, -.25))]
    a, b = spots["left brow inner"], spots["right brow inner"]
    mid = (a[0]+b[0])/2
    pairs.append(((mid+1.2*u, a[2]+.6*u), (mid-1.2*u, b[2]+.6*u)))
    probes = front([p for pair in pairs for p in pair])
    if (probes < 0).any():
        sculpture.folded = None
        return None
    sculpture.folded = SimpleNamespace(points=np.concatenate(points), deep=np.concatenate(taper), share=np.concatenate(share),
                                       kind=np.concatenate(kind), spans=spans, widths=widths, probes=probes, bind=base.tie(probes),
                                       rest=apart(base.placed(raw[probes])))
    return sculpture.folded


def apart(p):
    return np.linalg.norm(p[0::2]-p[1::2], axis=1)


def strengths(shortened, blinks):
    """How much of each kind of line shows on the left and on the right, from the shares by which the pairs of places have
    shortened. Lids count only as far as a blink is asked for, `blinks`, or every blink of a living face would crease it."""
    out = np.zeros((2, len(KINDS)))
    between = ease(*BETWEEN, shortened[8])
    for k in range(2):
        brow, up, sideways, lids = shortened[4*k:4*k+4]
        cheek = ease(*CHEEK, (up+sideways)/2)
        shut = ease(*LIDS, lids)*ease(0, .25, blinks)
        out[k] = ease(*FOREHEAD, brow), between, cheek, max(.9*cheek**1.3, .75*shut), max(.7*cheek, shut)
    return out


def told(mesh):
    """What the skin shader is told of one pose of a skin, or None where nothing shows."""
    sculpture, skin, blinks = mesh.wrinkled
    found = laid(sculpture)
    if found is None:
        return None
    base = skin.base if isinstance(skin, Formed) else skin
    p = base.placed(base.raw[found.probes])
    if isinstance(skin, Formed):
        p = skin.few(p, found.probes)
    drawn = strengths(1-apart(bent(p, found.bind, mesh.bones))/found.rest, blinks)
    much = found.share*drawn[0, found.kind]+(1-found.share)*drawn[1, found.kind]
    deep = found.deep*much*float(sculpture.doc["wrinkles"])             # mm
    first, second = np.zeros((PIECES, 4), "f4"), np.zeros((PIECES, 4), "f4")
    rounds, spans = np.zeros((LINES, 4), "f4"), np.zeros((LINES, 4), "f4")
    lines_, pieces = 0, 0
    for (start, count), width in zip(found.spans, found.widths):
        d, q = deep[start:start+count], found.points[start:start+count]
        if not np.abs(d).max() > 1e-4 or lines_ == LINES or pieces+count-1 > PIECES:
            continue
        first[pieces:pieces+count-1] = np.column_stack((q[:-1], d[:-1]))
        second[pieces:pieces+count-1] = np.column_stack((q[1:], d[1:]))
        centre = (q.min(0)+q.max(0))/2
        rounds[lines_] = *centre, np.linalg.norm(q-centre, axis=1).max()
        spans[lines_] = pieces, count-1, width, 0
        lines_, pieces = lines_+1, pieces+count-1
    return dict(foldCount=lines_, foldFrom=first, foldTo=second, foldRound=rounds, foldSpan=spans) if lines_ else None
