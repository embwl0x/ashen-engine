"""Look for breaks in a figure as it moves. Find the places on a light sampling of the skin,
then ask the original triangles there. The pictures, paint and hair strands can stay behind."""
from copy import copy
from functools import partial
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from . import bones, doing, feet, kit
from .crew import each
from .schema import Problem
from .shared import put, read

# Seconds into the phrases, at the fold and the reach. A walk gets its times from its feet.
BENDS = dict(stand=(0.,), wave=(.60, 1.11), cheer=(1.04, 1.46), sit=(1.1, 2.1), bow=(1.1,), dance=(.33, .78))
FRAME = 1/60
SHOWN = 5
VERSION = 2


def action(move):
    if move == "stand": return []
    if move in ("walk", "run", "dance"): return [{"move": move}]
    return [{"move": move, "from": 0, "to": 4}]


def moments(m, move):
    """A footfall and the gait's share of a round on the ground give the middle of each plant."""
    if move in ("walk", "run"):
        cycle, gait = (m.round, m.gait) if move == "walk" else (m.quick_round, m.fast)
        return [(round(float(t+.43*gait.duty*cycle), 5), [side]) for t, side, *_ in feet.figure(m, action(move), None, None, cycle)]
    if move == "dance":
        # A dance can tap and lift again in a fraction of a beat. Use the end of each contact too.
        body, seed, _ = m.built; end = doing.until(2.)
        said, _ = m.plays(action(move), None, [], end)
        contacts = doing.laid(body, said, seed, end).contacts
        times = [(round(float(c["begin"]+min(.2, (c["end"]-c["begin"])/2)), 5), [1 if c["part"] == "left" else -1])
                 for c in contacts if c["part"] in doing.weight.FEET and 0 < c["begin"] < 1.4 and c["end"]-c["begin"] > .1]
        if times: return times[:2]
    return [(t, [] if move == "dance" else [-1, 1]) for t in BENDS[move]]


def joint(name):
    limb, _, i = name.partition("."); side, _, part = limb.rpartition("_")
    words = dict(leg=("hip", "knee", "ankle", "toe"), arm=("shoulder", "elbow", "wrist", "hand"))
    return side+" "+words[part][min(int(i or 0), 3)] if part in words else limb.replace("_", " ")


def fault(score, kind, place, what, p):
    return float(score), kind, dict(place=place, what=what, near=np.round(p.astype(float), 4).tolist())


def jumps(before, now, height):
    names = list(now); d = np.linalg.norm(np.array([now[n]-before[n] for n in names]), axis=1)
    i = d.argmax()
    if d[i] > 8*height*FRAME:
        yield fault(d[i]/(4*height*FRAME), "jump", joint(names[i]), f"jumps {100*d[i]:.1f} cm in one frame", now[names[i]])


def planted(place, before, now):
    """Follow the same material through the plant, even as the foot rolls from heel to toe."""
    low = now[:, 2].min(); p = now[now[:, 2].argmin()]
    if low > .018: yield fault(low/.018, "hover", place, f"sole {100*low:.1f} cm above the ground", p)
    if before is None: return
    contact = now[:, 2] < low+.004
    speed = np.linalg.norm(np.median((now[contact]-before[contact])[:, :2], axis=0))/FRAME
    if speed > .15: yield fault(speed/.15, "slide", place, f"slides {100*speed:.0f} cm/s while planted", p)


def owner(s, bind):
    b = bind["bone"][np.arange(len(bind)), bind["weight"].argmax(1)].astype(int)
    first = s.start[-1]+(s.drape.many if getattr(s, "drape", None) else 0)
    for i, (hip, *_) in enumerate(s.hips): b[b == first+i] = hip
    return b


def part(s, piece, b):
    if piece == 1: return "skirt"
    if piece == 6: return "hair"
    if piece >= kit.FIRST: return s.things.get(int(piece), "gear")
    if b >= s.start[-1]: return "hips"
    i = np.searchsorted(s.start, b, side="right")-1; l = s.limbs[i]; n = l.name; k = b-s.start[i]
    if l.kind in ("finger", "ulna"): return l.on.split("_")[0]+(" hand" if l.kind == "finger" else " arm")
    if n.endswith("_arm"): return n[:-4]+(" arm", " forearm", " hand")[min(k, 2)]
    if n.endswith("_leg"): return n[:-4]+(" foot" if k >= 2 else " leg")
    if n == "body": return "chest" if k else "hips"
    return n.replace("_", " ")


def ground(s, p, piece, b):
    low = np.flatnonzero(p[:, 2] < -.012)
    if not len(low): return
    for kind in np.unique(piece[low]):
        ids = low[piece[low] == kind]; i = ids[p[ids, 2].argmin()]; depth = -p[i, 2]
        where = "hem" if piece[i] == 1 else part(s, piece[i], b[i])
        yield fault(depth/.012, "floor", where, f"{100*depth:.1f} cm below the ground", p[i])


def sample(figure, at):
    """Keep the ordinary mesh pose, including the rise of the shoulders and the cloth solver."""
    s = copy(figure); s.__dict__ = vars(figure.bare()).copy()
    s.still, s.risen, s.ulnas = figure.still, figure.risen, figure.ulnas
    s.face = s.lean = s.elbows = None; s.flexion = ()
    s.drape = getattr(s, "drape", None)
    s.rest = SimpleNamespace(positions=figure.rest.positions[at], corners=(), join=True if figure.rest.join is not None else None)
    s.flesh = figure.flesh[at]; s.some = np.arange(len(at)); s.loose = bool(s.flesh["loose"].any())
    return s


def played(s, piece, move):
    do = action(move); b = owner(s, s.flesh); out = []; soles = {}
    for leg in s.mover.walkers:
        j = s.named[leg.name]; at = np.flatnonzero((b >= s.start[j]+min(leg.ankle, s.start[j+1]-s.start[j]-1)) & (b < s.start[j+1]) & (piece == 0))
        if len(at): soles[leg.name] = at
    for t, down in moments(s.mover, move):
        mesh = s.mesh(t=t, do=do); x = mesh.positions; found = list(ground(s, x, piece, b))
        prev = s.mesh(t=t-FRAME, do=do, hangs=False) if t else None
        if prev: found.extend(jumps(prev.joints, mesh.joints, s.height))
        for n, at in soles.items():
            if s.mover.sided(n) in down:
                old = bones.bent(s.rest.positions[at], s.flesh[at], prev.bones) if prev else None
                found.extend(planted(n.replace("_leg", " foot"), old, x[at]))
        out.append((move, t, x, mesh.bones, found))
    return out


def cuts(edge, tri):
    """A proper crossing, strictly between the ends of the edge and inside the triangle."""
    a, b, c = tri.transpose(1, 0, 2); e, f = b-a, c-a; v = edge[:, 1]-edge[:, 0]; r = edge[:, 0]-a
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)
    h, q = np.cross(v, f), np.cross(r, e); det = dot(e, h)
    inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-14)
    u, w, t = dot(r, h)*inv, dot(v, q)*inv, dot(f, q)*inv
    return (u > 0) & (w > 0) & (u+w < 1) & (t > 0) & (t < 1)


def crossed(p, f, x, still, gap):
    """Nearby triangles in the pose, excluding neighbours and the layers already together at rest."""
    centre = x[f].mean(1); rest = p[f].mean(1); stood = still[f].mean(1)
    near = cKDTree(centre).query(centre, min(24, len(f)))[1]
    a = np.repeat(np.arange(len(f)), near.shape[1]); b = near.ravel()
    keep = (np.max(abs(rest[a]-rest[b]), 1) > gap) & (np.max(abs(stood[a]-stood[b]), 1) > gap)
    a, b = a[keep], b[keep]
    edge, tri = f[a], f[b]
    keep = ~(edge[:, :, None] == tri[:, None, :]).any((1, 2))
    edge, tri = edge[keep], tri[keep]
    def hits(v, a, b):
        return np.logical_or.reduce([cuts(v[a[:, pair]], v[b]) for pair in ((0, 1), (1, 2), (2, 0))])
    hit = hits(x, edge, tri); edge, tri = edge[hit], tri[hit]
    old = hits(p, edge, tri) | hits(p, tri, edge) | hits(still, edge, tri) | hits(still, tri, edge)
    return edge[~old, 0], tri[~old, 0]


def meeting(s, one, two, p):
    if one == two == "skirt": return "hem" if p[2] < .32*s.height else "skirt"
    arms = (" arm", " forearm")
    if one.endswith(arms) or two.endswith(arms):
        arm, other = (one, two) if one.endswith(arms) else (two, one)
        side = arm.split()[0]
        if other in (side+" arm", side+" forearm"): return side+" elbow"
        if arm.endswith(" arm") and other == "chest": return side+" armpit"
    if one == two: return one.replace(" leg", " knee")
    return " and ".join(sorted((one, two), key=lambda w: (w == "skirt", w)))


def through(s, item):
    p, bind, piece, f, now, rest = item
    x, still = (bones.bent(p, bind, B) for B in (now, rest))
    a, b = crossed(p, f, x, still, .016*s.height)
    if not len(a): return []
    bones_ = owner(s, bind); groups = {}
    kinds, which = np.unique(np.c_[piece[a], bones_[a], piece[b], bones_[b]], axis=0, return_inverse=True)
    for k, (i, u, j, v) in enumerate(kinds):
        ids = a[which.ravel() == k]
        place = meeting(s, part(s, i, u), part(s, j, v), p[ids[0]])
        groups.setdefault(place, []).append(ids)
    out = []
    for place, rows in groups.items():
        points = x[np.unique(np.concatenate(rows))]
        if len(points) < 5: continue
        # Count a run of crossings, not two isolated specks far apart.
        tree = cKDTree(points); n = tree.query_ball_point(points, .035, return_length=True); i = n.argmax()
        patch = points[tree.query_ball_point(points[i], .05)]; width = np.linalg.norm(np.ptp(patch, 0))
        if n[i] >= 5 and width > .025:
            out.append(fault(width/.05, "cross", place, "surfaces pass through each other", points[i]))
    return out


def patches(figure):
    """One low point per small cube of each piece. Index faces by the cube of their first corner."""
    p, piece = figure.rest.positions, figure.piece
    h = figure.height; at = np.flatnonzero((piece != 3) & (piece != 4))
    grid = np.floor(p[at]/(.009*h)).astype("i4")
    key = (grid @ np.array([1, 1024, 1024**2], "i8"))+piece[at].astype("i8")*1024**3
    _, cell = np.unique(key, return_inverse=True); cell = cell.ravel()
    low = np.full(cell.max()+1, np.inf, "f4"); np.minimum.at(low, cell, p[at, 2])
    take = np.empty(len(low), int); use = p[at, 2] == low[cell]; take[cell[use]] = at[use]
    index = np.full(len(p), -1, "i4"); index[at] = cell
    faces = figure.rest.corners.reshape(-1, 3); home = index[faces[:, 0]]
    order = home.argsort(kind="stable"); start = np.searchsorted(home[order], np.arange(len(take)+1))
    return take, faces, order, start


def judged(figure, worn=()):
    """The worst moment of each visible fault, in world metres and seconds."""
    p, piece, h = figure.rest.positions, figure.piece, figure.height
    take, faces, order, start = patches(figure)
    s = sample(figure, take); s.things = {kit.FIRST+i: q.get("name", "gear") for i, q in enumerate(worn)}
    moves = ["stand", *(m for m in ("walk", "run", *BENDS) if m in s.mover.can())]
    frames = [q for rows in each(partial(played, s, piece[take]), moves) for q in rows]
    _, _, still, rest, _ = frames[0]; jobs = []; places = []
    for move, t, x, B, found in frames[1:]:
        near = cKDTree(x).query(x, 16, distance_upper_bound=.011*h)[1]
        a, j = np.nonzero(near < len(x)); b = near[a, j]
        new = (np.linalg.norm(still[a]-still[b], axis=1) > .024*h) & (np.linalg.norm(p[take[a]]-p[take[b]], axis=1) > .024*h)
        ids = np.unique(np.r_[a[new], b[new]]); counts = start[ids+1]-start[ids]; total = counts.sum()
        if total < 2: continue
        # Bound the fine search even when a whole limb folds through another.
        k = np.arange(0, total, max(1, -(-total//24000))); end = counts.cumsum(); j = end.searchsorted(k, side="right")
        tri = faces[order[start[ids[j]+1]+k-end[j]]]; v, f = np.unique(tri, return_inverse=True)
        jobs.append((p[v], figure.flesh[v], piece[v], f.reshape(-1, 3), B, rest)); places.append(found)
    rig = s.bare(); rig.things = s.things
    for found, extra in zip(places, each(partial(through, rig), jobs)): found.extend(extra)
    worst = {}; seen = {}
    for move, t, _, _, found in frames:
        for score, kind, q in found:
            key = kind, q["place"]
            seen.setdefault(key, set()).add(move)
            if key not in worst or worst[key][0] < score: worst[key] = score, dict(q, move=move, second=t)
    # A fault visible in several different actions matters more than a single bad pose.
    rank = lambda k: worst[k][0]*(1+.12*(len(seen[k])-1))
    return [worst[k][1] for k in sorted(worst, key=rank, reverse=True)[:SHOWN]]


def closer(name, figure, q):
    """Hold the camera at the fault, even if the figure has run across the set."""
    from .figures import stage
    do = action(q["move"]); scene = stage(name, figure, [dict(life=0, **({"do": do} if do else {}))], aspect="square")
    x, y, z = q["near"]; z = max(z, .12); side = 1 if "left" in q["place"] else -1 if "right" in q["place"] else 0
    scene["camera"].update(target=[x, y, z], eye=[x+side*1.1, y-1.4, z+.14])
    return scene


def kept(here, name, reading, get, ask):
    """The pose depends on the saved body, its height and any hair grown since. Keep commands local to the caller."""
    from . import sides
    around = reading.get("around", {})
    again = f"Run ./run.sh agent bring {name} before asking for --near moving"
    if len(around) < 4: raise Problem("near", f"A figure needs at least 4 sides and has {len(around)}. Add the missing pictures. {again}")
    if unsaid := [n for n, a in around.items() if a is None]: raise Problem("near", f"Give the side in degrees for {', '.join(unsaid)}. {again}")
    if sum(not n.startswith(sides.touch.START) for n in around) > sides.MOST: raise Problem("near", f"Keep at most {sides.MOST} pictures. {again}")
    try: code = sides.key(here, reading)
    except FileNotFoundError as exc: raise Problem("near", f"Put back the missing picture {exc.filename}. {again}") from None
    with np.load(here/"worn.npz") as z:
        if str(z.get("key")) != code: raise Problem("near", f"The saved figure no longer matches these pictures and sides. {again}")
    from .agent import save
    file = here/"moving.json"; now = read(file)
    key = [VERSION, name, reading.get("height", 1.7), *((here/n).stat().st_mtime_ns if (here/n).is_file() else 0 for n in ("worn.npz", "mane.npz"))]
    if now.get("key") != key:
        figure = get()
        found = judged(figure, reading.get("worn", ()))
        now = dict(key=key, found=found, scenes=[closer(name, figure, q) for q in found])
        put(file, json.dumps(now)+"\n")
    return [dict(q, closer=ask("preview", scene=save(scene), at=q["second"], shutter=0)) for q, scene in zip(now["found"], now["scenes"])]
