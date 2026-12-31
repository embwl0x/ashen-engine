"""A keyed pose may send a hand straight through the body. The arm goes round it one way before and the other way after, and from
one frame to the next the hand jumps. This measures it, so that whoever keys the pose can show the hand a way round. It only asks
where a wrist is by the keys and where it is drawn, however the arms are kept out of the body, and it changes no picture."""
import json

import numpy as np

from .capture import revised

RATE = 24                      # looks a second
JUMP = .045                    # of the height: a wrist that goes this much further from where the keys have it, from one look to the next, jumps
OWN = 2.                       # and only when that is this many times what the keys move it then. A hand that flies anyway shows no jump
ROUND = .2                     # seconds before and after the way from one key to the next in which the arm may still be going over


def arms(shot, objects=()):
    """(name, arm, second) for every arm that a keyed pose throws over. A scene says whose pose is keyed. A Python
    shot shows it by what stands in it at a moment, `objects`."""
    out = []
    if not hasattr(shot, "build"):
        for name, item in shot.data.get("objects", {}).items():
            if not isinstance(item.get("pose"), list) or item.get("shape") not in ("sculpture", "figure"): continue
            s = shot.sculptures[name].bones if item["shape"] == "sculpture" else shot.meshes[name]
            if s is not None: out += [(name, *q) for q in jumps(s, item.get("do"), item["pose"])]
    for one in objects:
        if not (body := getattr(one, "body", None)) or not (steps := getattr(one, "steps", None)): continue
        s = body["made"].bones if body["kind"] == "sculpture" else body["made"]; do, pose = steps.args[1:3]
        out += [(body["name"], *q) for q in jumps(s, do, pose)]
    return out


def jumps(s, do, pose):
    """Where skeleton `s` throws a hand over on the way from one key of `pose` to the next: (arm, second), at most once for each
    arm on each such way."""
    if not isinstance(pose, (list, tuple)) or len(pose) < 2 or not getattr(s, "solid", None): return []
    known = s.__dict__.setdefault("_thrown", {}); key = json.dumps([do, pose], default=lambda v: np.asarray(v).tolist())
    if key not in known: known[key] = [one for a, b in zip(pose, pose[1:]) for one in between(s, revised(do), pose, a, b)]
    return known[key]


def between(s, do, pose, a, b):
    """The same between keys `a` and `b`."""
    one, two = a.get("pose") or {}, b.get("pose") or {}
    keyed = [n for n in s.mover.arms if any(k == n or k.startswith(n+".") for k in (*one, *two))]
    start, end = a["at"]+a.get("hold", 0), b["at"]
    if one == two or not keyed or end-start < 2/RATE: return      # nothing moves an arm, or it is meant to be there at once
    times = np.arange(max(0, int((start-ROUND)*RATE)), int(np.ceil((end+ROUND)*RATE))+1)/RATE
    asked = [s.placed(t, do, pose, 0., None) for t in times]; drawn = [s.standing(t, do, pose, 0.) for t in times]
    for name in keyed:
        i = s.named[name]; joints = s.limbs[i].joints
        if len(joints) < 2: continue
        k = min(2, len(joints)-1); bone = s.start[i]+min(k, len(joints)-2); chest = s.start[s.up[i]]+s.grown[i]
        # How far the wrist is drawn from where the keys have it, as the chest sees it.
        keys, seen = (np.array([R[bone] @ joints[k]+T[bone] for R, T in way]) for way in (asked, drawn))
        off = np.einsum("nji,nj->ni", np.array([R[chest] for R, _ in asked]), seen-keys)
        step = np.linalg.norm(np.diff(off, axis=0), axis=1)
        thrown = step > np.maximum(JUMP*s.height, OWN*np.linalg.norm(np.diff(keys, axis=0), axis=1))
        if thrown.any(): yield name, float(times[np.where(thrown, step, 0).argmax()+1])
