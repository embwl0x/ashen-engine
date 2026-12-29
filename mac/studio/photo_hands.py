"""Articulated hands on photo figures. All axes come from the hands in the saved rest mesh."""
import numpy as np
from scipy.spatial.transform import Rotation

from .steps import spin

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
RELAXED = (.21, .115, .16, .205, .245)


def unit(axis):
    return axis/max(np.linalg.norm(axis), 1e-9)


def fingers(limbs, palms):
    """Only enable the new motion on fully rigged photo hands."""
    result = {}
    # The ulna helper opts a hand into this rig. Keep standard and auto-rigged figures unchanged.
    helpers = {l.on for l in limbs if l.kind == "ulna"}
    for arm in palms:
        if arm not in helpers: continue
        children = {l.name.rsplit("_", 1)[-1]: l.name for l in limbs
                    if l.on == arm and l.kind == "finger" and len(l.joints) == 4}
        if all(key in children for key in DIGITS):
            result[arm] = [children[key] for key in DIGITS]
    return result


def turn(mover, digit, amount, spread=0.):
    """Bend about each crease. Oppose the thumb across the palm before folding its tip."""
    limb = mover.limb(digit)
    names = mover.stance["photo_hands"][limb.on]
    i = names.index(digit)
    palm = mover.palms[limb.on]
    across = unit(mover.limb(names[-1]).joints[0]-mover.limb(names[1]).joints[0])
    axis = unit(np.cross(palm, across))
    middle = mover.limb(names[2]).joints
    if axis @ (middle[-1]-middle[0]) < 0: axis = -axis
    fan = unit(np.cross(axis, across))
    bend = np.clip(amount, -1., 1.)
    opening = np.clip(spread, -1., 1.) * (1-max(0., bend))
    if i == 0:
        # Turn the pad towards the other fingers, then bring it over them.
        ray = unit(limb.joints[2]-limb.joints[0])
        fold = unit(np.cross(ray, palm))
        oppose = unit(np.cross(palm, across))
        u = bend if bend > 0 else bend*.45
        base = spin(fan*(32*u-18*opening)) @ spin(fold*29*u) @ spin(oppose*38*u)
        return {digit: base, digit+".1": spin(fold*27*u), digit+".2": spin(fold*35*u)}
    # A common hinge direction keeps neighbours parallel through a deep grip.
    root = unit(np.cross(axis, palm))
    curl = bend if bend >= 0 else .24*bend
    yaw = (0, -10, -2, 5, 14)[i]*opening
    turns = {}
    for j, ray in enumerate(np.diff(limb.joints, axis=0)):
        hinge = unit(.8*root+.2*unit(np.cross(ray, palm)))
        angle = ((62, 78, 43) if bend >= 0 else (68, 22, 12))[j]
        rotation = spin(hinge*angle*curl)
        turns[digit+(f".{j}" if j else "")] = spin(fan*yaw) @ rotation if not j else rotation
    return turns


def forearm(skeleton, index, R, T):
    """Remove axial roll near the elbow. The bindings blend it back in towards the wrist."""
    parent = skeleton.up[index]
    upper = skeleton.start[parent]
    elbow, wrist = skeleton.limbs[parent].joints[1:3]
    axis = unit(wrist-elbow)
    q = Rotation.from_matrix(R[upper].T @ R[upper+1]).as_quat()
    if q[3] < 0: q = -q
    roll = 2*np.arctan2(q[:3] @ axis, q[3])
    b = skeleton.start[index]
    R[b] = R[upper+1] @ Rotation.from_rotvec(-axis*roll).as_matrix()
    T[b] = T[upper+1]+(R[upper+1]-R[b]) @ elbow
