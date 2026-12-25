"""Prop-led hand constraints. All targets are sampled at the current shutter time."""
from dataclasses import dataclass
from math import pi, sin

import numpy as np
from scipy.spatial.transform import Rotation

from .locomotion import ease
from .sculpt import norm


@dataclass
class Hold:
    prop: str
    phase: str
    world: np.ndarray
    center: np.ndarray
    basis: np.ndarray
    point: np.ndarray
    reach: float
    curl: float


def targets(entries, time, transform, position, rotation, scale):
    """Convert current prop anchors into person-local metres before the gait transform."""
    result = {}
    for spec in entries:
        progress = 1+min(time-spec["start"],spec["end"]-time)/spec.get("blend",.55)
        if progress<=0:
            continue
        offset,matrix = transform(spec["prop"])
        axes = matrix/np.linalg.norm(matrix,axis=0)
        basis = rotation.T @ axes
        for label in ("left","right"):
            if label in spec:
                world = offset+matrix@spec[label]
                center = (rotation.T @ (world-position))/scale
                phase = "reach" if time<spec["start"] else "release" if time>spec["end"] else "hold"
                result[label] = Hold(spec["prop"],phase,world,center,basis,np.asarray(spec[label],float),
                                     ease(progress/.74),ease((progress-.74)/.26))
    return result


def grip_center(side):
    return np.array([-side*28.,-3.,-68.])


def summarize(report, name, grasps, time):
    """Keep one record per hand and prop, excluding the opening and closing arcs."""
    for side,grasp in grasps.items():
        if grasp["phase"]!="hold":
            continue
        key = f"{name}.{side}.{grasp['prop']}"
        summary = report.setdefault("grasp_summary",{}).setdefault(
            key,dict(samples=0,missed=0,max_error_m=0.,worst_at=round(time,6)))
        summary["samples"] += 1
        summary["missed"] += int(not grasp["held"])
        if grasp["error_m"]>summary["max_error_m"]:
            summary.update(max_error_m=grasp["error_m"],worst_at=round(time,6))


def approach(hold, side, frame, toward):
    """Turn the hand about an upright handle, so that the arm comes from where the shoulder is.

    The palm faces the middle of the prop. The hand may swing round to the outside of the handle and
    a little to the inside, before the knuckles meet the prop. An arm from the far side reaches
    through with the back of the hand to the prop, and the hand passes smoothly from one to the other."""
    out = np.array([hold.point[0],hold.point[1],0.])
    free = np.linalg.norm(out)<.001
    out = np.array([1.,0.,0.]) if free else norm(out)
    straight = np.array([0.,1.,0.]) if free else side*np.array([-out[1],out[0],0.])
    toward = frame.T@toward
    turn = np.degrees(np.arctan2(toward@out,toward@straight))
    # The wrist bends sideways by 35 degrees before the whole hand turns.
    if free:
        turn = np.sign(turn)*max(0.,abs(turn)-35)
    else:
        turn = np.interp(turn,(-145,-100,-60,-35,35,110,145),(-180,-25,-25,0,0,75,180))
    turn = np.radians(turn)
    elbow = np.cos(turn)*straight+np.sin(turn)*out
    down = np.array([0.,0.,-1.])
    return frame@np.column_stack((np.cross(down,elbow),down,elbow))


def reach(hold, side, origin, facing, height, arm, wrist, hand_rot, digits):
    """Bring the wrist in from outside the handle, then close the fingers."""
    w = hold.reach
    center = facing.T @ (hold.center/height-origin)
    basis = approach(hold,side,facing.T @ hold.basis,arm-center)
    goal = center-basis@grip_center(side)
    arc = sin(pi*w)
    wanted = (1-w)*wrist+w*goal+arc*np.array([side*83.,0.,166.])
    delta = wanted-arm
    length = np.linalg.norm(delta)
    if length<1e-6:
        delta,length = np.array([0.,0.,-1.]),1.
    wrist = arm+delta*(np.clip(length,75,569)/length)
    if w<1:
        twist = Rotation.from_matrix(basis@hand_rot.T).as_rotvec()
        basis = Rotation.from_rotvec(w*twist).as_matrix()@hand_rot
    digits = tuple(f*(1-w) for f in digits)
    return wrist,basis,digits


def wrap_angles(start,length):
    """Aim each phalanx tangent to a 9 mm handle, allowing room for the finger pad."""
    hand = np.array([0.,-start[2]])
    center = np.array([28.,68.])
    angles = []
    for fraction,radius in zip((.46,.31,.23),(18.5,17.5,16.5)):
        delta = center-hand
        # The radius is opposite the offset angle in the tangent triangle.
        angle = np.arctan2(delta[1],delta[0])+np.arcsin(min(1,radius/np.linalg.norm(delta)))
        hand += length*fraction*np.array([np.cos(angle),np.sin(angle)])
        angles.append(pi/2-angle)
    return np.unwrap(angles)
