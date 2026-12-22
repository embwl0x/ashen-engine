"""A parametric adult figure with continuous time, planted steps and two-link limbs."""
from math import sin, cos, pi, sqrt
from functools import lru_cache

import numpy as np
from ashen_core import Mesh

from .sculpt import Sculpt, SKIN, FABRIC, LEATHER, pigment, rotate, norm, profile, xyz
from .portrait import portrait


def hinge(a, b, pole, upper, lower):
    """Analytic two-bone IK. A pole vector determines the bend plane."""
    d = b-a
    r = max(np.linalg.norm(d), .01)
    axis = d/r
    bend = norm(pole-axis*np.dot(pole, axis))
    if np.linalg.norm(bend) < .5:
        bend = norm(np.cross(axis, [1,0,0]))
    along = (upper**2-lower**2+r*r)/(2*r)
    return a + axis*along + bend*sqrt(max(0, upper**2-along**2))


def limb(s, a, joint, b, sections, color, kind, guide=(1, 0, 0)):
    # Skin a single sleeve or trouser leg across both bones.
    k, w, h = np.array(sections).T
    path = np.where((k<1)[:,None], a + k[:,None]*(joint-a), joint + (k-1)[:,None]*(b-joint))
    path[1:-1] = .16*path[:-2]+.68*path[1:-1]+.16*path[2:]
    s.tube(path, np.column_stack((w,h)), color, kind, 24, guide)


@lru_cache(maxsize=24)
def hand(side, skin):
    palm = Sculpt()
    color = pigment(skin)
    palm.oval((0, -4, -41), (16, 41, 53), color, SKIN, steps=20)
    for j, length in enumerate((76, 83, 79, 63)):
        y = -31+19*j
        curl = .55 + .15*j
        path = []
        for k in (0, .32, .52, .78, .95, 1):
            path.append((-side*length*curl*.58*k*k, y + (j-1)*3*k, -69-length*k*(1-.12*k)))
        palm.tube(path, [10, 9.2, 8.8, 7.9, 6.5, 1], color, SKIN)
    palm.tube([(0,-23,-23),(-side*8,-42,-44),(-side*18,-54,-65),
               (-side*29,-57,-80),(-side*31,-57,-84)], [15,14,12,9,2], color, SKIN)
    return palm


@lru_cache(maxsize=16)
def shoe(color):
    boot = Sculpt()
    sole = pigment("#24242a")
    for upper in (False, True):
        # Cross sections from heel to toe. The sole stays tangent to Z=0.
        y, w, h = profile([(-64,2,42),(-56,33,80),(-30,42,102),(6,45,113),(37,44,104),
                           (75,47,81),(113,52,59),(158,50,51),(191,34,39),(202,1,24)], 2)
        a = np.linspace(0, 2*pi, 29)
        z0 = 14 if upper else 0
        height = h-z0 if upper else 18+np.maximum(0, y-156)*.13
        z = z0+height[:,None]*((np.sin(a)+1)*.5)**1.7
        boot.patch(xyz(w[:,None]*np.cos(a), -y[:,None], z), pigment(color) if upper else sole,
                   LEATHER, loop=True)
    return boot


def step(phase, motion, side, hips):
    """Ankle position relative to the moving pelvis, and foot pitch in degrees."""
    foot = np.array([side*(121 if motion == "idle" else 76)*hips,0.,0.])
    if motion == "idle":
        foot[1] = side*39
        return foot+[0,0,80], rotate(z=side*10), True
    running = motion == "run"
    stance = .365 if running else .6
    stride = 1820 if running else 1160
    t = max(0, (phase-stance)/(1-stance))
    # A quintic transition between fixed footprints with zero ground speed
    # at both contact boundaries, plus a toe roll and a heel-first landing.
    ease = t**3*(10+t*(-15+6*t))
    y = stride*(phase-stance*.5-ease)
    foot[1] = y
    foot[2] = (228 if running else 65)*sin(t*pi)**2*(1+.37*sin(2*pi*t))
    heel, toe = (7,34) if running else (12,22)
    def ramp(x):
        u = min(1., max(0., x))
        return u*u*(3-2*u)
    if phase <= stance:
        pitch = heel*(1-ramp(phase/.11))-toe*ramp((phase-stance+.16)/.16)
    else:
        pitch = -toe + (toe+heel)*ramp((t-.18)/.73)
    yaw = rotate(z=side*4)
    orientation = yaw @ rotate(x=-pitch)
    pivot = np.array([0,64 if pitch>0 else -202,0])
    ankle = foot + yaw @ pivot + orientation @ ([0,0,80]-pivot)
    return ankle, orientation, phase <= stance


def rig(instance):
    """Expose the posed world-space joints to Python shots and data inspection."""
    instance.joints = {key: instance.transform @ point + instance.position
                       for key, point in instance.mesh.joints.items()}
    instance.contacts = instance.mesh.contacts
    return instance


@lru_cache(maxsize=3)
def figure_triangles(cut):
    # Only the haircut changes topology. Avoid posing every character twice
    # during scene loading, including for the data-only validate and edit tools.
    mesh = Person({}, "#ffffff").build(0, {"cut":cut})
    return len(mesh.positions)//3


class Person:
    """One mesh per figure preserves inspection, camera fitting and ray visibility."""
    def __init__(self, item, color):
        self.seed = item.get("seed", 0)
        self.color = color

    def build(self, time, opts):
        s = Sculpt()
        get = opts.get
        style = get("style", 0)
        skin = get("skin", "#b97452")
        hair = get("hair", "#34201b")
        eyes = get("eyes", "#57827a")
        cloth = pigment(self.color)
        pants = pigment(get("trousers", "#263046"))
        shoulder = get("shoulders", 1)
        hips = get("hips", 1)
        build = get("build", 1)
        height = get("height", 1.75)/1750
        motion = get("motion", "idle")
        run = motion == "run"
        moving = motion != "idle"
        period = .72 if run else 1.04
        cycle = time*get("tempo", 1)/period + get("phase", 0)
        theta = cycle*2*pi
        weight = sin(theta-.25) if moving else sin(1.51*time+.27*self.seed)*.48
        swing = cos(theta-.3) if moving else 0
        bob = -cos(2*theta-(2.3 if run else .6)) if moving else 0
        breath = sin(2.4*time+.71*self.seed)
        travel = 0 if get("in_place", False) or not moving else (1820 if run else 1160)*(cycle-get("phase",0))
        base_height = (874 if run else 908) if moving else 946
        pelvis = np.array([29*weight, 0, base_height+bob*(45 if run else 18)])
        turn = swing*(10 if run else 7)
        hip_rot = rotate(0, -2.1*weight, -turn)
        lean = 12 if run else (4 if moving else 0)
        chest = pelvis + [-14*weight, -lean*6.1, (490 if moving else 464) + 3*breath]
        chest_rot = rotate(lean, -2*weight, turn)
        # Pelvis and a shaped long-sleeved jacket with a raised collar.
        s.oval(pelvis+[0,13,6], (164*hips,119*build,121), pants, FABRIC, hip_rot, 32)
        z, w, d, dy = profile([(-478,157*hips,113,1),(-467,167*hips,122,1),
                   (-447,167*hips,122,0),(-392,156*hips,113,0),(-317,139,103,0),
                   (-266,139,105,-1),(-196,156,120,-7),(-111,177*shoulder,130,-11),
                   (-65,187*shoulder,120,-9),(-20,199*shoulder,106,0),(9,184*shoulder,90,0),
                   (31,113,69,0),(49,72,64,0),(52,67,63,0),(87,67,63,0),(89,55,55,0)], 3)
        a = np.linspace(-pi, pi, 65)
        k = z[:,None]
        pleat = np.sin(.082*k+5*np.sin(2*a))*np.exp(-((k+380)/92)**2)*2.9
        x = (w[:,None]*(.68+.32*build)+pleat)*np.sin(a)
        y = dy[:,None]-(d[:,None]*build+pleat)*np.cos(a)
        points = xyz(x,y,k)
        s.patch(points @ chest_rot.T+chest, cloth, FABRIC, loop=True, uv=(x,k))
        # Piping and cuffs keep the silhouette readable at a distance.
        seam = points[:,32].copy()
        seam[:,1] -= 2
        s.tube(seam @ chest_rot.T+chest, np.full(len(seam), 2.5), cloth*1.7, LEATHER)
        for level in (2, len(z)-4):
            edge = points[level] @ chest_rot.T+chest
            s.tube(edge, np.full(len(edge), 3), cloth*.6, LEATHER, 8, (0,0,1))

        joints = {"pelvis":pelvis, "chest":chest}
        contacts = {}
        for side in (-1, 1):
            label = "left" if side>0 else "right"
            hip = pelvis + hip_rot @ [side*91*hips,0,0]
            phase = (cycle + (.5 if side<0 else 0))%1
            ankle, foot_rotation, contacts[label] = step(phase, motion, side, hips)
            knee = hinge(hip, ankle, np.array([side*.15,-1,0]), 445, 430)
            leg = [(0,70,84),(.12,85,107),(.28,83,98),(.5,77,86),(.76,64,70),
                   (.91,59,61),(.98,57,62),(1.06,57,56),(1.26,60,67),(1.45,58,60),
                   (1.68,49,48),(1.86,46,43),(1.92,49,47),(1.97,48,46),(2.04,39,37)]
            limb(s, hip, knee, ankle, [(k,w*hips**.55,h*build**.6) for k,w,h in leg], pants, FABRIC)
            s.place(shoe(get("shoes","#382827")), ankle-foot_rotation @ [0,0,80], foot_rotation)
            arm = chest + chest_rot @ [side*177*shoulder,0,-35]
            # Contralateral arm swing with a little phase lag at the wrist.
            swing_arm = side*(42 if run else 22)*cos(theta-.48) if moving else 1.5*breath
            arm_angle = np.radians(8+swing_arm)
            elbow = arm + [side*53*build,314*sin(arm_angle),-314*cos(arm_angle)]
            fore = np.radians(swing_arm-(77 if run else 13))
            wrist = elbow + [side*7,255*sin(fore),-255*cos(fore)]
            target = get(label+"_wrist")
            hand_rot = rotate(np.degrees(fore)*.82, side*4, -12*side)
            if target is not None:
                offset = np.asarray(target, float)*1000
                distance = np.linalg.norm(offset)
                if distance < .01:
                    offset = np.array([0.,0.,-1.])
                wrist = arm + norm(offset)*np.clip(distance,75,569)
                pole = np.array([side*.68,.4,-1.])
                elbow = hinge(arm, wrist, pole, 316, 255)
                axis = norm(elbow-wrist)
                tangent = norm(np.array([1.,0.,0.])-axis*axis[0])
                if np.linalg.norm(tangent) < .5:
                    tangent = np.array([0.,1.,0.])
                hand_rot = np.column_stack((tangent,np.cross(axis,tangent),axis))
            sleeve = [(-.19,1,1),(-.13,54,60),(-.03,73,79),(.19,73,77),(.46,65,65),
                      (.8,56,58),(.96,55,55),(1.04,55,56),(1.24,56,57),(1.56,49,49),
                      (1.84,40,40),(1.87,42,42),(1.98,41,41),(2,32,32)]
            limb(s, arm, elbow, wrist, [(k,w*build**.5,h*build**.5) for k,w,h in sleeve], cloth, FABRIC,
                 guide=(1,.17,.08) if target is not None else (1,0,0))
            s.place(hand(side, skin), wrist, hand_rot)
            for key, value in zip(("hip","knee","ankle","shoulder","elbow","wrist"),
                                  (hip,knee,ankle,arm,elbow,wrist)):
                joints[label+"_"+key] = value

        neck = chest + chest_rot @ [0, 0, 19]
        head = chest + [-9*weight, -26-lean*3, 220-1.0*lean]
        s.tube([neck, neck+[0,0,70], head+[0,8,-69], head+[0,4,-20]],
               [(57,56),(51,52),(47,49),(48,50)], pigment(skin), SKIN, 32)
        face, skull = portrait(self.seed, get("jaw",0), style, skin, hair, eyes, get("cut","swept"))
        look = get("look", 0) + .9*sin(time*1.72)+turn*.15
        nod = get("nod",0) + .85*breath + bob*.52
        rot = rotate(-nod, 1.25*weight, look)*(1+style*.2)
        s.place(skull, head, rot)
        features = Sculpt()
        blink_t = (time+.45*self.seed+.9)%3.67
        blink = get("blink", max(0, 1-abs(blink_t-1.64)/.092)**1.25)
        gaze = get("gaze", (.046*sin(time*5.3), .02*sin(time*3.2)))
        face.expression(features, blink, gaze, get("smile",.16), get("brow",0))
        s.place(features, head, rot)
        p, n, surface = s.arrays()
        p[:,1] -= travel
        mesh = Mesh(p*height,n)
        mesh.surface = surface
        joints.update(head=head, eyes=head+rot @ [0,-78,0])
        mesh.joints = {name:(point-[0,travel,0])*height for name, point in joints.items()}
        mesh.contacts = contacts
        return mesh
