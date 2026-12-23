"""Moves for a figure brought from a picture. Each turns whatever limbs the figure has.

A move answers with turns, one rotation vector in degrees for each joint, and with how
far the whole figure has gone. Moves add up, so a figure can walk and wave."""
import numpy as np

from .sculpt import rotate

UP = np.array([0, 0, 1.])
ease = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


def spin(v):
    """The matrix of a rotation vector in degrees."""
    a = np.radians(np.linalg.norm(v))
    if a < 1e-9: return np.eye(3)
    x, y, z = np.asarray(v, float)/np.linalg.norm(v); k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3)+np.sin(a)*k+(1-np.cos(a))*k @ k


def between(a, b):
    """The rotation vector that takes one direction to another by the shortest way."""
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b); c = np.cross(a, b); s = np.linalg.norm(c)
    if s < 1e-6: return np.zeros(3) if a @ b > 0 else np.array([0, 180., 0])
    return c/s*np.degrees(np.arctan2(s, a @ b))


class Mover:
    def __init__(self, figure):
        self.f = figure; names = [l.name for l in figure.limbs]; find = lambda word: [n for n in names if word in n]
        self.legs, self.arms, self.head = find("leg"), find("arm"), next(iter(find("head")), None)
        self.trunk = next(l.name for l in figure.limbs if not l.on); self.tail = next(iter(find("tail")), None)
        body = self.limb(self.trunk).joints; long = np.ptp(body, 0); flat = long[0] > long[2] and self.head
        self.ahead = np.array([np.sign((self.limb(self.head).joints[-1]-body.mean(0))[0]) or 1, 0, 0]) if flat else np.array([0, -1., 0])
        self.side = np.cross(self.ahead, UP); self.four = bool(flat)

    def limb(self, name):
        return self.f.limbs[self.f.named[name]]

    def can(self):
        out = ["idle", "turn", "hop", "sway"]
        if self.head: out += ["look", "nod"]
        if self.arms: out += ["wave", "cheer"]
        if len(self.legs) > 1: out += ["walk", "dance"]
        return out

    def reach(self, name, ways, w):
        """Point the stretches of a limb along directions, each as (right, ahead, up) of the figure."""
        l = self.limb(name); out, before = {}, np.eye(3); across = -np.cross(self.ahead, UP)
        for k, way in enumerate(ways[:max(1, len(l.joints)-1)]):
            now = before @ (l.joints[k+1]-l.joints[k]); v = spin(between(now, way[0]*across+way[1]*self.ahead+way[2]*UP)*w); out[name+(f".{k}" if k else "")] = before.T @ v @ before; before = v @ before
        return out

    def step(self, name, t, w=1):
        """One move at time t: turns, how far it has carried the figure, and whether its feet hold the ground."""
        go, held, f = np.zeros(3), True, self.f; turn = {}
        if name == "look":
            a = 32*np.sin(1.3*t)*w; turn[self.head] = spin(UP*a) @ spin(self.side*4*np.sin(.9*t+1)*w)
        elif name == "nod":
            turn[self.head] = spin(self.side*(-9+9*np.cos(5.2*t))*w)
        elif name in ("wave", "cheer"):
            for i, arm in enumerate(self.arms[:1] if name == "wave" else self.arms):
                s = np.sign((self.limb(arm).joints[-1]-self.limb(self.trunk).joints.mean(0)) @ -np.cross(self.ahead, UP)) or 1; b = np.sin(7.5*t+i*np.pi*(name == "cheer"))
                up = (1.0*s, .25, .35) if name == "wave" else (.55*s, .2, .9+.1*b); turn.update(self.reach(arm, [up, ((.25+.45*b)*s, .2, 1), ((.25+.75*b)*s, .15, 1)], w))
            if self.head: turn[self.head] = spin(self.ahead*4*np.sin(3.7*t)*w)
        elif name == "walk":
            top = max((self.limb(n) for n in self.legs), key=lambda l: np.ptp(l.joints[:, 2])); long = np.ptp(top.joints[:, 2]); T, A = 1.05*np.sqrt(long/.85)*(1 if not self.four else 1.1), 23 if not self.four else 19
            hold = .6; speed = 2*long*np.sin(np.radians(A))/(hold*T); go = self.ahead*speed*t*w
            order = sorted(self.legs, key=lambda n: (self.limb(n).joints[0] @ self.ahead, self.limb(n).joints[0][1])); lag = {n: p for n, p in zip(order, (0, .5, .75, .25))} if self.four and len(order) == 4 else {n: i*.5 for i, n in enumerate(order)}
            for n in self.legs:
                u = (t/T+lag.get(n, 0)) % 1; back = np.clip((u-hold)/(1-hold), 0, 1)
                a = np.degrees(np.arcsin(np.sin(np.radians(A))*(1-2*u/hold))) if u < hold else -A*np.cos(np.pi*back); bend = 42*np.sin(np.pi*back)**1.2*(u >= hold)
                turn[n] = spin(self.side*(a+bend*.45)*w); l = self.limb(n)
                if len(l.joints) > 2: turn[n+".1"] = spin(-self.side*bend*w)
                if len(l.joints) > 3: turn[n+".2"] = spin(-self.side*(a-bend*.55)*w)
            for i, n in enumerate(self.arms):
                near = min(self.legs, key=lambda k: abs(self.limb(k).joints[0][0]-self.limb(n).joints[0][0])); b = np.cos(2*np.pi*(t/T+lag.get(near, 0)-.02)); turn[n] = spin(-self.side*20*b*w)
                if len(self.limb(n).joints) > 2: turn[n+".1"] = spin(self.side*(10-9*b)*w)
            if not self.four: turn[self.trunk+".*"] = spin(UP*4*np.sin(2*np.pi*t/T)*w)
            if self.head: turn[self.head] = spin(self.side*2.5*np.cos(4*np.pi*t/T)*w)
        elif name in ("hop", "dance"):
            T = .95 if name == "hop" else 1.0; u = t/T % 1; b = np.sin(2*np.pi*t/T)
            sink = (ease(0, .16, u)*(1-ease(.16, .28, u))+.7*ease(.72, .8, u)*(1-ease(.8, 1, u)))*34 if name == "hop" else 13*(1-np.cos(4*np.pi*t/T))
            if name == "hop" and .28 < u < .72: v = (u-.28)/.44; go = UP*.62*f.height*.45*v*(1-v)*w
            for n in self.legs:
                turn[n] = spin(self.side*sink*w)
                if len(self.limb(n).joints) > 2: turn[n+".1"] = spin(-self.side*2*sink*w)
                if len(self.limb(n).joints) > 3: turn[n+".2"] = spin(self.side*sink*w)
            if name == "dance":
                turn[self.trunk+".*"] = spin(self.ahead*9*b*w)
                if self.head: turn[self.head] = spin(-self.ahead*9*b*w)
                for i, arm in enumerate(self.arms):
                    s = -1 if self.limb(arm).joints[0] @ -np.cross(self.ahead, UP) < f.limbs[f.named[self.trunk]].joints.mean(0) @ -np.cross(self.ahead, UP) else 1; c = .5+.5*np.sin(2*np.pi*t/T+i*np.pi)
                    turn.update(self.reach(arm, [(.8*s, .35, -.5+1.1*c), (.25*s, .5, .2+.9*c), (.2*s, .4, .6+.5*c)], w))
        elif name == "sway":
            turn[self.trunk+".*"] = spin(self.ahead*7*np.sin(2.2*t)*w)
        if name in ("walk", "hop", "dance", "cheer") and self.tail: turn[self.tail+".*"] = spin(UP*16*np.sin(6*t)*w)
        return turn, go, held

    def at(self, do, t, heading=None):
        """All moves asked for at time t. A move may name when it starts and ends. `heading` gives the
        degrees its scene has turned it at any time, so ground already walked stays where it was walked."""
        turn, go, walks, faces = {}, np.zeros(3), [], []
        for item in [do] if isinstance(do, (str, dict)) else do or ():
            item = {"move": item} if isinstance(item, str) else dict(item); name = item.get("move"); a, b = item.get("from", -1e9), item.get("to", 1e9)
            if name not in self.can(): raise ValueError(f"This figure cannot {name!r}. It can "+", ".join(self.can()))
            if b <= a: raise ValueError(f"{name} ends at {b} but starts at {a}. Put `to` after `from`")
            if name == "idle": continue
            if name == "turn": faces.append((a, b, item.get("by"))); continue
            fade = min(.35, (b-a)/3); w = ease(a, a+fade, t)*(1-ease(b-fade, b, t)); s = t if a < -1e8 else np.clip(t, a, b)-a
            if name == "walk" and s > 0: walks.append((max(a, 0), max(a, 0)+s, self.step(name, 1)[1]))
            if w == 0: continue
            q, g, _ = self.step(name, s, w); go = go+g*(name != "walk")
            for k, m in q.items(): turn[k] = turn[k] @ m if k in turn else m

        def face(x):
            """The way it has turned itself by time x."""
            total = 0.
            for a, b, by in faces:
                a0 = max(a, 0); by = by if by is not None else None if b > 1e8 else 360
                total += 90*np.maximum(x-a0, 0) if by is None else by*ease(a0, b if b < 1e8 else a0+max(.4, abs(by)/120), x)
            return total
        now = face(t); own = heading or (lambda x: 0.)
        for a, b, pace in walks:
            x = a+(b-a)*(np.arange(64)+.5)/64 if faces or heading else np.array([b]); off = np.radians([face(v)+own(v)-now-own(t) for v in x] if faces or heading else [0.])
            c, s = np.cos(off).mean(), np.sin(off).mean(); go = go+np.array([c*pace[0]-s*pace[1], s*pace[0]+c*pace[1], 0])*(b-a)
        return turn, go, now
