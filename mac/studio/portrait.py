"""Facial landmarks, continuous skin relief, eyelids, expression and swept hair."""
from functools import lru_cache

import numpy as np
from numpy import sin, cos, pi, exp
from scipy.interpolate import PchipInterpolator

from .sculpt import Sculpt, SKIN, EYE, HAIR, LIP, INK, xyz, pigment, rotate


def bell(x, z, x0, z0, w, h):
    return exp(-((x-x0)/w)**2-((z-z0)/h)**2)


class Face:
    def __init__(self, seed, jaw, style, skin, hair, eyes):
        rng = np.random.default_rng(seed)
        self.skin, self.hair, self.eyes = map(pigment, (skin, hair, eyes))
        self.style = style
        self.eye = 31 + rng.uniform(-1.8, 1.8) + style*3
        self.eye_width = 14.6 + style*5.2
        self.nose = rng.uniform(.92, 1.12)*(1-.32*style)
        self.mouth = rng.uniform(24, 27)
        self.brow = rng.uniform(-1.2, 1.2)
        # Sections give half-width and front/back depth, from chin to crown.
        rows = np.array([
            [-108, 1, 68, -66], [-105, 17, 79, -46], [-98, 30, 84, -11],
            [-87, 43+6*jaw, 83, 21], [-70, 54+6*jaw, 85, 48],
            [-51, 60+4*jaw, 85, 72], [-28, 67, 84, 91], [-12, 70, 83, 100],
            [5, 70, 83, 105], [22, 71, 86, 107], [48, 73, 83, 103],
            [72, 69, 76, 91], [91, 59, 59, 78], [109, 37, 32, 53],
            [117, 16, 9, 31], [119, 1, -11, 13]])
        self.section = PchipInterpolator(rows[:, 0], rows[:, 1:])

    def depth(self, x, z):
        """Matching skin depth for the head, mouth, lid margins and brows."""
        width, front, back = np.moveaxis(self.section(z), -1, 0)
        q = np.abs(x)
        d = (front-back)*.5 + (front+back)*.5*np.sqrt(np.maximum(0, 1-(q/width)**2))
        # Flatten the facial plane around the eyes while retaining the temples.
        g = lambda px, pz, w, h: bell(q, z, px, pz, w, h)
        d += 7*g(36, -8, 21, 40) + 5*g(38, -23, 19, 14)
        d -= 5.5*g(self.eye, 0, 17, 10)
        d += 3.7*g(26, 15, 21, 7) - 1.6*g(48, -46, 16, 20)
        d += self.nose*(9*g(0, -14, 8, 26) + 7*g(0, -27, 8, 15)
                        + 10*g(0, -34, 9, 7) + 8*g(11, -37, 6, 5))
        d += 2.4*g(0, -41, 4, 5) + 1.4*g(4, -48, 2.4, 7)
        d += 3*g(0, -59, 24, 12) + 2*g(0, -92, 18, 10) - 1.6*g(0, -78, 15, 4)
        return d

    def skull(self, shape, cut):
        a = np.linspace(-pi, pi, 161)[None, :]
        z = np.linspace(-108, 119, 136)[:, None]
        w, f, b = np.moveaxis(self.section(z), -1, 0)
        x = w*sin(a)
        d = (f-b)*.5 + (f+b)*.5*cos(a)
        blend = np.clip(cos(a)*3, 0, 1)
        d += blend*(self.depth(x, z)-d)
        q = np.abs(x)
        cheek = bell(q, z, 39, -28, 19, 14) + .65*bell(q, z, 0, -35, 15, 10)
        socket = bell(q, z, self.eye, 2, 22, 13)
        color = self.skin*(1 + blend[..., None]*(cheek[..., None]*[.08,-.16,-.11]
                          - socket[..., None]*[.29,.36,.29]))
        shape.patch(xyz(x, -d, z), color, SKIN, uv=(a*66, z), loop=True)
        for side in (-1, 1):
            shape.oval((side*69, 1, -12), (11, 13, 30), self.skin*.86, SKIN, rotate(12), 24)
            shape.oval((side*76, -2, -10), (5, 8, 19), self.skin*[.68,.44,.38], SKIN, rotate(12))
            shape.oval((side*77, -6, -14), (4, 5, 10), self.skin*.75, SKIN)
            # Curved nostril opening on the underside of the nose.
            u = np.linspace(-1, 1, 17)
            zz = -39.2 + .6*u + .55*(1-u*u) + np.linspace(-1, 1, 5)[:, None]*1.05*np.sqrt(1-u*u)
            xx = side*(8.8+u*3.65)
            shape.patch(xyz(xx, -self.depth(xx, zz)-.34, zz), self.skin*.16, INK, flip=side<0)
        if cut != "none":
            self.haircut(shape, cut)

    def haircut(self, shape, cut):
        # A swept cap with a peaked hairline, temple points and individual ridges.
        a = np.linspace(-pi, pi, 241)[None, :]
        t = np.linspace(0, .999, 46)[:, None]
        long = cut == "bun"
        edge = 58 - 14*sin(a)**2 - 48*np.clip((abs(a)-.55)/.76, 0, 1)
        edge -= 52*np.clip((abs(a)-1.42)/1.17, 0, 1)+4*exp(-(a/.19)**2)
        edge += 2*sin(7*a)+.36*sin(31*a)
        phi = np.arcsin(np.clip((edge-5)/121, -.99, .99))
        phi = phi+(pi/2-phi)*t
        waves = a + (.65 if long else .94)*t + .059*sin(a*5+3*t)
        ridges = sin(waves*34 + 1.6*sin(11*waves)) + .42*sin(79*waves)
        thick = (3+7*sin(t*pi/2)**2 + .66*ridges)
        if not long:
            thick += 13*exp(-((a-.23)/.93)**2)*sin(t*pi)**.75
        w = np.maximum(80*cos(phi), self.section(np.clip(5+121*sin(phi), -108,119))[..., 0])
        x = (w+thick*(1-t))*sin(a) - (5 if long else 16)*t
        y = 10 - (99+thick)*cos(phi)*cos(a) + (22 if long else 10)*t
        z = 5 + (121+thick*(1-t)+6*t)*sin(phi)
        # Keep the hairline embedded in the forehead.
        y -= np.maximum(0, self.depth(x, np.clip(z,-107,118.8))+y+1.0)*np.clip(cos(a)*3,0,1)
        color = self.hair*(1+.28*ridges[..., None])
        shape.patch(xyz(x, y, z), color, HAIR, uv=(waves*83, t*160), loop=True)
        # Fine side locks start under the cap and taper at the cheek.
        for side in (-1,1):
            u = np.linspace(0,1,23)[:,None]
            v = np.linspace(-1,1,9)
            for i in range(5):
                x = side*(51+22*sin(u*2.1)+i*.82)
                y = -56 + 34*u + (3.9-i*.53)*v*(1-u**2) + 3.1*i
                z = 40 - (76-7*i)*u
                shape.patch(xyz(x+side*(1-v*v),y,z), self.hair*(.76+.12*i), HAIR,
                            uv=(v*4,u*100), flip=side>0)
        if long:
            shape.oval((0, 101, 80), (55, 47, 52), self.hair, HAIR, steps=40)
            for i in range(15):
                shape.oval((35*sin(i*2*pi/15), 106, 80+34*cos(i*2*pi/15)),
                           (18, 42, 24), self.hair*(.8+.22*sin(i)), HAIR,
                           rotate(0, 360*i/15, 9))

    def expression(self, shape, blink, gaze, smile, brow):
        for side in (-1, 1):
            self.eyelids(shape, side, blink, gaze, brow)
        u = np.linspace(-1, 1, 49)
        x = u*self.mouth*(1+.12*smile)
        seam = -62 + .7*exp(-((abs(u)-.29)/.23)**2) + 7*u*u*smile
        seam -= .45*exp(-(u/.19)**2)
        t = np.linspace(0, 1, 10)[:, None]
        for sign in (-1, 1):
            h = (5.2 + 1.85*exp(-((abs(u)-.27)/.19)**2)) if sign>0 else 8.1
            z = seam + sign*(.46+h*t)*(1-u*u)
            bump = (.55 + (4.6 if sign<0 else 3.6)*sin(.52+2.6*t))*(1-u*u)
            d = self.depth(x,z) + bump
            color = self.skin*[.88,.43,.59]*(.65+.35*t[...,None])
            shape.patch(xyz(x, -d, z), color, LIP, flip=sign<0)
        z = seam + (t*2-1)*.85*(1-u*u)
        shape.patch(xyz(x,-self.depth(x,z)-2.75*(1-u*u)-.1,z), self.skin*.084, INK)

    def eyelids(self, shape, side, blink, gaze, brow):
        u = np.linspace(-1, 1, 41)
        t = np.linspace(0, 1, 9)[:, None]
        x = side*(self.eye + self.eye_width*u)
        lift = 1+.57*self.style
        arc = np.maximum(0, 1-u*u)**.83
        low = 1.3*u - 4.2*arc*lift
        high = low + (1-blink)*arc*lift*(9.8-.65*u)
        iris = 6.35*lift
        # A convex eye patch clipped exactly to the two moving lid margins.
        def depth(z):
            return self.depth(x,z)+(.7+arc*(6.0-.038*(z/lift)**2))
        # Keep a fixed topology when closed. The lash margin covers the seam.
        z = low + t*np.maximum(high-low,.001)
        shape.patch(xyz(x,-depth(z),z), self.eyes, EYE, flip=side<0,
                    uv=((x-side*self.eye)/iris-gaze[0]+.09*side, z/iris-.095-gaze[1]))
        for sign, margin in ((1,high),(-1,low)):
            z = margin + sign*t*(8.8+2*self.style)*(.48+.52*arc)
            d = (1-t)*depth(margin)+t*(self.depth(x,z)-.6) + sin(pi*t)*1.2
            tint = (1 - .31*(1-t) - (.4 if sign>0 else .10)*exp(-((t-.56)/.13)**2))
            shape.patch(xyz(x,-d,z), self.skin*tint[...,None], SKIN, flip=side*sign<0)
            z = margin + sign*(t-.19)*(.39 if sign<0 else 1.38)*(1.2-.73*u*u)
            color = self.hair*.35 if sign>0 else self.skin*.43
            shape.patch(xyz(x,-depth(margin)-.27-.28*t,z), color, INK, flip=side*sign<0)
        # Upper lashes fan out and rotate down with the moving eyelid.
        q = np.linspace(0,1,5)[:,None]
        lash = (3.8+1.7*u)*arc**.45
        tip = high + q*q*lash*(.8-1.38*blink)
        root = depth(high)
        xx = x + side*q*lash*(.45+.4*u)
        lashes = xyz(xx,-root-.45-lash*q,tip)[:,4:40]
        shape.ribbons(lashes, .16*(1-q), self.hair*.38)
        xx = side*(self.eye + 21*u)
        zz = 16 + self.brow + 4.2*brow + 4*sin((u+.82)*2.2) - 2.4*u
        zz = zz + (t-.5)*(4.9+1.5*self.style)*(1-u*.31)*np.maximum(0,1-u**4)**.5
        shape.patch(xyz(xx,-self.depth(xx,zz)-.65,zz), self.hair*.78, HAIR,
                    uv=(xx+zz*.6, zz), flip=side<0)


@lru_cache(maxsize=6)
def portrait(seed, jaw, style, skin, hair, eyes, cut):
    face = Face(seed, jaw, style, skin, hair, eyes)
    piece = Sculpt()
    face.skull(piece, cut)
    return face, piece
