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
        self.tilt = rng.uniform(.35,1.45)
        self.arch = rng.uniform(2.4,4.1)
        self.asymmetry = rng.uniform(-.7,.7)
        self.lip = rng.uniform(.83,1.07)
        # Sections give half-width and front/back depth, from chin to crown.
        rows = np.array([
            [-108, 1, 68, -66], [-105, 17, 79, -46], [-98, 29, 84, -11],
            [-87, 40+6*jaw, 83, 21], [-70, 53+6*jaw, 85, 48],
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
        d -= 7.1*g(self.eye, 1, 18, 11)
        d += 4.2*g(25, 14, 21, 8) - 2.4*g(48, -46, 16, 20)
        d += .95*g(31,-9,15,3.4) - .8*g(24,-12,13,3.2)
        d += self.nose*(9*g(0, -14, 8, 26) + 7*g(0, -27, 8, 15)
                        + 10*g(0, -34, 9, 7) + 8*g(11, -37, 6, 5))
        d += 2.4*g(0, -41, 4, 5) + 1.05*g(4, -48, 2.4, 7)
        d -= 1.3*g(16,-38,2.7,5.2)+.7*g(0,-48,2.3,6)
        d -= .9*g(18-.52*(z+42),-50,3.9,12)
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
        # Cache the rest surface and a cheek displacement, then derive fresh
        # normals from the expression instead of shading a fixed mask.
        self.rest = xyz(x,-d,z)
        lift = blend*bell(q,z,39,-29,16,15)
        fold = blend*bell(q,z,22-.5*(z+47),-49,3.6,11)
        self.cheeks = xyz(.65*np.sign(x)*lift,-2.7*lift+.82*fold,3.5*lift)
        self.complexion = color*(1-.14*blend[...,None]*bell(q,z,24,-9,13,5)[...,None])
        self.uv = (a*66,z)
        for side in (-1, 1):
            shape.oval((side*69, 1, -12), (11, 13, 30), self.skin*.86, SKIN, rotate(12), 24)
            shape.oval((side*76, -2, -10), (5, 8, 19), self.skin*[.68,.44,.38], SKIN, rotate(12))
            shape.oval((side*77, -6, -14), (4, 5, 10), self.skin*.75, SKIN)
            # Curved nostril opening on the underside of the nose.
            u = np.linspace(-1, 1, 17)
            v = np.linspace(-1,1,7)[:,None]
            zz = -39.2 + .85*u + .67*(1-u*u) + v*1.25*np.sqrt(1-u*u)
            xx = side*(8.8+u*3.65)
            shade = .08+.51*(u*u+v*v*(1-u*u))**2
            shape.patch(xyz(xx, -self.depth(xx, zz)-.34, zz), self.skin*shade[...,None], INK, flip=side<0)
        if cut != "none":
            self.haircut(shape, cut)

    def haircut(self, shape, cut):
        # A swept cap with a peaked hairline, temple points and individual ridges.
        a = np.linspace(-pi, pi, 241)[None, :]
        t = np.linspace(0, .999, 46)[:, None]
        long = cut == "bun"
        edge = 58 - 14*sin(a)**2 - 48*np.clip((abs(a)-.55)/.76, 0, 1)
        edge -= 52*np.clip((abs(a)-1.42)/1.17, 0, 1)+4*exp(-(a/.19)**2)
        edge += 2*sin(7*a)+.65*sin(31*a)+.42*sin(71*a)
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
        # The lateral sweep can pull the cap through one temple. Keep each
        # section outside the actual skull ellipse, including the far side.
        width, front, back = np.moveaxis(self.section(np.clip(z,-108,119)), -1, 0)
        center = (back-front)*.5
        radius = np.hypot(x/(width+2), (y-center)/((front+back)*.5+2))
        expand = np.maximum(1,1/np.maximum(radius,.01))
        x *= expand
        y = center+(y-center)*expand
        # Keep the hairline embedded in the forehead.
        y -= np.maximum(0, self.depth(x, np.clip(z,-107,118.8))+y+1.0)*np.clip(cos(a)*3,0,1)
        color = self.hair*(1+.28*ridges[..., None])
        shape.patch(xyz(x, y, z), color, HAIR, uv=(waves*83, t*160), loop=True)
        # Taper wisps into the forehead along the same direction as the cap.
        start = np.arange(79,162)
        hairline = xyz(x[0,start],y[0,start],z[0,start])
        curl = np.linspace(0,1,6)[:,None]
        px = hairline[:,0]+curl*(1.2+1.1*sin(5.4*start))
        pz = hairline[:,2]-curl**1.2*(.7+1.45*sin(7.2*start)**2)
        py = np.minimum(hairline[:,1]-.5,-self.depth(px,pz)-.45)
        shape.ribbons(xyz(px,py,pz),.34*(1-curl),self.hair*.9)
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

    @lru_cache(maxsize=6)
    def cheek_surface(self, smile):
        surface = Sculpt()
        surface.patch(self.rest+self.cheeks*smile,self.complexion,SKIN,uv=self.uv,loop=True)
        return surface.parts[0]

    def expression(self, shape, blink, gaze, smile, brow):
        shape.parts.append(self.cheek_surface(smile))
        for side in (-1, 1):
            self.eyelids(shape, side, blink, gaze, brow, smile)
        u = np.linspace(-1, 1, 49)
        x = u*self.mouth*(1+.12*smile)
        seam = -62 + .7*exp(-((abs(u)-.29)/.23)**2) + 6*u*u*smile
        seam -= .45*exp(-(u/.19)**2) + self.asymmetry*u
        t = np.linspace(0, 1, 10)[:, None]
        for sign in (-1, 1):
            h = (5.2 + 1.85*exp(-((abs(u)-.27)/.19)**2)) if sign>0 else 8.1
            z = seam + sign*(.38+h*t*self.lip*(1-.14*smile))*(1-u*u)
            bump = (.36 + (4.4 if sign<0 else 3.3)*sin(.52+2.6*t))*(1-u*u)
            d = self.depth(x,z) + bump
            tint = self.skin*[.97,.48,.56]*(.56+.44*t[...,None])
            color = tint+(self.skin-tint)*t[...,None]**5*.77
            shape.patch(xyz(x, -d, z), color, LIP, flip=sign<0)
        z = seam + (t*2-1)*.85*(1-u*u)
        shape.patch(xyz(x,-self.depth(x,z)-2.75*(1-u*u)-.1,z), self.skin*.084, INK)

    def eyelids(self, shape, side, blink, gaze, brow, smile):
        u = np.linspace(-1, 1, 41)
        t = np.linspace(0, 1, 9)[:, None]
        x = side*(self.eye + self.eye_width*u)
        lift = 1+.57*self.style
        arc = np.maximum(0, 1-u*u)**.83
        # Both eyelids meet over the convex globe. The upper lid follows
        # vertical gaze and the cheek narrows the opening during a smile.
        axis = self.tilt*u+.32*side*self.asymmetry
        low = axis + arc*lift*(-3.7-.56*u+.95*max(0,smile)+.65*blink+.82*gaze[1])
        high = axis + arc*lift*(5.35-1.16*u+2.7*gaze[1]+.46*brow-.42*smile)
        high = low+(high-low)*(1-blink)
        iris = 5.93*lift
        # A convex eye patch clipped exactly to the two moving lid margins.
        def depth(z):
            return self.depth(x,z)+(.7+arc*(5.7-.047*(z/lift)**2))
        # Keep a fixed topology when closed. The lash margin covers the seam.
        z = low + t*np.maximum(high-low,.001)
        shading = (.97-.43*t**4-.23*(1-t)**5)*(1-.39*u**4)
        # Pack lid occlusion in the fractional part of the surface marker.
        shape.patch(xyz(x,-depth(z),z), self.eyes, EYE-.45*(1-shading), flip=side<0,
                    uv=((x-side*self.eye)/iris-gaze[0]+.08*side, z/iris-.12-gaze[1]))
        for sign, margin in ((1,high),(-1,low)):
            z = margin + sign*t*(8.8+2*self.style)*(.48+.52*arc)
            crease = exp(-((t-.56)/.13)**2)*arc
            d = (1-t)*depth(margin)+t*(self.depth(x,z)-.6)+sin(pi*t)*1.1
            d -= (.8 if sign>0 else .27)*crease
            tint = 1-.24*(1-t)-(.26 if sign>0 else .10)*crease
            shape.patch(xyz(x,-d,z), self.skin*tint[...,None], SKIN, flip=side*sign<0)
            z = margin + sign*(t-.19)*(.49 if sign<0 else .86)*(1.2-.73*u*u)
            color = self.hair*.58 if sign>0 else self.skin*[.84,.54,.57]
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
        zz = 15+self.brow+4.2*brow+self.arch*sin((u+.65)*2.2)-1.75*u+side*self.asymmetry
        zz = zz + (t-.5)*(4.7+1.5*self.style)*(1-u*.36)*np.maximum(0,1-u**4)**.5
        feather = np.clip(.095+.68*(2*t-1)**4+.57*u**8+.055*sin(u*91-t*4+sin(u*40)),0,1)
        shade = self.hair*.83+(self.skin-self.hair*.83)*feather[...,None]
        shape.patch(xyz(xx,-self.depth(xx,zz)-.65,zz), shade, HAIR,
                    uv=(xx+zz*.6, zz), flip=side<0)


@lru_cache(maxsize=6)
def portrait(seed, jaw, style, skin, hair, eyes, cut):
    face = Face(seed, jaw, style, skin, hair, eyes)
    piece = Sculpt()
    face.skull(piece, cut)
    return face, piece
