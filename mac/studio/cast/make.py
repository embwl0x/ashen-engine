"""From the checkout root: PYTHONPATH=mac .venv-metal/bin/python -m studio.cast.make [numbers...]"""
from pathlib import Path
import sys
import numpy as np

from .. import clay, human, sculpture
from ..sculpt import pigment, indices

from . import PEOPLE, DOTS, cluster, cells, locks


def pattern(i):
    _,age,build,waist,skin,_,cut,_ = PEOPLE[i]
    male = i%2
    m = dict(male=male, age=(age-20)/60, build=build, waist=waist, shoulders=.9+.1*male+.4*(build-1),
             hips=.98+.2*(waist-1), full=np.clip(2*build-1.65,0,1), nose=.88+.055*(i%6), jaw=.89+.04*(i%5),
             lips=1+.12*(i%4), cheeks=1.12-.04*(i%4))
    doc = sculpture.merge(sculpture.PERSON,dict(measures=m,skin=dict(color="#"+skin),
        jeans={"from":"shorts" if cut in ("tank","shorts","dress","skirt") else "jeans"},
        shirt={"from":"tank" if cut in ("tank","dress") else "shirt"}))[0]
    return sculpture.expand(doc)


def dress(i,parts,m):
    *_,length,cut,extras = PEOPLE[i]
    c = sculpture.clay(parts,m)
    body = c.raw("skin",finest=.24)
    yield "skin",body
    if length:
        tied = [0,10.2,158] if "tail" in extras else None
        hair = human.hair(c,body,np.ones(3),count=6500,length=length,sweep=.35+.16*(i%5),
                          volume=1+.18*(i%4),wave=.15+.31*((i+3)%4),ponytail=tied)
        yield "hair",locks(hair.positions[::2]*100)
    for k in ("jeans","shirt"):
        if k=="shirt" and cut not in ("dress","tee","tank","shorts","skirt"): continue
        if k=="jeans" and cut in ("dress","skirt"): continue
        yield k,c.worn(k,["skin"],weave=1.24,slack=1.045 if k=="jeans" else 1.035,stiff=2,gap=.42,steps=540)[:4]
    yield "shoes",c.raw("shoes",finest=.34)


def clothes(m,cut,extras):
    """The outer layers and the things one carries. All lengths in cm."""
    S,E,W = human.ARM(m)
    b = m["build"]
    def ball(at,size,**q): return dict(add="ball",at=at,size=size,**q)
    def box(at,size,r,**q): return dict(add="block",at=at,size=size,round=r,**q)
    def line(*path,**q): return dict(add="limb",path=path,**q)
    def piece(k,*strokes):
        return k,clay.Clay({k:dict(strokes=strokes)}).raw(k,finest=.42)
    yield piece("eyes",ball([3.12,-7,156.8],[1.26,1.33,1.22],mirror=True))
    yield piece("brows",line([1.2,-8.6,158.45,.32],[3.6,-8.1,158.9,.45],[5.4,-6.6,158.6,.21],mirror=True))
    if cut in ("jacket","coat","suit","work","hoodie","shirt"):
        hood = cut=="hoodie"
        yield piece("sleeve",line([*S,5.2],[*(S+(E-S)*.5),5.6*b],[*E,5*b],[*(E*.6+W*.4),4.9*b],[*W,3.6],mirror=True))
        if hood:
            yield piece("hood",ball([0,10,134],[14,8,11]),line([0,-6,137,3],[9,2,140,4],[6,11,139,6],mirror=True))
        if cut=="work":
            yield piece("pocket",box([9,-11.5*b,121],[4,.85,4.8],.6,mirror=True))
    if "cap" in extras or "beanie" in extras:
        cap = "cap" in extras
        yield piece("hat",ball([0,.7,164],[9.5,11.5,7.2 if cap else 9.4]),
            box([0,-10,161],[8,6,.74],.7,turn=[9,0,0]) if cap else ball([0,1,161],[9.8,11.1,3.4]))
    if "scarf" in extras or "veil" in extras:
        yield piece("scarf",ball([0,.5,142],[10.7,11,5]),line([4,-8,142,5],[7,-12,128,4],[8,-14,112,3.8],flat=[1,.55,1]))
    if "veil" in extras:
        yield piece("veil",dict(add="loft",rows=[[131,14,-1,14],[145,10,-6,12],[160,9,-10,11],[168,6,-8,8],[170,1,0,2]]),
                    dict(cut="ball",at=[0,-9,155],size=[6.5,7,9]))
    if "shades" in extras:
        yield piece("shades",box([3.45,-8.6,156.8],[2.95,.64,2.2],.6,mirror=True,turn=[0,0,13]),
                    line([0,-9.7,157,.31],[5.8,-8,157,.35],[7.7,.2,157,.32],mirror=True))
    if "beard" in extras:
        yield piece("beard",line([0,-8,146,3],[4,-6,148,2.2],[6,-3,151,1.5],[6.7,-2,155,.8],mirror=True))
    if "pack" in extras:
        yield piece("pack",box([0,18,117],[15,8,21],6),box([0,26,109],[12,3,10],2),
                    line([14,13,109,1.5],[15,-9,120,1.8],[11,-7,136,2],[12,2,140,2],[11,17,134,2],mirror=True))
    if "bag" in extras:
        x = W[0]+2
        yield piece("bag",box([x,0,54],[5,16,12],2),line([x,-10,64,.9],[x,-6,75,.8],[x,4,75,.8],[x,10,64,.9]))
    if "phone" in extras:
        yield piece("phone",box([W[0]-2,-5,75],[.7,3.6,7.4],.6,turn=[-17,0,-20]))


def mantle(m,cut,j):
    """Follow the sculptor's trunk. Keep the hem and the opening down the front on their own rows."""
    skirt = cut in ("skirt","dress")
    z,w,f,h = np.array(human.trunk(m)).T
    hem = dict(coat=53,jacket=87,hoodie=86,suit=78,work=81,shirt=86,skirt=55,dress=45)[cut]
    top = 101 if skirt else 142
    rows = np.linspace(hem,top,(17,9,4)[j])
    Z = rows[:,None]
    flare = np.clip((91-Z)/38,0,1)
    ease = (1.15 if cut in ("shirt","dress","skirt") else 2.3)+flare*(10 if skirt else 9)
    W,F,H = [np.interp(Z,z,v) for v in (w,f,h)]
    F -= 5*flare
    H += 3*flare
    W += ease+np.interp(Z,[90,105,125,133,136,139,142],[1,.5,1,17.2*m["shoulders"]-12,5,3,-1])
    F -= ease+np.interp(Z,[80,112,121,132,140],[.8,1,2.4,1,.4])
    H += ease
    opening = cut not in ("hoodie","dress","skirt")
    gap = np.interp(Z,[50,83,107,125,140],[4,4,4 if cut=="jacket" else .25,5,7]) if opening else 0
    angle = np.arcsin(np.minimum(.8,gap/W))
    a = angle+(np.pi-angle)*np.linspace(0,2,(37,21,9)[j])
    folds = .34*np.sin(11*a+.08*Z)+.18*np.sin(17*a-.07*Z)
    if skirt: folds *= 1+1.6*flare
    X = (W+folds)*np.sin(a)
    Y = (F+H)/2-((H-F)/2+folds)*np.cos(a)
    p = np.stack((X,Y,Z+.55*np.cos(4*a+.04*Z)),2)
    if not skirt: p[-1,:,2] -= 3.2*np.maximum(0,np.cos(a[-1]))
    def panel(k,p):
        t = indices(*p.shape[:2]).reshape(-1,3)
        p = p.reshape(-1,3)
        return k,p,clay.normals(p,t),np.ones_like(p),t.ravel()
    yield panel("skirt" if skirt else "outer",p)
    if opening:
        edge = p[:,0]
        across = np.linspace(-1,1,(7,5,2)[j])
        under = edge[:,None]*(across[:,None]*[1,0,0]+[0,1,1])
        under[:,:,1] += .35*np.cos(across*np.pi/2)
        yield panel("under",under)
        if not j:
            for side in (1,-1):
                lapel = np.stack((edge,edge+[.65,-.72,0],edge+np.column_stack((np.interp(rows,[105,129,131,138],[1,4,2,4]),np.full(len(rows),-.25),np.zeros(len(rows))))),1)
                yield panel("lapel",lapel[:,::side]*[side,1,1])
            if cut=="suit":
                tie = under[-5:,2:5].copy()
                tie[:,:,1] -= 1
                tie[:,:,0] = [-1.35,0,1.35]
                yield panel("tie",tie)


def tailor(i):
    _,age,_,_,_,length,cut,extras = PEOPLE[i]
    parts,m = pattern(i)
    S = human.ARM(m)[0]
    outer = cut in ("coat","jacket","suit","work","shirt","hoodie")
    pieces = []
    for k,(p,n,s,c) in (*dress(i,parts,m),*clothes(m,cut,extras)):
        x,y,z = p.T
        arm = np.abs(x)>np.interp(z,[86,106,135],[21,18,S[0]-2])
        if k=="hair" and ("cap" in extras or "beanie" in extras):
            c = c.reshape(-1,3)[(z[c.reshape(-1,3)]<161).any(1)]
            if "beanie" in extras: p[:,:2] *= .85
        if k=="jeans":
            if cut=="coat":
                c = c.reshape(-1,3)[(z[c.reshape(-1,3)]<60).any(1)]
                p[:,:2] *= 1-.15*np.clip((z[:,None]-45)/12,0,1)
            else:
                p[:,:2] *= 1-.095*np.clip((z[:,None]-75)/11,0,1)
        if k=="shirt":
            p[:,:2] *= 1+.065*np.clip((110-z[:,None])/20,0,1)
            if cut in ("skirt","dress"):
                p[:,:2] *= 1-.24*np.clip((108-z[:,None])/7,0,1)
                c = c.reshape(-1,3)[(z[c.reshape(-1,3)]>97).any(1)]
        if k=="skin":
            # Strip out covered skin. Leave a little under each cuff and hem.
            bare = cut in ("tank","dress")
            show = (z>(124 if bare else 136))&(np.abs(x)<(18 if bare else 7))
            show |= arm&(z<(89 if outer else 145 if bare else 125))
            show |= z>143
            show |= (z<(76 if cut in ("shorts","tank") else 57 if cut in ("dress","skirt") else 12))&(z>6)
            c = c.reshape(-1,3)[show[c.reshape(-1,3)].any(1)]
        if k=="skin" and cut in ("skirt","dress"):
            p[:,:2] *= 1-.14*np.clip((z[:,None]-42)/17,0,1)*(z[:,None]<65)
        pieces.append((k,p,n,s,c))
    data = {}
    for j,dot in enumerate(DOTS):
        rows,tri,size = [],[],0
        panels = list(mantle(m,cut,j)) if outer or cut in ("skirt","dress") else []
        for num,(k,p,n,s,c) in enumerate(pieces+panels):
            if j and k in ("eyes","brows","pocket"): continue
            step = cells(p,dot) if k=="skin" else dot*dict(eyes=.14,brows=.2,hair=.67,phone=.46,shades=.36,shoes=.7,sleeve=.84).get(k,1.)
            if num>=len(pieces): own,N,t = np.arange(len(p)),n,c
            else: own,N,t = cluster(p,n,c,step)
            if not len(t): continue
            q = p[own].copy()
            if j and k in ("skin","sleeve"): q += N*(.48 if j==1 else .87)
            x,y,z = q.T
            if k=="skin" and cut in ("tee","shorts","skirt"):
                q -= N*(np.clip((z-117)/5,0,1)*(np.abs(x)>15)*(1.2+j))[:,None]
            rgb = s[own,:3].copy()
            if k=="eyes": rgb[:] = np.where((np.hypot(np.abs(x)-3.12,z-156.8)<.72)[:,None],.008,.155)
            elif k=="skin":
                rgb *= (1-.45*np.exp(-((np.abs(x)-3.1)**2/5+(z-157)**2/2))*(y<-5))[:,None]
                if "tights" in extras: rgb[z<60] = pigment("#302831")
            elif k=="shoes":
                rgb[:] = pigment("#362825" if cut in ("suit","work","coat") else "#536379" if i%3==0 else "#b9b0a3")
                rgb[z<1.6] = .042 if cut in ("suit","work","coat") else .65
                z[z<1.5] = 0
            elif k in ("shades","phone","tie","pack","bag","brows","beard"):
                rgb[:] = pigment(dict(pack="#3a3936",bag="#6a3825",tie="#692d32",beard="#402c24" if age<60 else "#837a74").get(k,"#231d1e"))
            elif k=="under":
                rgb[:] = pigment("#e7dfce" if i!=0 else "#28262a")
                if cut!="jacket": rgb[z<95] = [-2,.8,0]
            else:
                dye = 4 if k=="hair" else 2 if k in ("jeans","skirt") and cut!="dress" else 3 if k in ("veil","scarf","hat") else 1
                shade = np.clip(rgb[:,0]*6,.55,1.7) if k=="jeans" else np.ones(len(q))
                if k in ("lapel","pocket"): shade *= 1.45
                if k=="hair":
                    q -= N*(1.37 if length<14 else .78)
                    shade *= .78+.25*np.sin(3*x+.36*z)+.16*np.cos(4*y)
                if k=="sleeve":
                    pleat = np.cos((z+.32*x)*1.51)*np.exp(-((z-107)/12)**2)
                    shade *= .94+.21*pleat
                    q += N*(.42*pleat)[:,None]
                if k=="hat": shade *= 1-.42*(z<162)
                if k=="outer":
                    shade *= 1-.23*np.exp(-((np.abs(x)-14)/3)**2)
                if k in ("shirt","outer","jeans","skirt"):
                    shade *= 1-.25*np.maximum(0,-N[:,2])
                rgb[:,0],rgb[:,1] = -dye,shade
            binds = bind(q,k,S)
            kind = -1 if k=="skin" else -3 if k in ("hair","beard","brows") else -6 if k in ("bag","shoes","phone") else -5
            rows.append(np.column_stack((q*.01,N,rgb,binds,np.full(len(q),kind))))
            tri.append(t+size)
            size += len(q)
        data[f"v{j}"] = np.vstack(rows).astype("f4")
        data[f"t{j}"] = np.concatenate(tri).astype("u2")
    print(i,*(len(data[f"t{j}"])//3 for j in range(3)),flush=True)
    np.savez_compressed(Path(__file__).with_name(f"{i}.npz"),**data)


def bind(q,k,S):
    """Blend between neighbouring joints, with a separate swing for free hems and locks."""
    x,y,z = q.T
    side = (x<0)*7
    w = np.zeros((len(q),19))
    rows = np.arange(len(q))
    around = lambda z,h,d: np.clip(.5+(z-h)/d,0,1)
    if k in ("hair","beard","brows","eyes","shades","hat","veil"):
        w[:,2] = 1
        if k=="hair":
            w[:,18] = np.clip((151-z)/26,0,1)
            w[:,2] -= w[:,18]
    elif k in ("bag","phone"): w[:,5] = 1
    elif k in ("jeans","shoes","skin","outer","shirt","sleeve","under","lapel"):
        arm = (np.abs(x)>np.interp(z,[86,106,135],[21,18,S[0]-2]))&(z>62)
        if k=="sleeve": arm[:] = True
        if k=="shirt": arm &= z>116
        if k in ("outer","lapel","under","jeans","shoes"): arm[:] = False
        leg = (z<91)&~arm if k in ("jeans","shoes","skin") else np.zeros(len(q),bool)
        head = around(z,144,10) if k=="skin" else 0
        hip = around(z,86,16)
        w[:,0] = np.where(leg,hip,1-around(z,92,30))*~arm
        w[:,2] = head
        w[:,1] = 1-w[:,0]-head
        a = np.where(arm,np.maximum(around(np.abs(x),S[0],8),1-around(z,127,14)) if k!="sleeve" else 1.,0)
        e,h = around(z,106,13),around(z,84,7)
        w[:,1] -= a
        w[rows,3+side],w[rows,4+side],w[rows,5+side] = a*e,a*(h-e),a*(1-h)
        a = leg*(1-hip)
        knee,ankle,toe = around(z,46,17),around(z,10,5),around(-y,9,7)
        w[:,1] -= a
        w[rows,6+side],w[rows,7+side] = a*knee,a*(ankle-knee)
        w[rows,8+side],w[rows,9+side] = a*(1-ankle)*(1-toe),a*(1-ankle)*toe
    else: w[:,1] = 1
    if k in ("skirt","outer","lapel","under"):
        hem = np.clip((91-z)/24,0,1)
        w *= (1-hem[:,None])
        # A thigh draws its side of the hem forward. The centre hangs freely.
        follows = .7*hem*np.clip(np.abs(x)/9,0,1)
        w[rows,6+side] = follows
        w[:,17] = hem-follows
    top = np.argsort(-w,axis=1)[:,:2]
    mix = w[rows,top[:,1]]/w[rows[:,None],top].sum(1)
    return np.column_stack((top,mix))


if __name__ == "__main__":
    for i in map(int,sys.argv[1:] or range(len(PEOPLE))): tailor(i)
