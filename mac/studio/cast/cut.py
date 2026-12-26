"""Cut rings across a limb or the trunk. Keep the edges and joint weights at every distance."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import clay, human
from ..sculpt import pigment, indices, xyz, rotate, norm
from .people import CLOTH, row
from ..schema import MATTER, Problem


@lru_cache(None)
def carving(name,j):
    with np.load(Path(__file__).with_name(name+".npz")) as f:
        return f[f"v{j}"],f[f"t{j}"].astype("u4")


def cloth(q):
    mat = q.get("made","linen")
    if isinstance(mat,str) and mat in MATTER and mat not in CLOTH: return dict(surface=mat)
    return row(mat,CLOTH)


def colour(c):
    if not isinstance(c,str): return c
    if c.startswith("#"): return pigment(c)
    if c not in ("color","trousers","accent","hair"): raise Problem("wear.color","Write #rrggbb or color, trousers, accent or hair")
    return [-1-("color","trousers","accent","hair").index(c),1,0]


def tailor(w,m,j):
    S,E,W = human.ARM(m)
    b,skin = m["build"],w["skin"]
    wear = w["wear"]
    close = j==0
    count = (48,28,10,6)[j]
    rows,tri,size,panels = [],[],0,[]
    def add(p,t,c,bone,k=-5,uv=None,n=None,shade=1):
        nonlocal size
        p = p.reshape(-1,3)
        t = t.ravel()
        if n is None: n = clay.normals(p,t.reshape(-1,3))
        x,y,z = p.T
        if uv is None: uv = np.column_stack((x+.37*y,z-.57*y))*10
        if isinstance(bone,int): bind = np.tile([bone,bone,0],(len(p),1))
        elif callable(bone): bind = bone(x,y,z)
        else:
            a,f,g = bone
            mix = np.interp(z,f,range(len(f)))
            r = np.minimum(mix.astype(int),len(f)-2)
            bind = np.column_stack((np.take(g,r),np.take(g,r+1),mix-r))
        rgb = np.broadcast_to(colour(c),p.shape).copy().astype("f4")
        shade = np.broadcast_to(shade,(len(p),))
        dye = rgb[:,0]<0
        rgb[~dye] *= shade[~dye,None]
        rgb[dye,1] *= shade[dye]
        rows.append(np.column_stack((p*.01,n,rgb,bind,np.broadcast_to(k,x.shape),uv.reshape(-1,2))))
        tri.append(t+size)
        size += len(p)

    def patch(p,*args,**kw):
        t = indices(*p.shape[:2])
        if "n" not in kw and np.allclose(p[:,0],p[:,-1],atol=.001):
            n = clay.normals(p.reshape(-1,3),t.reshape(-1,3)).reshape(p.shape)
            n[:,0] = n[:,-1] = norm(n[:,0]+n[:,-1])
            kw["n"] = n.reshape(-1,3)
        add(p,t,*args,**kw)

    def tube(pos,bone,q,steps=count,angle=0):
        # Height, radius, front and back of each ring in the resting pose.
        a = np.linspace(0,2*np.pi,steps+1)[None,:]+angle
        z,r,f,h,x = np.array(pos).T[:,:,None]
        p = xyz(x+r*np.sin(a),(h+f)/2-(h-f)*.5*np.cos(a),z)
        if q.get("on"):
            p = p @ rotate(*q.get("turn",[0,0,0])).T+anchors[q["on"]][1]+np.asarray(q.get("offset",0))
        fabric(p,bone,q,a)
        if q.get("mirror"): fabric(p[:,::-1]*[-1,1,1],bone,q,a)

    def fabric(p,bone,q,a,stress=0):
        z = p[:,:,2]
        mat = cloth(q)
        shine = mat.get("shine",.08)
        k = -5-.1*round(4*shine)-.01*round(mat.get("rib",0)*8)
        c = q.get("color","color")
        # The warp runs the length of the panel, even after the knee bends.
        r = np.ptp(p[:,:,0],axis=1).mean()*.5
        uv = np.stack(np.broadcast_arrays(a*r,z-z[0]),2)*10
        shade = 1+.13*stress-.34*(z-z[0]<q.get("hem",1.1))-.17*(np.abs(np.cos(a))*r<q.get("seams",.55))
        if stripes:=q.get("stripes"):
            shade += .33*np.cos(z*np.pi/stripes)
        if mat.get("weave"): uv *= 2/mat["weave"]
        if q is skincloth:
            k,shade = -1,np.ones_like(z)
        if "surface" in mat:
            k = -33-MATTER.index(mat["surface"])
            c = q.get("color","#ffffff")
        if "colors" in mat:
            # A print follows the warp. Sample broad bands of dye at the vertices.
            colours = np.array([pigment(v) for v in mat["colors"]])
            u,v = uv.reshape(-1,2).T*.034/mat.get("scale",1)
            phase = .5+.48*np.sin(u+np.sin(v)*3+mat.get("veins",.4)*np.sin(4*v))
            c = np.stack([np.interp(phase,np.linspace(0,1,len(t)),t) for t in colours.T],1)
        patch(p,c,bone,k,uv,shade=shade.ravel())

    skincloth = dict(color=skin["color"],made=skin.get("made","linen"),hem=0,seams=0)
    trunk = (False,[88,119],[0,1])
    anchors = dict(head=(2,[0,0,156.8]),neck=(1,[0,0,139]),chest=(1,[0,0,120]),waist=(0,[0,0,96]),ground=(19,[0,0,0]))
    for sign,side,off in ((1,"left_",0),(-1,"right_",7)):
        for suffix,i,p in (("hand",5,W+[0,0,-8]),("elbow",4,E),("shoulder",3,S),("foot",8,[8,0,6]),("knee",7,[8,0,46])):
            anchors[side+suffix] = (i+off,np.multiply(p,[sign,1,1]))

    body = [q for q in wear if "length" in q and "span" not in q]
    pants = [q for q in wear if "legs" in q]
    shoes = next(q for q in reversed(wear) if "shoe" in q)
    hem = min((q.get("top",140)-q["length"] for q in body),default=140)
    for layer,q in enumerate(body):
        top = q.get("top",140)
        low = top-q["length"]
        z = np.linspace(low,top,max(4,int((top-low)/(1.25,2.35,8,14)[j])))[:,None]
        a = np.linspace(0,2*np.pi,count+1)[None,:]
        mat = cloth(q)
        ease = q.get("ease",1.05)+mat.get("thickness",.24)+layer*.48
        flare = np.clip((91-z)/max(1,91-low),0,1)*q.get("flare",1.5)
        u,width,f,h = np.array(human.trunk(m)).T
        r,f,h = (np.interp(z,u,v) for v in (width,f,h))
        # Cut across the clavicle. The sleeve cap ends at this slope.
        loose = np.clip(ease*.28,0,.85)
        r += ease*.67+flare*.64+loose*np.maximum(0,16*b-r)
        r = np.where(z>126,np.interp(z,[126,132,135,137,140],[np.interp(126,u,width)+ease,S[0]+1+ease*.52,S[0]+ease*.45,S[0]-3,6.5]),r)
        f -= ease*.78+flare*.48+np.interp(z,[82,103,119,126,136,140],[1,0,1.3+2*m["bust"],1.5,1.1,1])
        h += ease*.7+flare*.45
        loose = np.clip((93-z)/20,0,1)
        r += loose*(17.4*b-np.interp(79,u,width))
        f -= loose*3.4
        h += loose*1.7
        gap = q.get("opening",0)
        if gap:
            edge = np.arcsin(np.clip((gap*.5+np.maximum(0,z-118)*.32)/r,0,.94))
            a = edge+a*(1-edge/np.pi)+np.radians(q.get("side",0))
        stress = (np.sin(11*a+.08*z)+.44*np.cos(16*a-.21*z))*(.41+flare*.12)
        stress += np.cos(.86*z+3*np.sin(a))*np.exp(-((z-104)/7)**2)+np.sin(z+4*a)*np.exp(-((z-126)/6)**2)*np.sin(a)**4
        fold = stress*q.get("folds",.84)*(1-mat.get("stiff",.35))
        neck = np.maximum(0,np.cos(a))**2*q.get("neck",2)*around(z,137,6)
        p = xyz((r+fold)*np.sin(a),(h+f)*.5-((h-f)*.5+fold)*np.cos(a),z-neck+.12*np.sin(5*a+.16*z))
        start = size
        fabric(p,trunk,q,a,stress)
        end = size
        if j<2:
            # Return the cloth inside the neckline and under the hem.
            for edge in (p[0],p[-1]):
                patch(np.stack((edge*[.95,.91,1]+[0,0,-.55],edge)),q.get("color","color"),trunk,shade=.74)
        if gap:
            path = np.linspace(0,1,max(3,count//4))[None,:,None]
            inner = p[z[:,0]>=max(low,81)]
            under = inner[:,:1]*(1-path)+inner[:, -1:]*path
            under[:,:,1] += .15
            if layer==0 and len(under)>1: patch(under,"#e8dfcf",trunk)
            if j<2:
                for side in (0,-1):
                    line = p[:,side]
                    dx = np.interp(z[:,0],[110,127,130,138],[1.1,5,2,4])*(1+2*side)
                    patch(np.stack((line,line+xyz(.32*np.sign(dx),-.45,0),line+xyz(dx,-1.1,.45)),1)[:,::1+2*side],q.get("color","color"),trunk,shade=1.28)
        if belt:=q.get("belt"):
            band = p[np.argmin(abs(z-99)):np.argmin(abs(z-99-belt))+1]
            if len(band)>1: patch(band*[1.064,1.083,1],"#533428",trunk,-6)
        if collar:=q.get("collar"):
            theta = np.linspace(.52,2*np.pi-.52,count+1)[None,:]
            high = np.array([0,.88,1,.93,.04])[:,None]
            radius = np.array([6,6.3,6.65,7,9.8])[:,None]
            patch(xyz(radius*np.sin(theta),1-radius*1.23*np.cos(theta),139+collar*high-3*np.cos(theta)**3),
                  q.get("color","color"),1,shade=1.13)
        if j<2:
            for at in np.linspace(max(low+5,92),118,q.get("buttons",0)):
                x,y,z0 = p[np.argmin(abs(z-at)),0]
                tube([[z0+d,.87*width,y-.6*width,y+.15*width,x] for d,width in ((-.9,.1),(0,1),(.9,.1))],trunk,dict(color="#a78350",made="plate"),8)
            if q.get("pockets"):
                for sign in (-1,1):
                    idx = np.arange(1,max(4,count//9))*sign
                    pocket = p[(z[:,0]>97)&(z[:,0]<110)][:,idx].copy()
                    if len(pocket)>1:
                        pocket[:,:,1] -= .62
                        patch(pocket,q.get("color","color"),trunk,shade=1.28)

        if j<3:
            pin = .105+.79*around(z,128,17)
            pin = pin*(1-loose)+loose*(.023+.023*mat.get("stiff",.35))
            if q.get("belt"): pin[abs(z-99)<2] = .75
            pin[-1] = 1
            panels.append((start,end,q,"body",np.broadcast_to(pin,p.shape[:2]),not gap,size))

    # Neck, shoulder line and any skin left between garments.
    start = max((q.get("top",140)-q.get("neck",2) for q in body),default=88)
    tube([[z,r*b,f*b,h*b,0] for z,r,f,h in human.trunk(m) if z>start-9 and z<132]+
         [[130,S[0]-.6,-8*b,9*b,0],[134,S[0],-5,8,0],[136,S[0]-2,-4,7,0],[139,7,-3.6,6.7,0],[141,5,-3.7,6.7,0],[150,4.8,-4,6,0],[154,4,-4,5,0]],(False,[88,112,141,150],[0,1,1,2]),skincloth)
    for sign,side,off in ((1,"left_",0),(-1,"right_",7)):
        for arm in (True,False):
            limb = side+("arm" if arm else "leg")
            if limb in w.get("missing",[]): continue
            prosthesis = w.get("prosthesis",{}).get(limb)
            bare = dict(color=prosthesis,made="plate") if prosthesis else skincloth
            if arm:
                bind = (False,[82,86,100,113,128,139],[5+off,4+off,4+off,3+off,3+off,1])
                layers = [(140-q.get("sleeve",56),q) for q in body if q.get("top",140)>=135 and q.get("sleeve",56)]
                high,low = 138,81
                profile = [81,85,94,101,107,116,124,132,136,139,140]
                width = [2.55,2.85,3.5,4,3.65,4.25,4.7,4.9,3.5,.2,.1]
            else:
                bind = (False,[7,12,39,53,81,94],[8+off,7+off,7+off,6+off,6+off,0])
                layers = [(94-q["legs"],q) for q in pants]
                high,low = (94 if pants and j<2 else min(95,hem+4)),6
                profile = [6,12,21,32,39,47,56,67,77,87,94]
                width = [3.2,3.1,4.1,5.5,4.8,4.9,6,7.5,8.1,8.6,7.8]
            for cut,q in [(low,bare),*layers]:
                top = min(high,min((v+3 for v,_ in layers),default=high)) if q is bare else high
                if not arm: cut = max(cut,shoes["shoe"]-3)
                if cut>=top: continue
                z = np.linspace(cut,top,max(4,int((top-cut)/(1.25,2,9,18)[j])))[:,None]
                a = np.linspace(0,2*np.pi,(20,12,7,5)[j]+1)[None,:]
                if arm:
                    x,y = (np.interp(z,[W[2],E[2],S[2]],[l,k,i]) for i,k,l in zip(S[:2],E[:2],W[:2]))
                else:
                    x = np.interp(z,[8,46,87],[7.7,8.1,8.6])+.52*(m["hips"]-1)
                    y = np.interp(z,[8,32,47,87],[1.5,2.6,.1,.8])
                stress = np.cos(1.46*z+2*np.sin(a)+.74*np.cos(a*3))*np.exp(-((z-(107 if arm else 46))/9)**2)
                stress += np.sin(z+.7*np.sin(a*3))*np.exp(-((z-cut)/6)**2)+.37*np.sin(a*7+.23*z)
                ease = 0 if q is bare else q.get("ease",1.45)*.72+cloth(q).get("thickness",.32)
                radius = np.interp(z,profile,width)*b+ease*(1+.29*stress*(1-cloth(q).get("stiff",.35)))
                if arm:
                    x -= np.maximum(0,z-133)*.75
                    radius *= 1-.89*around(z,136,4)
                elif q is not bare:
                    radius = np.maximum(radius,4.9*b+ease*.64+.48*stress)
                p = xyz(x*sign+radius*np.sin(a),y-radius*np.cos(a)*(1+.29*around(z,69,25)*(not arm)),z)
                if not arm:
                    p[:,:,:2] *= 1-.105*around(z[:,:,None],85,12)
                start = size
                fabric(p,bind,q,a,stress if q is not bare else 0)
                if j<2 and q is not bare:
                    pin = .12+.59*around(z,top-7,14)
                    pin[-1] = 1
                    panels.append((start,size,q,limb,np.broadcast_to(pin,p.shape[:2]),True,size))
            if arm:
                v,t = carving("hand",0 if j<2 else j)
                M = [sign,1,1]*human.WRIST(m).T
                add(v[:,:3]@M+W*[sign,1,1],t[::sign],w.get("gloves",bare["color"]),5+off,-6 if prosthesis or "gloves" in w else -1,n=v[:,3:6]@M)
            else:
                ankle = 7.7+.52*(m["hips"]-1)
                def shoe(x,y,z):
                    toe = around(-y,9,4)
                    return np.column_stack((np.full(len(z),8+off),7+off+2*(y<-7),np.where(y<-7,toe,around(z,11,8))))
                tube([[z,r,f,h,sign*ankle] for z,r,f,h in [(0,.01,-4,-3.99),(0,4.3,-17,7),(1.8,4.65,-17.5,7.4)]],shoe,dict(color="#272025"),count//2)
                tube([[z,r,f,h,sign*ankle] for z,r,f,h in [(1.65,4.6,-17.4,7.4),(4,4.5,-17,7),(5.3,4.3,-14,6.6),(8,4,-5,6),(shoes["shoe"],5,-4,7)]],shoe,shoes,count//2)
                if j<2 and shoes.get("laces"):
                    patch(xyz(np.array([[-2.5,2.5]])+sign*ankle,np.array([[-13],[-6],[-4]]),np.array([[5.8],[8],[10]])),shoes.get("color","trousers"),shoe,-6,shade=1.5)
                    for i in range(4):
                        patch(xyz(np.array([[-2,2],[-2,2]])+sign*ankle,-12+2*i+np.array([[0],[.5]]),6.3+.57*i), "#c9bca7",shoe)
    face(w,j,add,patch,panels,lambda:size)
    swing = 19
    for q in wear:
        if "span" in q:
            from .drape import mantle
            p,_ = mantle(q)
            start = size
            patch(p+[0,11,135]+np.asarray(q.get("offset",0)),q.get("color","accent"),1)
            pin = np.full(p.shape[:2],.001)
            pin[0] = 1
            panels.append((start,size,q,"cape",pin,False,size))
        if not any(k in q for k in ("rows","shape","sculpture")): continue
        if q.get("on") not in anchors:
            raise Problem("who.wear.on","Attach to "+", ".join(anchors))
        bone,at = anchors[q["on"]]
        if "swing" in q:
            if bone!=19: raise Problem("who.wear","Use swing on ground, or turn the joint with pose")
            swing += 1
            bone = swing
        if "rows" in q: tube([[*r,0][:5] for r in q["rows"]],bone,q)
        if "shape" in q or "sculpture" in q:
            from ..direct import primitive
            from .. import sculpture
            parts = sculpture.load(q["sculpture"]).meshes.values() if "sculpture" in q else [primitive(q["shape"],0,None,q.get("tube",.06))]
            for part in parts:
                R = rotate(*q.get("turn",[0,0,0])).T
                scale = np.asarray(q.get("scale",1))
                if np.any(scale<=0): raise Problem("who.wear.scale","Use a positive scale, such as 0.3")
                p = (part.positions*scale*100)@R+at+np.asarray(q.get("offset",0))
                add(p,getattr(part,"corners",np.arange(len(p))),q.get("color","accent"),bone,-6,n=norm(part.normals/scale)@R)
    return np.vstack(rows).astype("f4"),np.concatenate(tri).astype("u4"),panels


def face(w,j,add,patch,panels,size):
    skin,hair,m = w["skin"],w["hair"],w.get("face",{})
    v,t = carving(f"face{int(w['male']>.5)+2*int(w['age']>=58)}",j)
    p = v[:,:3].copy()
    x,y,z = p.T
    seed = w["seed"]
    young = np.clip((17-w["age"])/14,0,1)
    old = np.clip((w["age"]-47)/33,0,1)
    jaw,lips,brow0 = np.random.default_rng(seed).uniform(-1,1,3)
    cheek = np.exp(-((abs(x)-3.6)/2)**2-((z+3.8)/2)**2)*(y<-4)
    x += np.sign(x)*cheek*(.43*young-.22*old+.14*jaw)
    y += cheek*(.23*old-.64*young)
    z += np.minimum(z+2,0)*(.055*jaw-.19*young+.035*old)
    lip = np.exp(-((z+6.4)/1.26)**2-(x/2.8)**4)*(y<-7)
    z += lip*(abs(x)*(.13*w.get("mood",0)+.091*lips)-.07)
    y -= lip*(.15*lips-.12*old)
    z += .24*brow0*np.exp(-((z-2.4)/1.4)**2)*(y<-6)
    x *= 1+(m.get("jaw",.92+.04*(seed%5))-1)*around(-z,6,5)+(m.get("cheeks",1.06-.04*(seed%4))-1)*around(abs(x),4,3)
    y += (m.get("nose",.86+.05*(seed%6))-1)*np.minimum(0,y+9)*around(z,-4,1)
    z += skin.get("ears",0)*around(abs(x),6,1.5)*around(z,1,3)
    rgb = pigment(skin["color"])*v[:,6:9]
    rgb *= (1-.37*np.exp(-((abs(x)-3.12)**2/4+z*z/1.6))*(y<-5))[:,None]
    brow = np.exp(-((z-1.72+.14*(abs(x)-3.24)**2)/.36)**2-((abs(x)-3.15)/1.82)**6)*(y<-4)
    rgb *= (1-.95*brow)[:,None]
    for mark in skin.get("paint",[]):
        d = np.linalg.norm((p-mark["at"])/mark["size"],axis=1)
        rgb += (pigment(mark["color"])-rgb)*np.clip((1-d)*6,0,1)[:,None]
    k = np.where(v[:,9]<-9.1,-2,-1-.4*skin.get("freckles",.18))
    if skin.get("made") in MATTER: k = -33-MATTER.index(skin["made"])
    if hair.get("length",8):
        rgb = human.scalp(np.column_stack((rgb,np.zeros_like(rgb))),p,[.035,.027,.025],(0,0,0),.65)[:,:3]
    add(p+[0,0,156.8],t,rgb,2,k,n=v[:,3:6])
    if j<2:
        a = np.linspace(0,2*np.pi,21 if not j else 10)[None,:]
        r = np.linspace(.001,1.45,9 if not j else 4)[:,None]
        for sign in (-1,1):
            eye = xyz(r*np.cos(a),-np.sqrt(1.46**2-r*r),r*np.sin(a))
            patch(eye+[sign*3.12,-6.95,156.8],m.get("eyes","#493528"),2,-4,eye[:,:,[0,2]]/.59,n=norm(eye).reshape(-1,3))
            for line,d in (([[1.2,1.45],[2.7,1.85],[3.9,1.9],[5,1.4]],.42),(human.EYE[:7],.11)):
                u,h = np.array(line).T
                f = np.interp(u,[1.2,2,3,4,5],[-9.6,-9.35,-9,-8.4,-7])
                if d<.2: f = -7-np.sqrt(np.maximum(.05,1.54**2-(u-3.12)**2-h*h))
                patch(xyz(sign*u,f,h+156.8+np.array([[0],[d]]))[:,::sign],"#36201c",2,-3)
    length = hair.get("length",8)
    trim = min([q["trim"] for q in w["wear"] if "trim" in q]+[20])
    if length and trim:
        a = np.linspace(0,2*np.pi,(128,72,14,9)[j]+1)[None,:]
        u = np.linspace(0,1,(28,18,7,5)[j])[:,None]
        front = np.cos(a)
        fall = np.clip((.78-front)*1.8,0,1)
        long = max(0,length-10)*fall*(1-hair.get("shaved",0))
        if hair.get("braid"):
            long *= 0
            ring = np.linspace(0,2*np.pi,(10,8,6,4)[j]+1)
            t = np.linspace(0,1,(46,22,10,6)[j])[:,None]
            for strand in range(3):
                twist = strand*2*np.pi/3+length*.47*t
                r = 1.43*(1-.72*t**3)
                start = size()
                patch(xyz((1.35*np.cos(twist)+np.sin(ring))*r,10+6*t+r*(.56*np.sin(2*twist)-np.cos(ring)),157-length*t)[::-1],"hair",2,-3)
                if j<2:
                    pin = np.broadcast_to(.015+.985*around(t[::-1],.14,-.21),(len(t),len(ring)))
                    panels.append((start,size(),dict(made=dict(stiff=.55)),f"braid{strand}",pin,True,size()))
        line = np.interp(np.degrees(np.arccos(front)),*human.LINE.T)
        part = np.radians(hair.get("part",-17))
        div = np.exp(-((np.sin(a-part))/.088)**2)*np.maximum(front,0)
        end = np.arccos(np.clip((line-3.1)/9.2,-1,1))
        angle = np.minimum((1-u)*(end+long/9),end)
        tip = np.maximum(0,(1-u)*long-u*end*9)
        z = 3.1+9.2*np.cos(angle)-tip
        z += (.26*np.sin(19*a)+.18*np.sin(41*a+1))*(1-u)**3*(1+fall)
        curl = hair.get("curl",.3)
        phi = a+.47*u**1.3+.032*np.sin(6*a+u*12)+curl*.12*np.sin(z*(.32+.65*curl)+a*3)
        ripple = .46*np.sin(a*14+z*.13)+.21*np.sin(27*a)+.16*np.sin(43*a+u*6)
        rad = np.maximum(np.sin(angle),around(angle,1.79,.42)*.95)*(1+min(10,length)*.011+.092*ripple-.065*div)
        rad += np.maximum(0,-z-5)*.017+.087*fall*np.exp(-((z-1)/4)**2)
        p = xyz(7.58*rad*np.sin(phi)+np.sin(part)*2*u**3,-9.65*rad*np.cos(phi)+.34+.13*tip,
                np.minimum(trim,z-.65*div)+156.8)
        uv = np.stack(np.broadcast_arrays(a*84,z*10),2)
        start = size()
        patch(p,"hair",2,-3,uv,shade=(.83+.49*ripple-.21*div).ravel())
        end = size()
        if j<2:
            locks = p[:,::2].copy()
            locks[:,:,:2] *= 1.025
            locks[0,:,2] -= .48+.41*np.sin(a[0,::2]*23)
            locks[0,:,0] += .48*np.sin(a[0,::2]*31)
            width = np.array([.12,.075,.012])*(.21+np.sin(u*np.pi)**.55)[:,:,None]
            strip = np.stack((locks-width,locks+width),2).transpose(1,0,2,3)
            add(strip,indices(len(p),2,strips=strip.shape[0]),"hair",2,-3)
            if long.max()>0:
                pin = 1-.983*around(tip,6,9)
                panels.append((start,end,dict(made=dict(stiff=.18)),"hair",pin,True,size()))
    if beard:=hair.get("beard"):
        a = np.linspace(-1.52,1.52,(25,13,7,5)[j])[None,:]
        u = np.linspace(0,1,6)[:,None]
        patch(xyz((4+2*u)*np.sin(a),-(7+2*u)*np.cos(a)-.8,145-beard+(4+beard+7*np.sin(a)**2)*u),"hair",2,-3)


def around(z,h,d): return np.clip(.5+(z-h)/d,0,1)
