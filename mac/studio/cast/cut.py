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


def tailor(w,m,j,head):
    S,E,W = human.ARM(m)
    b,skin = m["build"],w["skin"]
    wear = w["wear"]
    seams = {}
    count = (48,28,16,6)[j]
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
        tri.append(t.astype("u4",copy=False)+size)
        size += len(p)

    def patch(p,*args,**kw):
        t = indices(*p.shape[:2])
        if "n" not in kw and np.allclose(p[:,0],p[:,-1],atol=.001):
            n = clay.normals(p.reshape(-1,3),t.reshape(-1,3)).reshape(p.shape)
            n[:,0] = n[:,-1] = norm(n[:,0]+n[:,-1])
            kw["n"] = n.reshape(-1,3)
        add(p,t,*args,**kw)

    def cord(line,r,c,bone):
        line = np.asarray(line)
        along = norm(np.gradient(line,axis=0))
        across = norm(np.cross(along,[.23,.44,1]))
        a = np.linspace(0,2*np.pi,(9,6,4,4)[j])[:,None]
        patch(line[:,None]+r*(np.cos(a)*across[:,None]+np.sin(a)*np.cross(along,across)[:,None]),c,bone,-6)

    def tube(pos,bone,q,steps=count,angle=0):
        # Height, radius, front and back of each ring in the resting pose.
        a = np.linspace(0,2*np.pi,steps+1)[None,:]+angle
        z,r,f,h,x = np.array(pos).T[:,:,None]
        if gap:=q.get("gap"):
            if len(gap)!=len(pos): raise Problem("wear.gap","Give one angle from the front for each row")
            edge = np.radians(gap)[:,None]
            a = edge+(1-edge/np.pi)*a
        p = xyz(x+r*np.sin(a),(h+f)/2-(h-f)*.5*np.cos(a),z)
        if q.get("on") in ("head","neck"):
            if q["on"]=="head":
                p *= [m["width"],m["depth"],1+.58*(m["forehead"]-1)]
            else: p *= [1+.35*(b-1),1+.24*(b-1),1]
            if "trim" in q or q["on"]=="neck":
                if j<2:
                    from scipy.interpolate import PchipInterpolator
                    p = PchipInterpolator(np.arange(len(p)),p)(np.linspace(0,len(p)-1,4*len(p)-3))
                z = p[:,:,2]
                a = np.arctan2(p[:,:,0],.8-p[:,:,1])%(2*np.pi)
                fold = np.sin(5*a+.29*z)+.65*np.sin(11*a-.39*z)
                loose = around(-z,1,9)
                p[:,:,:2] *= 1+((.009+.061*loose)*fold)[:,:,None]
                z += (.09+.65*loose)*fold+.5*np.cos(a)
                if brim:=q.get("brim"):
                    u = np.linspace(-1,1,steps+1)
                    line = xyz(8*u,-9.5+4*u*u,3.8-1.85*u*u)
                    lip = line+xyz(0,-brim*(1-u**4),-1+.45*u*u)
                    patch(attach(np.stack((line,lip,lip+[0,0,.36],line+[0,0,.36]))),q.get("color","color"),bone)
        if q.get("on"):
            p = attach(p)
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
            k,shade = -9,np.ones_like(z)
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
        z = np.linspace(low,top,max(4,int((top-low)/(1.25,2.35,5,14)[j])))[:,None]
        if j>=2 and top>=135:
            # Keep a ring at the shoulder even on a long coat.
            z = np.unique(np.r_[z[:,0],np.arange(top-3,max(low,top-14),-3)])[:,None]
        a = np.linspace(0,2*np.pi,count+1)[None,:]
        mat = cloth(q)
        ease = q.get("ease",1.05)+mat.get("thickness",.24)+layer*.48
        flare = np.clip((91-z)/max(1,91-low),0,1)*q.get("flare",1.5)
        u,width,f,h = np.array(human.trunk(m)).T
        r,f,h = (np.interp(z,u,v) for v in (width,f,h))
        # Cut across the clavicle. The sleeve cap ends at this slope.
        loose = np.clip(ease*.28,0,.85)
        r += ease*.67+flare*.64+loose*np.maximum(0,16*b-r)
        r = np.where(z>126,np.interp(z,[126,132,135,137,140],[np.interp(126,u,width)+ease,S[0]+.2+ease*.47,S[0]+.15+ease*.33,S[0]-1,6.2]),r)
        f -= ease*.78+flare*.48+np.interp(z,[82,103,119,126,136,140],[1,0,1.3+2*m["bust"],1.5,1.1,1])
        h += ease*.7+flare*.45
        high = around(z,136,8)
        f -= high*(1.25+.4*m["male"])
        h += high*1.25
        loose = np.clip((93-z)/20,0,1)
        r += loose*(17.4*b-np.interp(79,u,width))
        f -= loose*3.4
        h += loose*1.7
        gap = q.get("opening",0)
        if gap:
            edge = np.arcsin(np.clip((gap*.5+np.maximum(0,z-118)*.21)/r,0,.84))
            a = edge+a*(1-edge/np.pi)+np.radians(q.get("side",0))
        stress = (np.sin(11*a+.08*z)+.44*np.cos(16*a-.21*z))*(.41+flare*.12)
        stress += np.cos(.86*z+3*np.sin(a))*np.exp(-((z-104)/7)**2)+np.sin(z+4*a)*np.exp(-((z-126)/6)**2)*np.sin(a)**4
        fold = stress*(1-.81*around(z,127,11))*q.get("folds",.84)*(1-mat.get("stiff",.35))
        drop = q.get("neck",2)
        neck = np.maximum(0,np.cos(a))**2*drop*around(z,138-drop*.5,4+drop)
        p = xyz((r+fold)*np.sin(a),(h+f)*.5-((h-f)*.5+fold)*np.cos(a),z-neck+.12*np.sin(5*a+.16*z))
        p[:,:,1] -= (.8*m["bust"]*np.exp(-((abs(p[:,:,0])-6)/5)**2-((z-121)/7)**2)+
                     (5*m["belly"]+5*max(0,w["waist"]-1))*np.exp(-((z-103)/11)**2))*np.maximum(0,np.cos(a))
        if top>=135:
            p[:,:,2] += 1.05*around(z,136,6)*np.sin(a)**2
            if not gap:
                # Turn the knit in to meet the neck instead of leaving the shoulder ellipse open.
                rim = p[-1]
                rim[:,0] = (4.8+.48*m["male"]+.09*drop)*np.sin(a[-1])
                rim[:,1] = 1.6-(5.1+.4*m["male"]+.23*drop)*np.cos(a[-1])
            seams[id(q)] = (p,size)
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
            under[:,:,2] -= 2.5*(path[0,:,0]*(1-path[0,:,0])*4)*around(inner[:,:1,2],137,6)
            if layer==0 and len(under)>1: patch(under,"#e8dfcf",trunk)
            if j<3:
                for side in (0,-1):
                    line = p[:,side]
                    dx = np.interp(z[:,0],[110,127,130,138],[1.1,5,2,4])*(1+2*side)
                    patch(np.stack((line,line+xyz(.32*np.sign(dx),-.45,0),line+xyz(dx,-1.1,.45)),1)[:,::1+2*side],q.get("color","color"),trunk,shade=1.28)
        if belt:=q.get("belt"):
            # The belt keeps its width even when it fits between two rows.
            if low<99+belt and top>99:
                inside = z[(z>99)&(z<99+belt)]
                at = np.interp(np.r_[99,inside,99+belt],z[:,0],np.arange(len(z)))
                i = np.minimum(at.astype(int),len(p)-2)
                band = p[i]+(p[i+1]-p[i])*(at-i)[:,None,None]
                patch(band*[1.064,1.083,1],"#533428",trunk,-6)
        if collar:=q.get("collar"):
            theta = np.linspace(.52,2*np.pi-.52,count+1)[None,:]
            high = np.array([0,.88,1,.93,.04,.04,.93])[:,None]
            radius = np.array([6,6.3,6.65,7,9.8,9.48,6.72])[:,None]
            patch(xyz(radius*np.sin(theta),1-radius*1.23*np.cos(theta),139+collar*high-3*np.cos(theta)**3),
                  q.get("color","color"),1,shade=1.13)
        if j<3:
            for at in np.linspace(max(low+5,92),118,q.get("buttons",0)):
                x,y,z0 = p[np.argmin(abs(z-at)),0]
                theta = np.linspace(0,2*np.pi,(17,10,6)[j])[None,:]
                r = np.array([.03,.68,.78,.78,.68,.03])[:,None]
                depth = np.array([0,.04,.1,.33,.39,.42])[:,None]
                patch(xyz(x+1+r*np.cos(theta),y-.55-depth,z0+r*np.sin(theta)),"#946945",trunk,-6)
            if q.get("pockets"):
                for sign in (-1,1):
                    idx = np.arange(1,max(3,count//8))*sign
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

    ties = []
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
                if not arm: cut = max(cut,shoes["shoe"]-(2 if q is bare else .55))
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
                    x -= np.maximum(0,z-133)*.52
                    radius *= 1-.89*around(z,136,4)
                elif q is not bare:
                    radius = np.maximum(radius,4.9*b+ease*.64+.48*stress)
                p = xyz(x*sign+radius*np.sin(a),y-radius*np.cos(a)*(1+.29*around(z,69,25)*(not arm)),z)
                if arm and q is not bare and j<2:
                    # Sew the cap to the bodice along an oval from the armpit to the shoulder.
                    cloth_,offset = seams[id(q)]
                    u = np.sin(a[0])*sign
                    v = np.cos(a[0])
                    mid = np.argmax(sign*cloth_[:,:,0],axis=1)
                    line = np.argmin(abs(cloth_[:,0,2,None]-(130+7.3*u)),axis=0)
                    col = np.clip(mid[line]-sign*np.rint(count*.09*v).astype(int),0,count)
                    edge = cloth_[line,col]
                    rise = np.clip((z-122)/16,0,1)
                    bend = np.sin(rise*np.pi*.5)
                    outer = p[np.argmin(abs(z-124))].copy()
                    outer[:,0] -= sign*(.95+.4*ease)
                    outer[:,2] = 124
                    center = outer*(np.cos(rise*np.pi*.5)[:,:,None])+edge*(1-np.cos(rise*np.pi*.5)[:,:,None])
                    center[:,:,2] = 124+(edge[:,2]-124)*bend
                    p += np.clip(rise*4,0,1)[:,:,None]*(center-p)
                    cap = size+np.arange(p.size//3).reshape(p.shape[:2])[-max(3,int(len(p)*14/(top-cut))):].T
                    ties.append((cap,offset+line*(count+1)+col))
                if not arm:
                    p[:,:,:2] *= 1-.105*around(z[:,:,None],85,12)
                start = size
                fabric(p,bind,q,a,stress if q is not bare else 0)
                if j<2 and q is not bare:
                    pin = .12+.86*around(z,top-10,14)
                    pin[-1] = 1
                    panels.append((start,size,q,limb,np.broadcast_to(pin,p.shape[:2]),True,size))
            if arm:
                v,t = carving("hand",j)
                M = [sign,1,1]*human.WRIST(m).T
                hand = v[:,:3].copy()
                x,y,z = hand.T
                grip = max((g["grip"] for g in wear if g.get("on")==side+"hand" and "grip" in g),default=0)
                # Roll about the knuckles and then the middle joint. Leave the thumb in opposition.
                free = around(4-x,0,1)
                x += .09*x*free*around(-z,12,6)
                for pivot,depth,angle in ((-12,-.9,55),(-8.4,.25,54)):
                    u = np.radians(-angle*grip)*free*around(pivot-z,0,2)
                    y[:],z[:] = depth+(y-depth)*np.cos(u)-(z-pivot)*np.sin(u),pivot+(y-depth)*np.sin(u)+(z-pivot)*np.cos(u)
                y -= (1-free)*abs(grip)*around(-z,6,4)
                add(hand@M+W*[sign,1,1],t[::sign],w.get("gloves",bare["color"]),5+off,-6 if prosthesis or "gloves" in w else v[:,9])
            else:
                ankle = sign*(7.7+.52*(m["hips"]-1))
                def shoe(x,y,z):
                    return np.column_stack((np.full(len(z),8+off),7+off+2*(y<-7),np.where(y<-7,around(-y,9,4),around(z,11,8))))
                height = shoes["shoe"]
                sole,heel = shoes.get("sole",1.65 if height else 0),shoes.get("heel",.85 if height else 0)
                dye,rubber = shoes.get("color","#413234"),shoes.get("rubber","#292329")
                def lift(y): return heel*around(y,-4,10)+.8*around(-y,15,4)**2
                a = np.linspace(0,2*np.pi,max(8,count//2)+1)[None]
                y = np.array([7.1,6.4,5,2,0,-4,-8,-11,-14,-16,-17.5,-18])[:,None]
                r = np.array([.1,2.4,3.4,3.95,3.8,3.86,4.5,4.8,4.6,3.8,2.3,.1])[:,None]
                if sole:
                    x = ankle+(r+.35)*np.sin(a)
                    patch(xyz(x,y,lift(y)+sole*(.5-.5*np.tanh(4*np.cos(a)))),rubber,shoe,-6)
                    if heel: tube([[0,3.3,0,6,ankle],[heel,3.65,-1,6.6,ankle],[heel+.4,3.5,-1,6.6,ankle]],shoe,dict(color=rubber),len(a[0])-1)
                top = np.interp(y,[-18,-16,-12,-9,-4,0,5,7.1],[.4,3.6,4.35,5,7.2,7,6,.5])
                if not height: top = top*around(y,-13,5)
                patch(xyz(ankle+r*np.sin(a),y,lift(y)+sole*.63+top*(.5-.5*np.cos(a))),dye if height else bare["color"],shoe,-6 if height else -9)
                if height:
                    tube([[z+heel,r,f,h,ankle] for z,r,f,h in [(4,3.95,-6,6.8),(7,4,-4.9,6.6),(height,4.55,-3.7,6.4),(height+.32,4.15,-3.2,6),(height-1,3.6,-2.8,5)]],shoe,shoes,len(a[0])-1)
                elif j<3:
                    for i in range(5):
                        x = ankle+sign*(i*1.62-3)
                        tube([[sole+z,r*(1-.085*i),f+i*.45,-10,x] for z,r,f in [(0,.4,-16),(1.18,1.06,-18),(2.2,.73,-17.4),(2.65,.1,-15)]],shoe,skincloth,8)
                if j<3:
                    for at in shoes.get("straps",[]):
                        patch(xyz(ankle+4.6*np.sin(a),at+np.array([[-1],[1]]),sole+lift(at)+3-3.35*np.cos(a)),dye,shoe,-6)
                    if shoes.get("laces"):
                        for i in range(4):
                            for d in (-1,1):
                                x = np.linspace(-2.25,2.25,5)
                                h = -11.6+i*1.75+d*.34*x
                                cord(xyz(ankle+x,h,sole*.63+lift(h)+np.interp(h,y[::-1,0],top[::-1,0])+.13-.075*x*x+.07*d),.125,shoes.get("rubber","#937d66"),shoe)
    from .skin import face,comb
    face(w,m,head,add)
    hair = comb(w,m,head,add)
    if w["hair"].get("braid"):
        length = w["hair"].get("length",24)
        ring = np.linspace(0,2*np.pi,(10,8,6,4)[j]+1)
        t = np.linspace(0,1,(46,22,10,6)[j])[:,None]
        for strand in range(3):
            twist = strand*2*np.pi/3+length*.47*t
            r = 1.43*(1-.72*t**3)
            start = size
            patch(xyz((1.35*np.cos(twist)+np.sin(ring))*r,10+6*t+r*(.56*np.sin(2*twist)-np.cos(ring)),157-length*t)[::-1],"hair",2,-3)
            if j<2:
                pin = np.broadcast_to(.015+.985*around(t[::-1],.14,-.21),(len(t),len(ring)))
                panels.append((start,size,dict(made=dict(stiff=.55)),f"braid{strand}",pin,True,size))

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
        if not any(k in q for k in ("rows","shape","sculpture","cord","lens")): continue
        if q.get("on") not in anchors:
            raise Problem("who.wear.on","Attach to "+", ".join(anchors))
        bone,at = anchors[q["on"]]
        if "swing" in q:
            if bone!=19: raise Problem("who.wear","Use swing on ground, or turn the joint with pose")
            swing += 1
            bone = swing
        R = rotate(*q.get("turn",[0,0,0])).T
        def attach(p):
            p = p@R+np.asarray(q.get("offset",0))
            if "grip" in q:
                return (p@human.WRIST(m).T+W)*[1 if q["on"]=="left_hand" else -1,1,1]
            return p+at
        c = q.get("color","accent")
        if "cord" in q: cord(attach(np.asarray(q["cord"])),q.get("radius",.45),c,bone)
        if "lens" in q:
            rx,rz = q["lens"]
            r = q.get("radius",.15)
            theta = np.linspace(0,2*np.pi,count+1)
            for sign in (-1,1):
                x = 3.35*m["spacing"]+rx*np.sin(theta)
                rim = xyz(sign*x,-10.45*m["depth"]+.042*x*x,rz*np.cos(theta))
                cord(attach(rim),r,c,bone)
                if j<2:
                    glass = rim.mean(0)+np.array([0,-.38,0])
                    patch(attach(np.stack((rim,np.broadcast_to(glass,rim.shape)))),c,bone,-7.35)
                cord(attach(np.array([rim[count//4],[sign*7.4,-6,.3],[sign*7.7,0,.7],[sign*7.6,2,-.3]])),r,c,bone)
                cord(attach(np.array([[0,-11*m["depth"],.6],rim[3*count//4+1]])),r,c,bone)
        if "rows" in q: tube([[*r,0][:5] for r in q["rows"]],bone,q)
        if "shape" in q or "sculpture" in q:
            from ..direct import primitive
            from .. import sculpture
            parts = sculpture.load(q["sculpture"]).meshes.values() if "sculpture" in q else [primitive(q["shape"],0,None,q.get("tube",.06))]
            for part in parts:
                scale = np.asarray(q.get("scale",1))
                if np.any(scale<=0): raise Problem("who.wear.scale","Use a positive scale, such as 0.3")
                p = attach(part.positions*scale*100)
                add(p,getattr(part,"corners",np.arange(len(p))),q.get("color","accent"),bone,-6,n=None if "grip" in q else norm(part.normals/scale)@R)
    v = np.vstack(rows).astype("f4")
    bare = (v[:,12]<-8.5)&(v[:,12]>-9.6)
    if skin.get("made") in MATTER: v[bare,12] = -33-MATTER.index(skin["made"])
    elif head<3:
        s = human.complexion(v[bare][:,[6,7,8,13,14,12]],v[bare,:3]*100,v[bare,3:6],m)
        v[bare,6:9],v[bare,13:15],v[bare,12] = s[:,:3],s[:,3:5],s[:,5]
    else: v[bare,12] = -1
    return v,np.concatenate(tri).astype("u4"),panels,ties,hair


def around(z,h,d): return np.clip(.5+(z-h)/d,0,1)
