"""Cut panels in centimetres. Keep the grain, stitches and joint weights at every distance."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import clay, human
from ..sculpt import pigment, indices, xyz, rotate, norm
from .people import CLOTH, row
from ..schema import MATTER, Problem
from ..matter import recipe


@lru_cache(None)
def carving(name,j):
    with np.load(Path(__file__).with_name(name+".npz")) as f:
        return f[f"v{j}"],f[f"t{j}"].astype("u4")


def cloth(q):
    mat = q.get("made","linen")
    if isinstance(mat,str) and mat in MATTER and mat not in CLOTH: return dict(surface=mat)
    if isinstance(mat,dict) and (mat.get("like") in MATTER or "piece" in mat or "wish" in mat): return dict(surface=mat)
    cloth = row(mat,CLOTH)
    if cloth.get("weight",1)<=0: raise Problem("wear.made.weight","Give a positive weight, such as 1 for linen")
    return cloth


def colour(c):
    if not isinstance(c,str): return c
    if c.startswith("#"): return pigment(c)
    if c not in ("color","trousers","accent","hair"): raise Problem("wear.color","Write #rrggbb or color, trousers, accent or hair")
    return [-1-("color","trousers","accent","hair").index(c),1,0]


def body_form(m):
    """Surface, outward normal and arm joints in the fitting pose."""
    S,E,W = human.ARM(m)
    u,width,front,back = np.array(human.trunk(m)).T
    def surface(z,a):
        r,f,h = (np.interp(z,u,v) for v in (width,front,back))
        r = np.where(z>124,np.interp(z,[124,131,135,137,140],[np.interp(124,u,width),S[0],S[0],S[0]-2,5]),r)
        x,y = r*np.sin(a),(h+f)*.5-(h-f)*.5*np.cos(a)
        y -= np.maximum(0,np.cos(a))*((1+2*m["bust"])*np.exp(-((z-120)/8)**2)+
            (5*m["belly"]+5*max(0,m["waist"]-1))*np.exp(-((z-103)/11)**2))
        return xyz(x,y,z),norm(xyz(np.sin(a),-np.cos(a)*r*2/(h-f),0))
    return surface,S,E,W


def tailor(w,m,j,head):
    surface,S,E,W = body_form(m)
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
                p *= [m["width"],max(1,m["depth"]),1+.58*(m["forehead"]-1)]
            else: p *= [1+.35*(b-1),1+.24*(b-1),1]
            if "trim" in q or "brim" in q or q["on"]=="neck":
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
                    line = xyz(8.6*u,1-11*np.sqrt(1-.89*u*u),4.3-.54*u*u)
                    lip = line+xyz(0,-brim*(1-u**4),-1+.45*u*u)
                    patch(attach(np.stack((line,lip,lip+[0,0,.36],line+[0,0,.36]))),q.get("color","color"),bone)
        if q.get("on"):
            p = attach(p)
        fabric(p,bone,q,a)
        if q.get("mirror"): fabric(p[:,::-1]*[-1,1,1],bone,q,a)

    def fabric(p,bone,q,a,flat=None):
        z = p[:,:,2]
        mat = cloth(q)
        shine = mat.get("shine",.08)
        k = -5-.1*round(4*shine)-.01*round(mat.get("rib",0)*8)
        c = q.get("color","color")
        # The warp runs the length of the panel, even after the knee bends.
        r = np.ptp(p[:,:,0],axis=1).mean()*.5
        uv = np.stack(np.broadcast_arrays(a*r,z-z[0]),2)*10
        if flat is not None:
            uv = flat*10
            uv[:,:,0] = np.linspace(0,np.mean(uv[:,-1,0]-uv[:,0,0]),p.shape[1])
        shade = 1-.21*(abs(z-z[0])<q.get("hem",1.3))-.21*(np.abs(np.cos(a))*r<q.get("seams",.65))
        if "legs" in q:
            shade -= .23*(np.abs(np.sin(a))*r<q.get("seams",.65))
        if q.get("opening"): shade[:,[0,-1]] *= .62
        if stripes:=q.get("stripes"):
            shade += .33*np.cos(z*np.pi/stripes)
        if mat.get("weave"): uv *= 2/mat["weave"]
        if q is skincloth:
            k,shade = -9,np.ones_like(z)
        if "surface" in mat:
            k = -32-recipe(mat["surface"])
            c = q.get("color","#ffffff")
        if "colors" in mat:
            # A print follows the warp. Sample broad bands of dye at the vertices.
            colours = np.array([pigment(v) for v in mat["colors"]])
            u,v = uv.reshape(-1,2).T*.034/mat.get("scale",1)
            phase = .5+.48*np.sin(u+np.sin(v)*3+mat.get("veins",.4)*np.sin(4*v))
            c = np.stack([np.interp(phase,np.linspace(0,1,len(t)),t) for t in colours.T],1)
        patch(p,c,bone,k,uv,shade=np.maximum(.13,shade.ravel()))

    skincloth = dict(color=skin["color"],made=skin.get("made","linen"),hem=0,seams=0)
    trunk = (False,[88,119],[0,1])
    anchors = dict(head=(2,[0,0,156.8]),neck=(1,[0,0,139]),chest=(1,[0,0,120]),waist=(0,[0,0,96]),ground=(19,[0,0,0]))
    for sign,side,off in ((1,"left_",0),(-1,"right_",7)):
        for suffix,i,p in (("hand",5,W+[0,0,-8]),("elbow",4,E),("shoulder",3,S),("foot",8,[8,0,6]),("knee",7,[8,0,46])):
            anchors[side+suffix] = (i+off,np.multiply(p,[sign,1,1]))

    pitch = (1.02,2.2,4.4,14)[j]
    def cut_panel(p,flat,bone,q,angle,zone,pin,closed,**fit):
        start = size
        fabric(p,bone,q,angle,flat)
        panels.append((start,size,dict(q,_flat=flat*.01,**fit),zone,np.broadcast_to(pin,p.shape[:2]).copy(),closed,size))

    body = [q for q in wear if "length" in q and "span" not in q and "panels" not in q]
    pants = [q for q in wear if "legs" in q]
    shoes = next(q for q in reversed(wear) if "shoe" in q)
    hem = min((q.get("top",140)-q["length"] for q in body),default=140)
    for layer,q in enumerate(body):
        top = q.get("top",140)
        low = top-q["length"]
        tuck = [t["top"] for t in body[layer+1:] if t.get("top",140)<120] if top>=135 else []
        if tuck: low = max(low,max(tuck)-5)
        z = np.linspace(low,top,max(4,int((top-low)/pitch)+1))[:,None]
        if j>=2 and top>=135: z = np.unique(np.r_[z[:,0],np.arange(top-3,max(low,top-14),-3)])[:,None]
        mat,gap = cloth(q),q.get("opening",0)
        ease = q.get("ease",1.4)+mat.get("thickness",.24)+layer*.65
        loose = around(91-z,0,15)
        flare = np.clip((94-z)/max(1,94-low),0,1)*q.get("flare",1)
        edge = np.arcsin(np.clip((gap*.5+np.maximum(0,z-114)*.22)/16,0,.88)) if gap else 0
        a = edge+np.linspace(0,1,count+1)[None,:]*(2*np.pi-2*edge)+np.radians(q.get("side",0))
        if not gap: a += np.pi
        home,out = surface(z,a)
        drop = q.get("neck",2)
        # Cut across the shoulder from neck to acromion, then straight past the waist.
        room = ease+loose*2.85+flare*.53+around(107-z,0,12)*.65
        if tuck: room *= -.42+1.42*around(z,max(tuck)+4,8)
        p = home+room[:,:,None]*out
        if top>=135:
            p[:,:,1] -= around(z,136,5)*np.maximum(0,np.cos(a))*(1.35+.16*drop)
            p[:,:,2] -= drop*np.maximum(0,np.cos(a))**2*around(z,138-drop*.5,4+drop)
            rim = p[-1]
            rim[:,0] = (5.15+.48*m["male"]+.09*drop)*np.sin(a[-1])
            rim[:,1] = 1.6-(5.85+.4*m["male"]+.30*drop)*np.cos(a[-1])
            seams[id(q)] = (p,size)
        # Excess across the grain is gathered into the waist and across the shoulder blades.
        fullness = (.073*around(133-z,0,8)+.45*flare/(12+flare))*q.get("folds",1)
        pleats = q.get("pleats",0)
        if pleats:
            crease = 1-2*abs((a*pleats/np.pi)%2-1)
            p += out*(crease*flare*.17)[:,:,None]
        width = np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)*(1+fullness[:,0])
        length = np.linalg.norm(np.diff(p,axis=0),axis=2).mean(1)
        length = np.where(z[1:,0]<94,np.diff(z[:,0]),length)
        flat = xyz(width[:,None]*np.linspace(0,1,count+1),np.r_[0,(length*(1+.12*around(132-z[1:,0],0,8)*around(z[1:,0],99,8)*q.get("folds",1))).cumsum()][:,None],0)[:,:,:2]
        pin = (.009+.24*around(z,128,12))*(1-loose)+loose*.00045
        if pleats: pin += .046*loose
        if belt:=q.get("belt"): pin[abs(z-99-belt*.5)<=belt*.5+pitch*.5] = .8
        if low>77: pin = np.maximum(pin,.052+.29*bool(tuck)*around(105-z,0,8))
        if gap:
            pin = np.broadcast_to(pin,p.shape[:2]).copy()
            pin[:,[0,-1]] += .15*(1-pin[:,[0,-1]])*(1-loose)
        pin[-1] = 1
        cut_panel(p,flat,trunk,q,a,"body",pin,not gap,_space=(room*.005)*(1-loose)+loose*.5)
        if j<2:
            for edge in (p[0],p[-1]):
                patch(np.stack((edge*[.97,.95,1]+[0,0,-.45],edge)),q.get("color","color"),trunk,shade=.74)
        if gap:
            path = np.linspace(-1,1,max(3,count//4))[None,:,None]
            inner = p[z[:,0]>=max(low,84)]
            under = .5*(inner[:,:1]*(1-path)+inner[:, -1:]*(1+path))
            neck = around(inner[:,:1,2],135,7)
            under[:,:,0] *= 1.12
            under[:,:,1] += .76-neck*(2-2*path[:,:,0]**2)
            under[:,:,2] -= neck*(3-2*path[:,:,0]**2)
            if layer==0 and len(under)>1: patch(under,"#e8dfcf",trunk)
            if j<3:
                for side in (0,-1):
                    line = p[:,side]
                    dx = np.interp(z[:,0],[110,127,130,138],[1.1,5,2,4])*(1+2*side)
                    patch(np.stack((line,line+xyz(.32*np.sign(dx),-.45,0),line+xyz(dx,-1.1,.45)),1)[:,::1+2*side],q.get("color","color"),trunk,shade=1.28)
        belt = q.get("belt",0)
        if belt and low<99+belt and top>99:
            u = np.interp(np.r_[99,z[(z>99)&(z<99+belt)],99+belt],z[:,0],np.arange(len(z)))
            i = np.minimum(u.astype(int),len(p)-2)
            patch((p[i]+(p[i+1]-p[i])*(u-i)[:,None,None])*[1.064,1.083,1],"#533428",trunk,-6)
        if collar:=q.get("collar"):
            theta = np.linspace(.52,2*np.pi-.52,count+1)[None,:]
            high = np.array([0,.88,1,.93,.04,.04,.93])[:,None]
            radius = np.array([6,6.3,6.65,7,9.8,9.48,6.72])[:,None]
            patch(xyz(radius*np.sin(theta),1-radius*1.23*np.cos(theta),139+collar*high-3*np.cos(theta)**3),
                  q.get("color","color"),1,shade=1.13)
        if j<3:
            front = 0 if gap else count//2
            buttons = q.get("buttons",0)
            if buttons:
                theta = np.linspace(0,2*np.pi,(13,9,6)[j])[None,:]
                r = np.array([.65,.75,.66,.02])[:,None]
                for at in np.linspace(max(low+6,87),117,buttons):
                    x,y,h = [np.interp(at,z[:,0],v) for v in p[:,front].T]
                    patch(xyz(x+1.65+r*np.cos(theta),y-.64-np.array([[0],[.34],[.48],[.48]]),h+r*np.sin(theta)),q.get("buttonsColor","#473533"),trunk,-6)
            for i in range(q.get("pockets",0)):
                high = max(98,low+13)+17*(i//2)
                if high>top: break
                idx = front+(1-2*(i%2))*np.arange(max(1,count//16),1+count//6)
                pocket = p[abs(z[:,0]-high)<=6][:,idx].copy()
                if len(pocket)>1:
                    pocket[:,:,:2] *= 1.056
                    pocket[-1,:,2] += np.linspace(-1,1,len(idx))
                    patch(pocket[:,::1-2*(i%2)],q.get("color","color"),trunk,shade=.86)
                    cord(pocket[-1],.42,q.get("color","color"),trunk)
        panels[-1] = (*panels[-1][:-1],size)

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
                radii = [2.55,2.85,3.5,4,3.65,4.25,4.7,4.9,3.5,.2,.1]
            else:
                bind = (False,[7,12,39,53,81,94],[8+off,7+off,7+off,6+off,6+off,0])
                layers = [(94-q["legs"],q) for q in pants]
                high,low = (94 if pants and j<2 else min(95,hem+4)),6
                profile = [5,9,13,20,26,30,33,39,47,56,67,77,87,94]
                radii = [3.46,3.18,3.08,3.81,4.99,5.37,5.42,4.8,4.9,6,7.5,8.1,8.6,7.8]
            for cut,q in [(low,bare),*layers]:
                top = min([high]+[v+.65 for v,_ in layers]) if q is bare else high
                if not arm: cut = max(cut,shoes["shoe"]-(2 if q is bare else .55))
                if cut>=top: continue
                z = np.linspace(cut,top,max(4,int((top-cut)/(1.14,2.1,5.6,18)[j])))[:,None]
                a = np.linspace(0,2*np.pi,(20,12,8,5)[j]+1)[None,:]
                if arm:
                    x,y = (np.interp(z,[W[2],E[2],S[2]],[l,k,i]) for i,k,l in zip(S[:2],E[:2],W[:2]))
                else:
                    x = np.interp(z,[8,46,87],[7.7,8.1,8.6])+.52*(m["hips"]-1)
                    y = np.interp(z,[8,32,47,87],[1.5,2.6,.1,.8])
                radius = np.interp(z,profile,radii)*b
                if q is bare:
                    if arm:
                        # The deltoid turns in under the collarbone.
                        slope = around(z,134,8)**2
                        x -= 3.1*slope
                        radius *= 1-.94*slope
                    fabric(xyz(x*sign+radius*np.sin(a),y-radius*np.cos(a),z),bind,q,a)
                    continue
                mat = cloth(q)
                ease = q.get("ease",1.35)*.65+mat.get("thickness",.24)
                stitch = []
                if arm:
                    # Each warp thread ends at a different height on the armhole.
                    bodice,offset = seams[id(q)]
                    along = sign*np.sin(a)
                    row = np.interp(130.8+5.4*along,bodice[:,:,2].max(1),np.arange(len(bodice)))
                    mid = np.argmax(sign*bodice[:,:,0],axis=1)
                    col = np.clip(np.interp(row,np.arange(len(mid)),mid)-sign*count*.086*np.cos(a),0,count)
                    seam = sample(bodice,offset,row,col)
                    edge = (bodice.reshape(-1,3)[seam[0]-offset]*seam[1][:,:,None]).sum(1)
                    radius = np.maximum(radius,3.15*b)+ease+.23
                    p = xyz(x*sign+radius*np.sin(a),y-radius*np.cos(a),z)
                    u = around(z,top-min(8,(top-cut)*.5),min(16,top-cut))
                    edge[:,2] = np.maximum(edge[:,2],cut+1)
                    p[:,:,:2] += (u**(2.8+along))[:,:,None]*(edge[:,:2]-p[-1,:,:2])
                    p[:,:,2] += u*(edge[:,2]-top)
                    stitch.append((np.arange(p.shape[1])+(len(p)-1)*p.shape[1],*seam))
                    slack = .09*around(117-z,0,10)+.15*around(9-abs(z-106),0,8)
                else:
                    radius = np.maximum(radius,5.15*b)+ease
                    seat = around(z,78,11)
                    p = xyz(x*sign+radius*np.sin(a),y-radius*np.cos(a)*(1+.28*around(z,68,22)),z)
                    # Above the fork both inseams lie on the pelvis, even in a long stride.
                    turn = (a*sign+np.pi*.5)%(2*np.pi)-np.pi
                    outside = np.clip(turn*.74,-np.pi/2,np.pi/2)
                    back = np.where(abs(turn)<2.13,np.sin(outside),np.sign(turn)*(np.pi-abs(turn)))
                    p[:,:,0] += seat*(sign*(16.8*b+ease)*np.cos(outside)-p[:,:,0])
                    p[:,:,1] += seat*(1.5+(10.35*b+ease)*back-p[:,:,1])
                    bind = (False,[7,12,39,53,74,82],[8+off,7+off,7+off,6+off,6+off,0])
                    if cut<14: p[:,:,2] -= 1.55*around(cut-z,-3,6)*(1-.58*np.cos(a))
                    slack = .04+.21*around(cut-z,-14,12)+.17*around(10-abs(z-46),0,8)
                length = np.linalg.norm(np.diff(p,axis=0),axis=2)*(1+slack[:-1]*q.get("folds",1))
                width = np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)[:,None]*(1+.056*q.get("folds",1))
                flat = xyz(width*a/(2*np.pi),np.pad(length.cumsum(0),((1,0),(0,0))),0)[:,:,:2]
                pin = .046+.36*around(z,top-3,7)
                pin[-1] = 1
                if not arm: pin = np.maximum(pin,seat*(abs(turn)>2.05))
                cut_panel(p,flat,bind,q,a,limb,pin,True,_stitch=stitch,_space=np.full_like(z,.005*ease))
                if not arm and j<2 and q.get("pockets") and cut<76:
                    patch_ = p[(z[:,0]>76)&(z[:,0]<88),:][:,abs(a[0]-np.pi)<.74].copy()
                    patch_[:,:,1] += .48
                    patch_[0,:,2] += np.linspace(-1,1,patch_.shape[1])**2*2
                    dye = q.get("color","trousers")
                    patch(patch_,dye,bind,shade=.83)
                    cord(patch_[-1],.21,dye,bind)
                    panels[-1] = (*panels[-1][:-1],size)
            if arm:
                v,t = carving("hand",(0,1,1,3)[j])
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
                thumb = (1-free)*around(-z,6,4)
                y -= thumb*abs(grip)
                if grip<0:
                    # Pad against the long edge, fingertips behind the screen.
                    x -= .64*thumb
                    y -= 1.45*thumb
                    y += free*around(-z,12,6)*np.maximum(0,-1.42-y)
                add(hand@M+W*[sign,1,1],t[::sign],w.get("gloves",v[:,6:9]*colour(bare["color"])),5+off,-6 if prosthesis or "gloves" in w else v[:,9])
            else:
                ankle = sign*(7.7+.52*(m["hips"]-1))
                def shoe(x,y,z):
                    return np.column_stack((np.full(len(z),8+off),7+off+2*(y<-7),np.where(y<-7,around(-y,9,4),around(z,11,8))))
                height = shoes["shoe"]
                sole,heel = shoes.get("sole",1.65 if height else 0),shoes.get("heel",.85 if height else 0)
                dye,rubber = shoes.get("color","#413234"),shoes.get("rubber","#292329")
                def lift(y): return heel*around(y,-4,10)+.8*around(-y,15,4)**2
                if j==3:
                    tube([[0,4.6,-17,7,ankle],[5,4.6,-17,7,ankle],[max(height,8),4,-4,6,ankle]],shoe,shoes if height else skincloth)
                    continue
                a = np.linspace(0,2*np.pi,max(8,count//2)+1)[None]
                y = np.array([7.1,6.4,5,2,0,-4,-8,-11,-14,-16,-17.5,-18])[:,None]
                r = np.array([.01,2.4,3.4,3.95,3.8,3.86,4.5,4.8,4.6,3.8,2.3,.01])[:,None]
                if sole:
                    # Both sides share a welt, even on the upturned toe.
                    patch(xyz(ankle+r*1.055*np.tanh(3*np.sin(a)),y,lift(y)+sole*(.5-.5*np.tanh(4*np.cos(a)))),rubber,shoe,-6)
                    if heel: tube([[0,3.3,0,6,ankle],[heel,3.65,-1,6.6,ankle],[heel+.4,3.5,-1,6.6,ankle]],shoe,dict(color=rubber),len(a[0])-1)
                top = np.interp(y,[-18,-16,-12,-9,-4,0,5,7.1],[.4,3.6,4.35,5,7.2,7,6,.5])
                if not height: top *= around(y,-14.3,4.8)
                if opening:=shoes.get("opening"):
                    patch(xyz(ankle+r*.95*np.sin(a),y,lift(y)+sole*.86+top*.94*np.maximum(0,-np.cos(a))),bare["color"],shoe,-9)
                    top *= 1-.66*around(y,-opening,4)*around(-y,-3,3)
                patch(xyz(ankle+r*np.sin(a),y,lift(y)+sole*.86+top*np.maximum(0,-np.cos(a))),dye if height else bare["color"],shoe,-6 if height else -9)
                if height and not opening:
                    shaft = 4.55+.065*max(0,height-12)
                    tube([[z+heel,r,f,h,ankle] for z,r,f,h in [(4,3.95,-6,6.8),(7,4,-4.9,6.6),(height,shaft,1-shaft,2+shaft),(height+.32,shaft-.32,1.4-shaft,1.7+shaft),(height-1,3.6,-2.8,5)]],shoe,shoes,len(a[0])-1)
                elif not height:
                    for i in range(5):
                        x = ankle+sign*(i*1.62-3)
                        tube([[sole+z,r*(1-.085*i),f+i*.45,-10,x] for z,r,f in [(.04,.56,-17.4),(1.1,.99,-18),(1.86,.84,-17.6),(2.25,.05,-15)]],shoe,skincloth,8)
                for at in shoes.get("straps",[]):
                    h = at+np.array([[-1],[1]])
                    wide,high = (np.interp(h,y[::-1,0],v[::-1,0])+.18 for v in (r,top))
                    patch(xyz(ankle+wide*np.sin(a),h,sole*.86+lift(h)+high*np.maximum(0,-np.cos(a))),dye,shoe,-6)
                if j<2 and shoes.get("laces"):
                    for i in range(4):
                        for d in (-1,1):
                            x = np.linspace(-2.5,2.5,5)
                            h = -11.6+i*1.75+d*.34*x
                            cord(xyz(ankle+x,h,sole*.86+lift(h)+np.interp(h,y[::-1,0],top[::-1,0])*.99+.17-.174*x*x+.07*d),.125,shoes.get("rubber","#937d66"),shoe)
    from .skin import face,comb
    start = size
    play = face(w,m,head,add)
    m["_face"] = start,play
    hair = comb(w,m,head,add)
    if w["hair"].get("braid") and all(g.get("trim",1) for g in wear):
        length = w["hair"].get("length",24)
        ring = np.linspace(0,2*np.pi,(10,8,6,4)[j]+1)
        t = np.linspace(0,1,(46,22,10,6)[j])[:,None]
        for strand in range(3):
            twist = strand*2*np.pi/3+length*.47*t
            r = 1.14*(1-.71*t**3)
            start = size
            patch(xyz((1.66*np.cos(twist)+np.sin(ring))*r,10+6*t+r*(.94*np.sin(2*twist)-np.cos(ring)),157-length*t)[::-1],np.array(w["hair"]["tone"])*(1+.25*strand),2,-3)
            if j<2:
                pin = np.broadcast_to(.12+.88*around(t[::-1],.14,-.21),(len(t),len(ring)))
                panels.append((start,size,dict(made=dict(stiff=.55)),f"braid{strand}",pin,True,size))

    swing = 19
    for q in wear:
        sewn = {}
        for part in q.get("panels",[]):
            path = np.array(part["path"],float)
            distance = np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
            width = distance[-1]
            depth,left,right = np.array(part.get("outline",[[0,0,width],[part.get("length",66),0,width]])).T
            if not width or depth[0]!=0 or np.any(np.diff(depth)<=0) or np.any(right<=left):
                raise Problem("wear.panels","Give a path between distinct points and outline rows [drop,left,right] from 0 down, left before right")
            h,l = [max(4,int(np.ceil(d/(pitch*1.42)))+1) for d in (depth[-1],max(width,max(right-left)))]
            if h*l*14>=2**24: raise Problem("wear.panels","Split the cloth at a seam or shorten the path")
            u,y = np.linspace(0,1,l),np.linspace(0,depth[-1],h)[:,None]
            x = np.interp(y,depth,left)*(1-u)+np.interp(y,depth,right)*u
            flat = xyz(x*(1+q.get("ease",0)/width),y,0)[:,:,:2]
            top = np.stack([np.interp(u*width,distance,k) for k in path.T],1)
            p = top+(x-width*u)[:,:,None]*(path[-1]-path[0])/width
            p += y[:,:,None]*np.asarray(part.get("fall",[0,0,-1]))
            pin = np.full((h,l),.012+.29*cloth(q).get("stiff",.35)**6)
            pin[0,np.rint(np.array(part.get("pins",[0,1]))*(l-1)).astype(int)] = 1
            grid,stitch = np.arange(h*l).reshape(h,l),[]
            for name,label in part.get("sew",{}).items():
                edge = dict(top=grid[0],bottom=grid[-1],left=grid[:,0],right=grid[:,-1])[name]
                if label in sewn:
                    line = sewn.pop(label)
                    t = np.linspace(0,len(line)-1,len(edge))
                    i = np.minimum(t.astype(int),len(line)-2)
                    stitch.append((edge,np.stack((line[i],line[i+1]),1),np.stack((1-t+i,t-i),1)))
                else: sewn[label] = edge+size
            if "on" in part and part["on"] not in anchors: raise Problem("wear.panels.on","Attach to "+", ".join(anchors))
            bind = anchors[part["on"]][0] if "on" in part else trunk
            cut_panel(p,flat,bind,q,u,"body",pin,False,_stitch=stitch)
            rows[-1][:,3:6] = norm(p.reshape(-1,3)*[1,1,0])
        if sewn: raise Problem("wear.panels.sew","Give each seam twice. Missing a partner for "+", ".join(sewn))
        if "span" in q:
            from .drape import mantle
            p,flat = mantle(q)
            start = size
            patch(p+[0,11,135]+np.asarray(q.get("offset",0)),q.get("color","accent"),1)
            pin = np.full(p.shape[:2],.001)
            pin[0] = 1
            panels.append((start,size,dict(q,_flat=flat*.01),"cape",pin,False,size))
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
    if skin.get("made"): v[bare,12] = -32-recipe(skin["made"])
    elif head<2 or j<2:
        s = human.complexion(v[bare][:,[6,7,8,13,14,12]],v[bare,:3]*100,v[bare,3:6],m)
        v[bare,6:9],v[bare,13:15],v[bare,12] = s[:,:3],s[:,3:5],s[:,5]
    if head and j:
        # A street eye spans a handful of pixels. Shade it with the suit in the same draw.
        if not skin.get("made"): v[bare,12] = -1
        v[v[:,12]==np.float32(-10.2),12] = -4.22
    return v,np.concatenate(tri).astype("u4"),panels,hair


def sample(p,offset,y,x):
    h,w = p.shape[:2]
    i,j = np.minimum(y.astype(int),h-2),np.minimum(x.astype(int),w-2)
    u,v = y-i,x-j
    return ((offset+i*w+j).reshape(-1,1)+[0,1,w,w+1],
            np.stack(((1-u)*(1-v),(1-u)*v,u*(1-v),u*v),-1).reshape(-1,4))


def around(z,h,d): return np.clip(.5+(z-h)/d,0,1)
