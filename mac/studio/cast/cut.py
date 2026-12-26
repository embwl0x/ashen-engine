"""Wrap flat cloth around the measured rest mesh. Distances on the cutting table are cm."""
from functools import partial

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from .. import clay, human, body
from ..sculpt import pigment, indices, xyz, rotate, norm
from .people import CLOTH, row
from ..schema import MATTER, Problem
from ..matter import recipe


def cloth(q):
    mat = q.get("made","linen")
    if isinstance(mat,str) and mat in MATTER and mat not in CLOTH: return dict(surface=mat)
    if isinstance(mat,dict) and (mat.get("like") in MATTER or "piece" in mat or "wish" in mat): return dict(surface=mat)
    cloth = row(mat,CLOTH)
    if cloth.get("weight",1)<=0: raise Problem("wear.made.weight","Give a positive weight, such as 1 for linen")
    if cloth.get("weave",1)<=0: raise Problem("wear.made.weave","Give the thread pitch in mm, such as 1.3")
    wet = q.get("wet",0)
    if wet: cloth.update(weight=cloth.get("weight",1)*(1+wet),stiff=cloth.get("stiff",.35)*(1-.42*wet),shine=.23+.38*wet)
    return cloth


def colour(c):
    if not isinstance(c,str): return c
    if c.startswith("#"): return pigment(c)
    if c not in ("color","trousers","accent","hair"): raise Problem("wear.color","Write #rrggbb or color, trousers, accent or hair")
    return [-1-("color","trousers","accent","hair").index(c),1,0]


def neckline(b,ids,t,seams,height):
    """Finish one acted pose or a whole walk together. Keep the neck closed when the head turns."""
    throat,v,panels,under = seams
    band = blend = mean = tri = np.array([],int)
    x,_,z = b.points[ids].T/(height/1.69)
    top = b.points[b.ring].mean(0)[2]/(height/1.69)
    tuck = .014*height*(np.clip((top-z)/.032,0,1)*np.clip((z-top+.30)/.075,0,1)*np.clip((.21-abs(x))/.08,0,1))[:,None]
    tuck += under[:,None]
    if throat:
        # Fair the joined rings in the posed skin.
        local,band = t.reshape(-1,3),np.asarray(throat)
        for _ in range(4):
            strip = local[np.isin(local,band).any(1)]
            band,tri = np.unique(strip,return_inverse=True)
        tri = tri.reshape(-1,3)
        a,c = tri.ravel(),np.roll(tri,1,1).ravel()
        adj = csr_matrix((np.ones(len(a),"f4"),(a,c)),shape=(len(band),)*2)
        adj = adj+adj.T
        mean = adj.multiply(1/adj.sum(1)).tocsr()
        blend = np.isin(band,throat).astype("f4")
        for _ in range(3): blend = np.maximum(blend,.56*(adj@blend>0))
        blend = blend[:,None]
    close = partial(closed,v,panels,tuck,band,blend,mean,tri)
    close.band = band
    return close


def closed(v,panels,tuck,band,blend,mean,tri,p,n,*motion):
    """The poses p and normals n with cloth hung, skin tucked under it and the neck faired, all in place."""
    from .drape import dress
    if panels: dress(p,n,v,panels,*motion)
    p[:,:len(tuck)] -= tuck*(n[:,:len(tuck)]+[0,0,.53])
    if not len(band): return
    x = p[:,band].transpose(1,0,2).reshape(len(band),-1)
    for _ in range(7): x += (.57*blend)*(mean@x-x)
    p[:,band] = x = x.reshape(len(band),len(p),3).transpose(1,0,2)
    for i,y in enumerate(x):
        normal = clay.normals(y,tri)
        n[i,band] = norm(n[i,band]+blend*(norm(normal+mean@normal)-n[i,band])+[0,0,1e-6])     # a folded point keeps a side


def tailor(w,b,j,head,names):
    from ..head import face
    from ..hair import comb
    wear,skin = [dict(g,_layer=i) for i,g in enumerate(sorted(w["wear"],key=lambda g:"legs" not in g))],w["skin"]
    m = dict(human.MEASURES,male=w["male"],build=w["build"],waist=w["waist"],
             blood=skin["blood"]) | w.get("measures",{}) | w["body"] | w["face"]
    m["age"] = np.clip((w["age"]-34)/51,0,1)
    m["point"] += skin.get("ears",0)
    scale = b.who["height"]/169
    count,pitch = (108,48,18,8)[j],.74/scale
    joints = list(b.joints)
    at = {k:v*100 for k,v in b.joints.items()}
    anchors = {k:(i,at[k]) for i,k in enumerate(joints)}
    anchors.update({k:anchors[v] for k,v in names.items()},ground=(len(joints),np.zeros(3)))
    rows,tri,size,panels = [],[],0,[]
    bind = None
    def add(p,t,c,bone,k=-5,uv=None,n=None,shade=1):
        nonlocal size
        p,t = p.reshape(-1,3),t.ravel()
        if n is None: n = clay.normals(p,t.reshape(-1,3))
        x,y,z = p.T
        if uv is None: uv = np.column_stack((x+.37*y,z-.57*y))*10
        if bone is None:
            pool,tree = bind
            bone = -1-pool[tree.query(p)[1]]
        rgb = np.broadcast_to(colour(c),p.shape).copy().astype("f4")
        shade = np.broadcast_to(shade,(len(p),))
        dye = rgb[:,0]<0
        rgb[~dye] *= shade[~dye,None]
        rgb[dye,1] *= shade[dye]
        rows.append(np.column_stack((p*.01,n,rgb,np.broadcast_to(bone,x.shape),uv.reshape(-1,2),np.broadcast_to(k,x.shape))))
        tri.append(t.astype("u4",copy=False)+size)
        size += len(p)

    def patch(p,*args,**kw): add(p,indices(*p.shape[:2]),*args,**kw)

    def cord(line,r,c,bone):
        line = np.asarray(line)
        along = norm(np.gradient(line,axis=0))
        across = norm(np.cross(along,[.23,.44,1]))
        a = np.linspace(0,2*np.pi,(8,5,4,3)[j])[:,None]
        patch(line[:,None]+r*(np.cos(a)*across[:,None]+np.sin(a)*np.cross(along,across)[:,None]),c,bone,-6)

    def fabric(p,bone,q,a,flat=None):
        z = p[:,:,2]
        mat = cloth(q)
        k = -5-.1*round(4*mat.get("shine",.08))-.01*round(mat.get("rib",0)*8)
        c = q.get("color","color")
        r = np.ptp(p[:,:,0],axis=1).mean()*.5
        uv = xyz(a*r,z-z[0],0)[:,:,:2] if flat is None else flat
        uv = uv*10/mat.get("weave",1.6)
        hem = abs(z-z[0])
        shade = 1-.16*(hem<q.get("hem",1.3))-.15*(np.abs(np.cos(a))*r<q.get("seams",.65))
        fade = np.exp(-hem/2)+.45*np.exp(-abs(np.cos(a))*r)
        if "legs" in q:
            fade += np.exp(-((z-at["calf_l"][2])/9)**2)*np.maximum(0,np.cos(a))**2
            fade += np.exp(-((z-hip)/10)**2)*np.maximum(0,-np.cos(a))
        shade += mat.get("wear",.22)*fade
        if q.get("opening"): shade[:,[0,-1]] *= .62
        if stripes:=q.get("stripes"): shade += .33*np.cos(z*np.pi/stripes)
        if "surface" in mat:
            k = -32-recipe(mat["surface"])
            c = q.get("color","#ffffff")
        if "colors" in mat:
            # A print follows the warp. Sample broad bands of dye at the vertices.
            colours = np.array([pigment(v) for v in mat["colors"]])
            u,v = uv.reshape(-1,2).T*.034/mat.get("scale",1)
            phase = .5+.48*np.sin(u+np.sin(v)*3+mat.get("veins",.4)*np.sin(4*v))
            c = np.stack([np.interp(phase,np.linspace(0,1,len(t)),t) for t in colours.T],1)
        patch(p,c,bone,k,uv,shade=np.maximum(.13,shade.ravel())*(1-.41*q.get("wet",0)))

    # A sleeve, a trouser leg and the trunk all take their widths off the same skin.
    points = b.points*100
    main = np.array(joints)[b.weights.argmax(1)]
    arms = np.char.startswith(main,"upperarm")|np.char.startswith(main,"lowerarm")
    leg = np.isin(main,["thigh_l","thigh_r","calf_l","calf_r"])
    core = np.isin(main,["Root","pelvis","spine_01","spine_02","spine_03","neck_01","clavicle_l","clavicle_r"])
    fingers = ~(core|arms|leg|np.isin(main,["foot_l","foot_r","ball_l","ball_r","head"]))
    waist,shoulder,hip = at["spine_01"][2],at["upperarm_l"][2],at["thigh_l"][2]
    neck = points[b.ring].mean(0)
    top = at["neck_01"][2]-1.5*scale
    shoes = next(q for q in reversed(wear) if "shoe" in q)
    pants = [q for q in wear if "legs" in q]
    tops = [q for q in wear if "length" in q and "span" not in q]
    sides = [(d,"_"+k) for d,k in ((1,"l"),(-1,"r"))]
    z = points[:,2]
    sleeve = max([0]+[q.get("sleeve",56) for q in tops if q.get("top",140)>=135])
    depth = max([3]+[q.get("neck",3) for q in tops])
    show = fingers|((z>top-(depth+2)*scale)&(abs(points[:,0])<.57*np.ptp(points[b.ring,0])))
    if not sleeve: show |= core&(z>shoulder-5*scale)
    show[b.ring] = True
    under = np.zeros(len(points))
    for d,suffix in sides:
        arm,elbow,wrist = (at[k+suffix] for k in ("upperarm","lowerarm","hand"))
        reach = np.linalg.norm(elbow-arm)+np.linalg.norm(wrist-elbow)
        along = np.where(main=="upperarm"+suffix,(points-arm)@norm(elbow-arm),reach-np.linalg.norm(points-wrist,axis=1))
        side = points[:,0]*d>0
        inside = reach*sleeve/56-along
        show |= side&arms&(inside<(2.8 if sleeve>45 else .7)*scale)
        if sleeve: under += side*arms*np.clip(.43*inside+.19*scale,0,1.2*scale)*around(sleeve,24,-22)
        ankle = at["foot"+suffix][2]
        hem = min([waist]+[waist-(waist-ankle)*q["legs"]/85 for q in pants]+[top+(q.get("top",140)-140-q["length"])*scale for q in tops])
        show |= side&leg&(z<hem+6*scale)&(z>scale*(shoes["shoe"]-2))
        if not shoes["shoe"] or shoes.get("opening"): show |= side&(z<ankle+2*scale)
        if shoes.get("opening"): show &= ~(side&(points[:,1]<at["foot"+suffix][1]-shoes["opening"]*.6*scale)&(z<ankle))
        if shoes["shoe"] and not shoes.get("opening"): show &= ~(side&(z<ankle-scale))
    # Trim the underlayer before baking, leaving a turn-under inside each cuff.
    t = b.triangles[show[b.triangles].any(1)]
    ids,t = np.unique(t,return_inverse=True)
    rgb = np.tile(pigment(skin["color"]),(len(ids),1))
    k = np.full(len(ids),-9.)
    for name,c in w.get("prosthesis",{}).items():
        joint = names.get(name,name)
        mask = (np.sign(points[ids,0])==(1 if joint.endswith("_l") else -1)) & ((arms|fingers)[ids] if "arm" in joint else (z[ids]<hip)&~fingers[ids])
        rgb[mask],k[mask] = pigment(c),-6
    if "gloves" in w: rgb[fingers[ids]],k[fingers[ids]] = pigment(w["gloves"]),-6
    add(points[ids],t,rgb,-ids-1,k,n=b.normals[ids])

    def cut_panel(p,flat,bone,q,a,pin,closed,stitch=()):
        start = size
        fabric(p,bone,q,a,flat)
        end = size
        if j:
            # The lens can lose threads without losing the normal at a retained stitch.
            y,x = [np.rint(np.linspace(0,k-1,max(4,round((k-1)/(1,2,6,13)[j])+1))).astype(int) for k in p.shape[:2]]
            tri[-1] = (start+(y[:,None]*len(p[0])+x).ravel()[indices(len(y),len(x))]).astype("u4")
        if "path" in q:
            axis = rows[-1][:,3:6]
            axis *= np.where((axis*rows[-1][:,:3]*[1,1,0]).sum(1)<0,-1,1)[:,None]
        if j<2:
            dye = q.get("color","color")
            normal = norm(np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0)))
            for edge in (0,-1):
                lip = p[edge]-normal[edge]*cloth(q).get("thickness",.16)
                turn = q.get("hem",1.3)*norm(p[1 if edge==0 else -2]-p[edge])
                patch(np.stack((lip+turn*.53-normal[edge]*.21,lip,p[edge])),dye,bone,shade=.82)
                if not edge: cord(p[edge]+turn+normal[edge]*.06,.042,dye,bone)
            if q.get("seams",.65):
                for col in (0,-1) if not closed else (len(p[0])//4,3*len(p[0])//4):
                    cord(p[:,col]+normal[:,col]*.05,.075,dye,bone)
        pin = np.broadcast_to(pin,p.shape[:2]).copy()
        h,l = pin.shape
        if "pins" in q: pin[-1 if "around" in q else 0,np.rint(np.asarray(q["pins"])*(l-1)).astype(int)] = 1
        if "sew" in q:
            grid,stitch = np.arange(h*l).reshape(h,l),list(stitch)
            if "around" in q: grid = grid[::-1]
            for name,label in q["sew"].items():
                edge = dict(top=grid[0],bottom=grid[-1],left=grid[:,0],right=grid[:,-1])[name]
                if label in sewn:
                    line = sewn.pop(label)
                    t = np.linspace(0,len(line)-1,len(edge))
                    i = np.minimum(t.astype(int),len(line)-2)
                    stitch.append((edge,np.stack((line[i],line[i+1]),1),np.stack((1-t+i,t-i),1)))
                else: sewn[label] = edge+start
        panels.append((start,end,dict(q,_flat=flat*.01,_stitch=stitch),pin,closed,size))

    def wrap(q,path,mask,length,layer,opening=0,neckline=False):
        # Unroll the measured surface into distance along the centreline and angle around it.
        path = np.array(path)
        knots = np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
        def axes(h):
            center = np.stack([np.interp(h,knots,col) for col in path.T],-1)
            up = norm(np.stack([np.interp(h,knots,col) for col in np.gradient(path,knots,axis=0).T],-1))
            x = norm(np.cross([0,1,0],up))
            return center,x,np.cross(up,x)
        cloud = points[mask]
        h = knots[cKDTree(path).query(cloud)[1]]
        for _ in range(2):
            center,x,y = axes(h)
            h = np.clip(h+((cloud-center)*np.cross(x,y)).sum(1),0,knots[-1])
        center,x,y = axes(h)
        dx,dy = (((cloud-center)*v).sum(1) for v in (x,y))
        radius = np.hypot(dx,dy)
        theta = np.arctan2(dx,-dy)
        r = np.median(radius)
        def tape(z,a): return xyz(z,r*np.sin(a),r*np.cos(a))
        rows = max(4,round(length/.74)+1)
        span = max(6,round((q.get("size",0) or 2*np.pi*(r+q.get("ease",1)*scale+.5*q.get("flare",0)*scale))/.74))
        if length<=0: raise Problem("wear","Give a positive length or legs in cm")
        if q.get("size",1)<=0: raise Problem("wear.size","Give a positive circumference in cm or omit size to fit the wearer")
        if rows*(span+1)*48>=2**31: raise Problem("wear","Cloth exceeds a 2 GB buffer. Split at a seam or shorten length")
        u = np.linspace(0,1,span+1)
        l = np.linspace(knots[-1]-length,knots[-1],rows)[:,None]
        edge = np.arcsin(np.clip(opening*.5/max(.1,r),0,.91)) if opening else 0
        a = edge+(2*np.pi-2*edge)*u+np.radians(q.get("side",0))
        center,x,y = axes(l)
        d,i = cKDTree(tape(h,theta)).query(tape(np.maximum(l,0),a),min(8,len(h)))
        weight = 1/(d*d+scale**2)
        rad = (radius[i]*weight).sum(2)/weight.sum(2)
        rad = gaussian_filter(rad,(2.6/pitch,span/31),mode=("nearest","wrap"))
        center += np.minimum(0,l)[:,:,None]*np.cross(x,y)
        drop = np.linspace(1,0,rows)[:,None]
        wet = q.get("wet",0)
        # Cut straight from the fullest part down. Wet cloth clings in the hollows.
        fill = np.maximum.accumulate(rad[::-1],axis=0)[::-1]
        rad = np.maximum(rad,fill*(q.get("hang",.55)-.13*wet))
        ease = (q.get("ease",1.05)*(1-.4*wet)+cloth(q).get("thickness",.14)+layer*.83)*scale
        if neckline:
            taper = around(l,knots[-1]-(top-shoulder)*.48,(top-shoulder)*.96)
            rad += taper**2*(np.ptp(points[b.ring,0])*.53-rad)
            center[:,:,1] += taper*(neck[1]-center[:,:,1])
            ease *= 1-.8*(1-drop)**5
        flare = q.get("flare",0)*scale*drop**2
        if neckline:
            ease += (1.65+layer*.75)*scale*around(waist-center[:,:,2],2,17)
            flare *= around(waist-center[:,:,2],0,22)
            # Carry the larger hip girth right through the skirt, clear of both thighs.
            below = around(hip-center[:,:,2],-1,13)
            rad += below*np.maximum(0,fill*1.09-rad)
        out = np.sin(a)[:,None]*x-np.cos(a)[:,None]*y
        p = center+(rad+ease+flare)[:,:,None]*out
        if opening:
            # Both fronts follow the same plumb line below the buttons.
            offset = np.radians(q.get("side",0))
            shift = np.sin(a-offset)*(r-rad-ease-flare)*np.maximum(0,1-np.minimum(u,1-u)*16)
            p += shift[:,:,None]*(x*np.cos(offset)+y*np.sin(offset))
        if not opening: p[:,-1] = p[:,0]
        return p,a,drop

    def make(q,p,a,drop,closed=True,stitch=(),bone=None):
        # Leave slack along the grain at a joint, across it where a hem hangs free.
        mat = cloth(q)
        weft = np.linalg.norm(np.diff(p,axis=1),axis=2)
        width = weft.sum(1)[:,None]
        slack = q.get("folds",1)*(1-.7*mat.get("stretch",.08))
        width *= 1+slack*(.019+.13*drop**2*min(1,q.get("flare",0)/10))
        if "size" in q:
            center = p.mean(1,keepdims=True)
            p += (center-p)*np.clip(1-q["size"]/np.maximum(1e-8,width),0,.075)[:,:,None]
            width = np.minimum(width,q["size"])
        step = np.linalg.norm(np.diff(p,axis=0),axis=2)
        # A free hem drops. Where it meets the shoe the same spare length piles up.
        stop = around(p[0,:,2].mean(),scale*(shoes["shoe"]+1),-5*scale) if shoes["shoe"] else 0
        extra = .022+.16*stop*drop**8+sum(.18*np.exp(-((drop-h)/.09)**2) for h in q.get("gathers",()))
        flat = xyz(width*np.pad(weft.cumsum(1)/np.maximum(1e-8,weft.sum(1)[:,None]),((0,0),(1,0))),np.pad((step*(1+slack*extra[:-1])).cumsum(0),((1,0),(0,0))),0)[:,:,:2]
        pin = .001+.09*(1-drop)**12+.11*stop*drop**28
        if q.get("belt"): pin += .28*around(abs(p[:,:1,2]-waist),q["belt"]*.5,-3)
        pin[-1] = .03 if "pins" in q else 1
        if q.get("pleats",0)>0:
            flat[:,:,0] += np.floor(np.linspace(0,q["pleats"],p.shape[1]))*width*.075/q["pleats"]
        if not closed:
            pin = np.broadcast_to(pin,p.shape[:2]).copy()
            pin[:,[0,-1]] += .07
        if q.get("buttons"):
            pin = np.broadcast_to(pin,p.shape[:2]).copy()
            pin[np.rint(np.linspace(.23,.79,q["buttons"])*(len(p)-1)).astype(int),:1] = 1
            pin[:,-1] = pin[:,0]
        cut_panel(p,flat,bone,q,a,pin,closed,stitch)

    def surface(mask):
        pool = np.flatnonzero(mask)
        return pool,cKDTree(points[pool])
    trunk = bind = surface(core|leg)
    seams = {}
    throat,screen = np.searchsorted(ids,b.ring).tolist(),[]
    for layer,q in enumerate(tops):
        start = top+(q.get("top",140)-140)*scale
        length = q["length"]*scale
        gap = q.get("opening",0)
        path = [[0,0,h] for h in np.linspace(min(hip-5*scale,start-1),start,6)]
        p,a,drop = wrap(dict(q,hang=q.get("hang",.86)),path,core|(leg&(z>hip-8*scale)),length,layer,gap,q.get("top",140)>=135)
        if q.get("top",140)>=135:
            p[:,:,2] += scale*(1-drop)**12*(1.32*np.sin(a)**2-q.get("neck",3)*np.maximum(0,np.cos(a))**2)
            seams[id(q)] = p,size
        make(q,p,a,drop,not gap)
        c = q.get("color","color")
        if gap and not layer:
            path = np.linspace(-.14,1.14,5)[None,:,None]
            patch(p[:,0:1]*(1-path)+p[:,-1:]*path+[0,.22,0],c if gap<2 else "#e8dfcf",None)
        if j<3:
            if collar:=q.get("collar"):
                out = xyz(np.sin(a),-np.cos(a),0)
                front = np.maximum(0,np.cos(a))**9
                lip = p[-1]+xyz(0,0,scale*collar*(.86-.36*front))
                tip = lip+out*scale*collar*.57+xyz(np.sign(np.sin(a))*front*2,0,-scale*collar*(1+.51*front))
                patch(np.stack((p[-1],lip,lip+.35*out,tip,tip-.13*out)),c,None,shade=.95)
                cord(tip,.067,c,None)
            if belt:=q.get("belt"):
                h = waist+np.linspace(-belt*.5,belt*.5,4)
                y = np.interp(h,p[:,0,2],np.arange(len(p)))
                i = np.minimum(y.astype(int),len(p)-2)
                band = p[i]+(p[i+1]-p[i])*(y-i)[:,None,None]
                patch(band*[1.024,1.04,1],q.get("buttonsColor","#533428"),None,-6)
            for i in np.linspace(.23,.79,q.get("buttons",0)):
                r = np.array([.72,.65,.02])[:,None]
                angle = np.linspace(0,np.pi*2,9)
                patch(p[round(i*(len(p)-1)),0]+xyz(.36+r*np.cos(angle),-.84+.19*r,r*np.sin(angle)),q.get("buttonsColor","#473533"),None,-6)
            for i in range(q.get("pockets",0)):
                cols = (1-2*(i%2))*np.arange(1+p.shape[1]//20,2+p.shape[1]//6)
                pocket = p[abs(p[:,0,2]-waist-(9+belt*.5 if belt else 4)-16*(i//2))<7][:,cols]*[1.052,1.065,1]
                if len(pocket)>1:
                    patch(pocket[:,::1-2*(i%2)],c,None,shade=np.repeat(.86+cloth(q).get("wear",.22)*np.linspace(0,1,len(pocket))**8,len(cols)))
                    cord(pocket[-1],.32,c,None)
        panels[-1] = (*panels[-1][:-1],size)

    for d,suffix in sides:
        side = "left_" if d>0 else "right_"
        bind = surface(arms&(d*points[:,0]>0))
        if side+"arm" not in w.get("missing",[]) and "upperarm"+suffix not in b.who.get("missing",[]):
            path = [at[k+suffix] for k in ("hand","lowerarm","upperarm")]
            for layer,q in enumerate(q for q in tops if id(q) in seams and q.get("sleeve",56)>0):
                bodice,offset = seams[id(q)]
                length = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()*q.get("sleeve",56)/56
                p,a,drop = wrap(dict(q,flare=0,ease=q.get("ease",1)*.58+.27),path,arms&(points[:,0]*d>0),length,layer)
                along = d*np.sin(a)
                y = np.interp(shoulder+scale*(6*along-4.2),bodice[:,:,2].max(1),np.arange(len(bodice)))
                mid = np.argmax(d*bodice[:,:,0],axis=1)
                col = np.clip(np.interp(y,np.arange(len(mid)),mid)-d*(bodice.shape[1]-1)*.081*np.cos(a),0,bodice.shape[1]-1)
                seam = sample(bodice,offset,y,col)
                edge = (bodice.reshape(-1,3)[seam[0]-offset]*seam[1][:,:,None]).sum(1)
                u = around(drop*length,min(6*scale,.26*length),-min(12*scale,.52*length))
                p += (u*u*(3-2*u))[:,:,None]*(edge-p[-1])
                make(dict(q,flare=0,belt=0,buttons=0,size=q.get("size",np.inf)*.38),p,a,drop,stitch=[(np.arange(len(a))+(len(p)-1)*len(a),*seam)])
        if side+"leg" in w.get("missing",[]) or "thigh"+suffix in b.who.get("missing",[]): continue
        bind = surface((leg|core)&(d*points[:,0]>=0))
        ankle,knee,thigh = [at[k+suffix] for k in ("foot","calf","thigh")]
        path = [ankle,knee,thigh,[thigh[0],thigh[1],waist]]
        for layer,q in enumerate(pants):
            length = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()*q["legs"]/85
            # The part inside the shoe is hidden. Keep a turn-under at the rim.
            length = min(length,max(scale,waist-max(ankle[2],(shoes["shoe"]-2)*scale)))
            p,a,drop = wrap(q,path,leg&(points[:,0]*d>0),length,layer)
            # Close the inseams at the fork and carry the outside threads up to the waistband.
            seat = around(p[:,:1,2],hip-3*scale,14*scale)
            outside = np.clip(((a*d+np.pi/2)%(2*np.pi)-np.pi)*.72,-np.pi/2,np.pi/2)
            pelvis = points[(abs(z-hip)<10*scale)&(core|leg)]
            lo,hi = pelvis.min(0),pelvis.max(0)
            p[:,:,0] += seat*(d*(hi[0]+.25*scale)*np.cos(outside)-p[:,:,0])
            p[:,:,1] += seat*((lo[1]+hi[1])*.5+((hi[1]-lo[1])*.5)*np.sin(outside)-p[:,:,1])
            p[:,:,2] -= seat*4.6*scale
            stitch = []
            if id(q) in seams:
                other,offset = seams[id(q)]
                y,x = np.where((seat>.95)&(abs(p[:,:,0])<.1))
                stitch = [(y*len(a)+x,*sample(other,offset,y*(len(other)-1)/(len(p)-1),(1-x/(len(a)-1))*(other.shape[1]-1)))]
            seams[id(q)] = p,size
            make(dict(q,size=q.get("size",np.inf)*.54),p,a,drop,stitch=stitch)
        shoe = anchors["foot"+suffix][0]
        foot = points[(points[:,0]*d>0)&(z<ankle[2]+1.4*scale)]
        low,high = foot.min(0),foot.max(0)
        height = shoes["shoe"]
        sole,heel = shoes.get("sole",1.65 if height else 0),shoes.get("heel",.85 if height else 0)
        dye,rubber = shoes.get("color","#413234"),shoes.get("rubber","#292329")
        a = np.linspace(0,2*np.pi,max(5,count//2)+1)[None]
        u = np.linspace(0,1,(19,13,8,4)[j])[:,None]
        y = high[1]+1-u*(np.ptp(foot[:,1])+2.8)
        x = (low[0]+high[0])*.5
        r = (.5*np.ptp(foot[:,0])+.6)*np.maximum(.002,1-(2*u-1)**6)**.5*(.86+.15*u)
        lift = heel*around(u,.37,-.4)+1.18*u**9
        lift *= np.minimum(1,np.sin(np.pi*u)*8)
        if sole:
            patch(xyz(x+r*1.04*np.tanh(3*np.sin(a)),y,lift+sole*(.5-.5*np.tanh(4*np.cos(a)))),rubber,shoe,-6)
        if height:
            high = (.49+.54*around(u,.46,-.28))*ankle[2]*np.maximum(.001,1-(2*u-1)**8)**.5
            if opening:=shoes.get("opening"): high *= around(u,opening/25,.12)
            patch(xyz(x+r*np.sin(a),y,lift+.8*sole+high*np.maximum(0,-np.cos(a))),dye,shoe,-6)
            # Trousers go over a boot or into it, never both: a long leg hides the shaft.
            if not shoes.get("opening") and min([waist]+[waist-(waist-ankle[2])*q["legs"]/85 for q in pants])>.6*height*scale:
                h = np.linspace(sole+2,max(ankle[2]+1,height*scale),5)[:,None]
                rad = r.max()*(.86+.67*around(h,14,8))
                # Above the ankle the shaft bends with the shin.
                axis = ankle+(h-ankle[2])*(knee-ankle)/(knee[2]-ankle[2])
                shaft = xyz(axis[:,:1]+rad*np.sin(a),axis[:,1:2]-rad*1.14*np.cos(a),h)
                bones = -1-bind[0][bind[1].query(shaft)[1]]
                patch(shaft,dye,np.where(h>ankle[2]+1,bones,shoe).ravel(),-6)
            if j<2 and shoes.get("laces"):
                for i in range(4):
                    for sign in (-1,1):
                        dx = np.linspace(-2.6,2.6,6)
                        h = ankle[1]-11+i*1.65+sign*.34*dx
                        cord(xyz(x+dx,h,sole+np.interp(h,y[::-1,0],(lift+high)[::-1,0])-.15*dx*dx),.13,shoes.get("rubber","#937d66"),shoe)
        for strap in shoes.get("straps",[]):
            patch(xyz(x+r.max()*np.sin(a),ankle[1]+strap+np.array([[-1],[1]]),sole+ankle[2]*np.maximum(0,-np.cos(a))),dye,shoe,-6)
    def tube(pos,bone,q,steps=count,angle=0):
        # Height, radius, front and back of each ring in the resting pose.
        z,r,f,h,x = np.array(pos).T[:,:,None]
        if q.get("folds"): steps = max(6,round(2*np.pi*r.max()/pitch))
        a = np.linspace(0,2*np.pi,steps+1)[None,:]+angle
        if gap:=q.get("gap"):
            if len(gap)!=len(pos): raise Problem("wear.gap","Give one angle from the front for each row")
            edge = np.radians(gap)[:,None]
            a = edge+(1-edge/np.pi)*a
        p = xyz(x+r*np.sin(a),(h+f)/2-(h-f)*.5*np.cos(a),z)
        if q.get("on") in ("head","neck"):
            if q["on"]=="head":
                p *= [m["width"],max(1,m["depth"]),1+.58*(m["forehead"]-1)]
            else: p *= [scale,scale,1]
            if brim:=q.get("brim"):
                u = np.linspace(-1,1,steps+1)
                line = xyz(8.6*u,1-11*np.sqrt(1-.89*u*u),4.3-.54*u*u)
                lip = line+xyz(0,-brim*(1-u**4),-1+.45*u*u)
                patch(attach(np.stack((line,lip,lip+[0,0,.36],line+[0,0,.36]))),q.get("color","color"),bone)
        if q.get("folds") or j<2 and "trim" in q:
            from scipy.interpolate import PchipInterpolator
            distance = np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=2).mean(1).cumsum()]
            distance += np.arange(len(p))*1e-6
            p = PchipInterpolator(distance,p)(np.linspace(0,distance[-1],max(4,round(distance[-1]/pitch)+1)))
            a = np.arctan2(p[:,:,0],.8-p[:,:,1])%(2*np.pi)
        p = attach(p)
        for panel in ([p,p[:,::-1]*[-1,1,1]] if q.get("mirror") else [p]):
            if q.get("folds"): make(q,panel,a,np.linspace(1,0,len(p))[:,None],not gap,bone=bone)
            else: fabric(panel,bone,q,a)


    skull = anchors["head"][0]
    reach = (b.who["height"]-neck[2])/20.2
    home = np.array([0,neck[1]-1.5*reach,b.who["height"]-11*reach])
    anchors["head"] = skull,home
    anchors["neck"] = anchors["neck"][0],np.array([0,neck[1],top])
    start = size
    def portrait(p,t,c,bone,k,uv=None,n=None):
        p = (p-[0,0,human.EYES])*reach+home
        if size==start:
            # Cut below the jaw, higher at the nape. Keep face indices for speech.
            h = (p[:,2]-home[2]-.32*(p[:,1]-home[1]))/reach
            keep = h > -11.8
            t = t[keep[t].all(1)]
            # Walk the actual boundary. A concave rim can double back in angle.
            edge = np.vstack([t[:,[i,i-2]] for i in range(3)])
            edge = edge[h[edge].min(1)<-8]
            _,index,num = np.unique(np.sort(edge,axis=1)@[len(p),1],return_index=True,return_counts=True)
            path = dict(edge[index[num==1]])
            if path and throat:
                rim = [min(path,key=h.__getitem__)]
                while (v:=path.pop(rim[-1],rim[0]))!=rim[0]: rim.append(v)
                rim = np.array(rim)
                lower = np.array(throat)
                from ..body import seam
                both = np.r_[lower,start+rim]
                bridge = both[seam(np.vstack((points[b.ring],p[rim])),np.arange(len(lower)),len(lower)+np.arange(len(rim)))]
                tri.append(bridge.ravel())
                throat.extend(start+rim)
                c += (pigment(skin["color"])-c)*around(-h,10,3)[:,None]
        add(p,t,c,skull,k,uv,n)
    play = face(w,m,head,portrait)
    hair = comb(w,m,head)
    if hair is not None and head>=2:
        # Far away the hair is part of the figure. Everybody with this cut shares it and brings a dye.
        c = hair.surface[:,:3]
        if "ink" not in w["hair"]: c = np.column_stack((np.full(len(c),-4),c.mean(1),0*c[:,0]))
        portrait(hair.positions*100,hair.corners.reshape(-1,3),c,skull,-3,n=hair.normals)
        hair = None
    swing = len(joints)
    portrait_end = size
    for q in sorted(wear,key=lambda q:q.get("on")!="head"):
        sewn = {}
        for part in q.get("panels",[]):
            piece = q|part
            if chain:=part.get("around"):
                if "path" in part or "outline" in part: raise Problem("wear.panels","Use around with length and flare, or path with outline")
                if any(k not in anchors or k=="ground" for k in chain): raise Problem("wear.panels.around","Give joints from "+", ".join(anchors))
                path = [anchors[k][1] for k in chain[::-1]]
                span = np.linalg.norm(np.diff(path,axis=0),axis=1)
                mask = np.isin(main,[joints[anchors[k][0]] for k in chain[:-1]])
                if not mask.any() or not span.all(): raise Problem("wear.panels.around","Choose separate joints on the body, such as upperarm_l and lowerarm_l")
                bind = surface(mask)
                gap = piece.get("opening",0)
                make(piece,*wrap(piece,path,mask,part["length"]*scale if "length" in part else span.sum(),0,gap),not gap)
                continue
            if "path" not in part: raise Problem("wear.panels","Give path in cm or around with joint names")
            path = np.array(part["path"],float)
            distance = np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
            width = distance[-1]
            depth,left,right = np.array(part.get("outline",[[0,0,width],[part.get("length",66),0,width]])).T
            if not width or depth[0]!=0 or np.any(np.diff(depth)<=0) or np.any(right<=left):
                raise Problem("wear.panels","Give a path between distinct points and outline rows [drop,left,right] from 0 down, left before right")
            h,l = [max(4,int(np.ceil(d/(pitch)))+1) for d in (depth[-1],max(width,max(right-left)))]
            if h*l*48>=2**31: raise Problem("wear.panels","Cloth exceeds a 2 GB buffer. Split at a seam or shorten the path")
            u,y = np.linspace(0,1,l),np.linspace(0,depth[-1],h)[:,None]
            x = np.interp(y,depth,left)*(1-u)+np.interp(y,depth,right)*u
            flat = xyz(x*(1+piece.get("ease",0)/width),y,0)[:,:,:2]
            top = np.stack([np.interp(u*width,distance,k) for k in path.T],1)
            p = top+(x-width*u)[:,:,None]*(path[-1]-path[0])/width
            p += y[:,:,None]*np.asarray(part.get("fall",[0,0,-1]))
            pin = np.full((h,l),.012+.29*cloth(piece).get("stiff",.35)**6)
            piece.setdefault("pins",[0,1])
            if "on" in part and part["on"] not in anchors: raise Problem("wear.panels.on","Attach to "+", ".join(anchors))
            bind = trunk
            joint = anchors[part["on"]][0] if "on" in part else None
            cut_panel(p*scale,flat*scale,joint,piece,u,pin,False)
        if sewn: raise Problem("wear.panels.sew","Give each seam twice. Missing a partner for "+", ".join(sewn))
        if "span" in q:
            from .drape import mantle
            p,flat = mantle(q)
            p = (p+np.asarray(q.get("offset",0)))*scale+[0,points[core,1].max(),shoulder]
            pin = np.full(p.shape[:2],.001)
            pin[0] = 1
            cut_panel(p,flat*scale,anchors["chest"][0],q,np.zeros(p.shape[:2]),pin,False)
        if not any(k in q for k in ("rows","shape","sculpture","cord","lens")): continue
        if q.get("on") not in anchors:
            raise Problem("who.wear.on","Attach to "+", ".join(anchors))
        bone,anchor = anchors[q["on"]]
        if "swing" in q:
            if bone!=len(joints): raise Problem("who.wear","Use swing on ground, or turn the joint with pose")
            swing += 1
            bone = swing
        R = rotate(*q.get("turn",[0,0,0])).T
        def attach(p):
            p = p@R+np.asarray(q.get("offset",0))
            if "grip" in q:
                if bone>=len(joints) or not joints[bone].startswith("hand_"): raise Problem("wear.grip","Attach a grip to hand_l or hand_r")
                suffix = joints[bone][-2:]
                p = p@body.frame(anchor-at["middle_01"+suffix],at["index_01"+suffix]-at["pinky_01"+suffix]).T
            return p*(reach if bone==skull else 1)+anchor
        c = q.get("color","accent")
        if "cord" in q: cord(attach(np.asarray(q["cord"])),q.get("radius",.45),c,bone)
        if "lens" in q:
            rx,rz = q["lens"]
            r = q.get("radius",.15)
            theta = np.linspace(0,2*np.pi,count+1)
            for sign in (-1,1):
                x = 3.35*m["spacing"]+rx*np.sin(theta)
                rim = xyz(sign*x,m["_brow"]-.55+.042*x*x,rz*np.cos(theta))
                cord(attach(rim),r,c,bone)
                if j<2:
                    glass = rim.mean(0)+np.array([0,-.38,0])
                    patch(attach(np.stack((rim,np.broadcast_to(glass,rim.shape)))),c,bone,-7.35)
                cord(attach(np.array([rim[count//4],[sign*7.4,-6,.3],[sign*7.7,0,.7],[sign*7.6,2,-.3]])),r,c,bone)
                cord(attach(np.array([[0,m["_brow"]-1.1,.6],rim[3*count//4+1]])),r,c,bone)
        if "rows" in q: tube([[*r,0][:5] for r in q["rows"]],bone,q)
        if "shape" in q or "sculpture" in q:
            from ..direct import primitive
            from .. import sculpture
            parts = sculpture.load(q["sculpture"]).meshes.values() if "sculpture" in q else [primitive(q["shape"],0,None,q.get("tube",.06))]
            for part in parts:
                factor = np.asarray(q.get("scale",1))
                if np.any(factor<=0): raise Problem("who.wear.scale","Use a positive scale, such as 0.3")
                p = attach(part.positions*factor*100)
                if q.get("reading"): screen.extend(range(size,size+len(p)))
                add(p,getattr(part,"corners",np.arange(len(p))),q.get("color","accent"),bone,-6,n=None if "grip" in q else norm(part.normals/factor)@R)
        if bone==skull: portrait_end = size
    v = np.vstack(rows).astype("f4")

    bare = (v[:,12]<-8.5)&(v[:,12]>-9.6)
    if skin.get("made"): v[bare,12] = -32-recipe(skin["made"])
    elif not head or not j:
        v[bare,10:12] = clay.told(age=m["age"],seed=w["seed"],size=skin.get("pores",1),freckles=skin.get("freckles",.18))
    else:
        v[bare,12] = -1
        v[v[:,12]==-10,12] = -4.22
    return v,np.concatenate(tri).astype("u4"),panels,hair,play,np.r_[(home-[0,0,human.EYES*reach])*.01,reach,start,portrait_end],ids,(throat,v,panels,under[ids]*.01),screen


def sample(p,offset,y,x):
    h,w = p.shape[:2]
    i,j = np.minimum(y.astype(int),h-2),np.minimum(x.astype(int),w-2)
    u,v = y-i,x-j
    return ((offset+i*w+j).reshape(-1,1)+[0,1,w,w+1],
            np.stack(((1-u)*(1-v),(1-u)*v,u*(1-v),u*v),-1).reshape(-1,4))


def around(z,h,d): return np.clip(.5+(z-h)/d,0,1)
