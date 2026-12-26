"""Branches, sprays and stones. The first triangles carry the silhouette, the last the finest tips."""
from copy import copy
from functools import lru_cache

import numpy as np

from .sculpt import Figure, norm, pigment, triangle_count, xyz
from .world import settle

# Height in metres, base radius and crown radius in heights, limbs, fall, leaf, length and colour.
KINDS = {
    "oak":       (10,.052,.72,21,.05,"round",.016,"#688630"),
    "birch":     (12,.014,.22,24,.18,"round",.009,"#97ab43"),
    "fir":       (13,.019,.185,76,.06,"needle",.009,"#305842"),
    "pine":      (16,.016,.22,47,.02,"needle",.012,"#456133"),
    "palm":      (9,.024,.42,19,.32,"blade",.093,"#568435"),
    "willow":    (10,.045,.51,18,.52,"blade",.022,"#889e3a"),
    "dead":      (8,.044,.43,12,0,"none",.01,"#796555"),
    "bush":      (1.3,.028,.69,18,.13,"round",.046,"#658030"),
    "fern":      (.65,.009,1.1,15,.46,"blade",.25,"#679b35"),
    "grass":     (.74,.004,.23,60,.29,"blade",.019,"#98a247"),
    "flowers":   (.51,.007,.44,13,.12,"round",.095,"#ffb753"),
    "mushroom":  (.25,.12,.56,1,.16,"round",.24,"#a44429"),
    "vine":      (3,.008,.07,36,.08,"heart",.083,"#648134"),
    "coral":     (1,.088,.63,14,-.08,"none",.04,"#f56c50"),
    "boulder":   (1,.2,.78,10,0,"none",.1,"#79746b"),
    "slab":      (.42,.2,2.4,9,0,"none",.1,"#827865"),
    "cliff":     (9,.2,.65,12,0,"none",.1,"#77695a"),
    "crystal":   (1.4,.2,.22,6,0,"none",.1,"#70b7ce")}
STONE = ("boulder","slab","cliff","crystal")


def plant(kind="oak", *, height=None, trunk=None, branching=None, spread=None, droop=None, leaf=None,
          leaf_size=None, color=None, seed=0, age=1):
    if kind not in KINDS:
        raise ValueError("Choose "+", ".join(KINDS))
    args = tuple(a if a is not None else b for a,b in zip((height,trunk,spread,branching,droop,leaf,leaf_size,color), KINDS[kind]))
    if args[0]<=0 or not 1<=args[3]<=128 or args[5] not in ("round","heart","blade","needle","none"):
        raise ValueError("Use positive height, 1 to 128 branches and round, heart, blade, needle or none for leaf")
    return growing(grown(kind,seed,*args),age)


def growing(mesh, age):
    if age == 1: return mesh
    if not 0 <= age <= 1: raise ValueError("Use age from 0 to 1")
    # Height comes first, then the limbs open out and the last leaves unfold.
    m = copy(mesh)
    p = mesh.positions.copy()
    bud = np.clip((age-.48)/.52,0,1)
    p += (mesh.buds-p)*(1-bud*bud*(3-2*bud))
    p *= np.array([max(age,.0001)**1.23]*2+[max(age,.0001)**.75])
    m.positions,m.age = p,age
    return settle(m)


@lru_cache(maxsize=80)
def grown(kind, seed, h, trunk, spread, branches, droop, leaf, length, color):
    rng = np.random.default_rng(seed)
    rand, normal = rng.uniform, rng.normal
    green = pigment(color)
    bark = green if kind in (*STONE,"coral") else pigment({"birch":"#dddbca","palm":"#8c704c","fern":"#778337",
            "flowers":"#487127","vine":"#565e32","mushroom":"#e9d6ac"}.get(kind,"#604635"))
    parts, cuts = [], []
    def add(p,n,paint,faces,tip=False):
        # Each row shares a cutting order and a colour. A bud remembers where its leaf began.
        rows,w = p.shape[:2]
        f = np.broadcast_to(np.asarray(paint).reshape(-1,3),(rows,3))
        look = np.column_stack((f,np.full(rows,.87),np.zeros(rows),np.full(rows,.95 if kind=="birch" else .9)))
        parts.append((p.reshape(-1,3),norm(n).reshape(-1,3),look.repeat(w,0),
                      (np.arange(rows)[:,None]*w+np.ravel(faces)).ravel(),np.repeat(p[:,0],w,0) if tip else p.reshape(-1,3)))
    def cut():
        cuts.append(sum(len(a[3]) for a in parts)//3)

    def tubes(path,radius,sides,paint=bark,rough=0):
        a = np.arange(sides)*2*np.pi/sides
        axis = norm(np.gradient(path,axis=1))
        x = norm(np.cross(axis[:,0],np.eye(3)[abs(axis[:,0]).argmin(1)]))
        y = norm(np.cross(axis,x[:,None]))
        x = np.cross(y,axis)
        n = x[:,:,None]*np.cos(a)[:,None]+y[:,:,None]*np.sin(a)[:,None]
        r = np.asarray(radius)*np.ones(path.shape[:2])
        r = r[:,:,None]*(1+rough*normal(size=(len(path),1,sides)))
        p = path[:,:,None]+r[...,None]*n
        u = np.arange(sides)
        i = np.arange(path.shape[1]-1)[:,None]*sides+u
        j = i-u+(u+1)%sides
        add(p.reshape(len(path),-1,3),n,paint,np.stack((i,j,i+sides,j,j+sides,i+sides),2))

    def leaves(p,a,b,paint,shape):
        # Finish carries the position on a leaf. Both the camera and sun cut the same outline.
        # Twist the tip a little, so glancing light catches one side of a spray.
        curl = .26*np.cross(norm(a),b)
        q = np.stack((p-b,p+b,p+a-b+curl,p+a+b-curl),1)
        n = norm(np.cross(a,b))
        n *= np.where(n[:,2:]<0,-1,1)
        add(q,n[:,None]+.38*norm(q-(p+.39*a)[:,None]),paint,[0,1,2,1,3,2],True)
        parts[-1][2][:,3:] = np.tile([[-1,0,shape*.01],[1,0,shape*.01],[-1,1,shape*.01],[1,1,shape*.01]],(len(p),1))
        parts[-1][4][:] = np.repeat(p,4,0)

    start = rand(0,6.28)
    def radial(a): return xyz(np.cos(a),np.sin(a),0)
    up = np.array([0.,0.,1.])
    a = start+2.4*np.arange(branches)+rand(-.28,.28,branches)
    out, side = radial(a), radial(a+np.pi/2)
    conifer = kind in ("fir","pine")
    if kind in ("boulder","slab","cliff"):
        # Round the corners of a block, then weather it with broad, slanting cuts.
        count = max(18,2*branches)
        angle = start+np.arange(count)*2*np.pi/count
        ring = radial(angle)
        v = np.linspace(-1.1,np.pi/2,13)[:,None]
        unit = np.cos(v)[:,:,None]*ring+np.sin(v)[:,:,None]*up
        q = unit/np.linalg.norm(unit,ord=4,axis=2,keepdims=True)
        q *= 1+.12*np.sin(q@out[0]*4+q[:,:,2]*3+.7)[:,:,None]+.053*np.cos(q@side[0]*6-3*q[:,:,2])[:,:,None]
        q[:,:,2] -= .21*q[:,:,0]+.15*np.maximum(q[:,:,1],0)
        q *= [spread,spread*rand(.69,1.09),1]
        n = norm(np.cross(np.roll(q,-1,1)-np.roll(q,1,1),np.gradient(q,axis=0)))
        n[-1] = up
        i = np.arange(count*12)
        j = i-i%count+(i+1)%count
        faces = np.stack((i,j,i+count,j,j+count,i+count),1)
        add(q.reshape(1,-1,3),n,green,faces)
        if kind=="boulder":
            small = q[::3,::3]
            d = radial(rand(0,6.28,11))*spread*rand(1,1.77,(11,1))
            p = d[:,None]+small.reshape(1,-1,3)*rand(.047,.24,(11,1,1))
            w = small.shape[1]
            i = np.arange(w*4)
            j = i-i%w+(i+1)%w
            add(p,np.broadcast_to(n[::3,::3].reshape(1,-1,3),p.shape),green*rand(.61,1.22,(11,1)),
                np.stack((i,j,i+w,j,j+w,i+w),1))
    elif kind in ("crystal","mushroom"):
        crystal, cap = kind=="crystal", kind=="mushroom"
        if cap: tubes(np.array([[up*-.03,up*.22,out[0]*.07+up*.68]]),[trunk*1.3,trunk*.84,trunk],16)
        z,r = (([.64,.59,.67,.85,.97,1],[0,1,.98,.78,.39,0]) if cap else
               ([-.2,.73,1],[1,1,0]))
        count = 32 if cap else max(4,branches)
        ring = radial(start+np.arange(count)*6.283185/count)
        q = np.array(z)[:,None,None]*up+np.array(r)[:,None,None]*spread*ring
        if cap:
            q += .07*out[0]
            q[:,:,2] += .016*np.cos(5*ring[:,0]+2*ring[:,1])*np.array(r)[:,None]
        elif crystal:
            q[1] += up*rand(-.12,.1,(count,1))
            q += np.array(z)[:,None,None]*out[0]*rand(.13,.38)
            q[-1] += side[0]*spread*.43
        v = np.roll(q,-1,1)
        p = np.stack((q[:-1],v[:-1],v[1:],q[1:]),2).reshape(-1,4,3)
        n = norm(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
        tint = green*rand(.51,1.35,(len(p),1))
        if crystal: tint[count:] *= 1.7
        if cap:
            tint[count:] = green
            tint[:count] = bark*.76
            n = norm((p-.07*out[0]-.61*up)*[1,1,2])
            n[:count] = -up
        else: n = n[:,None]+.15*norm(p-p.mean(1,keepdims=True))
        add(p,n,tint,[0,1,2,0,2,3])
    elif kind in ("grass","fern","flowers","palm"):
        palm, grass = kind=="palm", kind=="grass"
        root = .14*out[0]+.86*up if palm else np.zeros(3)
        if palm:
            v = np.linspace(0,1,36)[:,None]
            tubes((up*(.89*v-.03)+out[0]*.14*v*v)[None],trunk*(.82+.57*np.exp(-v[:,0]*9)+.06*np.sin(79*v[:,0])),14)
        run = rand(.24,1,(branches,1))
        t = np.linspace(0,1,7)[None,:,None]
        reach = spread*run*out
        lift = rand(.71,1.12,(branches,1))*(.36 if palm else 1)
        path = root+t*reach[:,None]*(.42+.58*t)+up*t*(lift[:,None]-droop*run[:,None]*t)
        if palm: path += up*(.31*t-.52*t*t)*run[:,None]
        if kind=="fern":
            path += up*(.45*t-.85*t*t)*run[:,None]
        if grass:
            path += out[:,None]*np.sqrt(rand(0,1,(branches,1,1)))*spread*1.8
            path += t*t*(side*rand(-.22,.22,run.shape)+out*run*.14)[:,None]
            path[:,:,2] *= rand(.24,1.12,(branches,1))
            path += .12*t*t*(1-t)*side[:,None]+.08*t*t*out[:,None]
            path[:,:,2] *= 1-.24*run*t[0,:,0]**3
            path[:,:,2] -= .032
            width = (side[:,None]+.61*out[:,None]*t)*length*.39*(1-t**1.4)
            p = np.stack((path-width,path+width),2).reshape(branches,-1,3)
            i = 2*np.arange(6)
            tint = green*rand(.37,1.29,(branches,1))
            tint *= [.73,1,.89]
            tint[::7] *= [2.24,.96,.58]
            add(p,np.repeat(norm(np.cross(side[:,None],np.gradient(path,axis=1))),2,1),
                tint,np.stack((i,i+1,i+2,i+1,i+3,i+2),1),True)
            parts[-1][2][:,:3] *= (.17+.91*np.tile(np.repeat(t.ravel(),2),branches))[:,None]
            parts[-1][2][:,4] = np.tile(np.repeat(t.ravel(),2),branches)
            parts[-1][2][:,5] = .20
            cut()
            stalk = path[::27]
            tubes(stalk,trunk*(1-.69*t[:,:,0]),3,green*[1.42,.91,.52])
            leaves(stalk[:,-1],.18*up+.044*out[::27],side[::27]*.017,green*[1.62,1.13,.73],15)
            for k in range(3):
                d = radial(a[::6]+2.094*k)
                leaves(path[::6,2],.092*d+.038*up,.06*np.cross(d,up),green*[.42,.78,.67],3)
        else:
            tubes(path,trunk*(1-.89*t[:,:,0]),4)
            count = 9 if kind=="flowers" else 51 if palm else 32
            j = np.arange(count*branches)//count
            u = (np.arange(len(j))%count)/count
            if kind=="flowers":
                p = path[j,-1]
                d = radial(6.28*u+a[j])
                leaves(p,length*(d+up*.34),length*.39*np.cross(up,d),green*rand(.8,1.3,(len(j),1)),7)
                leaves(path[:,2],out*.25+up*.06,side*.05,bark,2)
            else:
                k = .89+5.1*u
                i = k.astype(int)
                p = path[j,i]+(path[j,i+1]-path[j,i])*(k-i)[:,None]
                tangent = norm(path[j,i+1]-path[j,i])
                d = side[j]*np.where(np.arange(len(j))%2,1,-1)[:,None]+(.38+.34*u[:,None])*tangent
                d += up*(.09-.55*u[:,None]+rand(-.18,.18,(len(j),1)))
                size = length*(1-u**2)[:,None]*rand(.79,1.18,(len(j),1))
                leaves(p,d*size,norm(np.cross(side[j],np.cross(d,tangent)))*size*(.14 if palm else .25),
                       green*rand(.42,1.18,(len(j),1)),4 if palm else 16)
    else:
        low = {"oak":.22,"bush":.024,"fir":.07,"pine":.48,"willow":.33,"coral":.11,"vine":.01}.get(kind,.26)
        z = np.linspace(low,.98,branches)[:,None]
        # A few long turns and a finer one, carried through the forks.
        phase = rand(0,6,3)
        def bole(t):
            wave = t*xyz(5,9,0)+phase
            sway = np.sin(wave)-np.sin(phase)+.3*(np.sin(2.6*wave)-np.sin(2.6*phase))
            return t*up+sway*[1,1,0]*(.006 if conifer else .011 if kind=="birch" else .021)+t*out[0]*rand_lean
        rand_lean = rand(-.035,.035) if conifer else rand(-.1,.1)
        roots = bole(z)
        if kind=="vine": roots = z*up+out*spread
        reach = (1-z)**(.87 if conifer else .48)*rand(.66,1.21,z.shape)
        if kind=="pine": reach = 1.2*np.sqrt(reach)
        if kind=="oak": reach = np.minimum(reach,.78)*(1-.18*np.exp(-((z-.29)/.12)**2))
        if kind=="birch": reach *= .8
        width = spread*reach*out
        lift = (1-z)*rand(.28,.8,z.shape)
        if kind=="oak": lift *= .69
        if kind=="birch": lift *= 1.18
        if conifer: lift *= .49 if kind=="pine" else .12
        t = np.linspace(0,1,6 if conifer else 21)[None,:,None]
        bend = side*reach*rand(-.14,.14,z.shape)+up*(rand(-.31,.24,z.shape)*lift-droop*reach*.64)
        if kind=="willow":
            # Long arches carry short, nearly vertical sprays at their outer ends.
            bend += up*(1-z)*droop*.89
            lift += droop*reach*.21
        wave = normal(size=(branches,3))*(.009 if conifer else .027)*reach
        limbs = roots[:,None]+t*(width+up*(lift-droop*reach*.21))[:,None]+4*t*(1-t)*bend[:,None]
        limbs += np.sin(t*8)*wave[:,None]+np.sin(t*17)*np.roll(wave,1,0)[:,None]*.33
        # Lateral shoots leave both sides of each limb.
        j = np.repeat(np.arange(branches),7 if conifer else 14)
        u = rand(.09 if conifer else .34,1,(len(j),1))
        if kind=="willow": u = .43+.57*u
        where = u*(limbs.shape[1]-1)
        k = where[:,0].astype(int)
        p = limbs[j,k]+(limbs[j,k+1]-limbs[j,k])*(where-k[:,None])
        fan = np.where(np.arange(len(j))%2,1,-1)[:,None]*side[j]
        size = (.26+.74*reach[j])*(.078 if conifer else .186)
        step = size*(fan*rand(.23,1.1,u.shape)+out[j]*rand(-.31,.79,u.shape)+up*rand(-.12,1.08,u.shape))
        if kind=="oak": size *= 1.12
        if kind=="birch":
            step *= [.55,.55,.52]
            size *= .64
        if conifer: step = (.74*fan+.69*out[j]+up*rand(-.78,.24,u.shape))*size
        if kind=="pine": step += up*size*.67
        if kind=="willow": step *= [.82,.82,.64]
        tips = p+step
        if kind=="willow":
            fall = np.minimum(droop*rand(.22,1,u.shape),np.maximum(0,tips[:,2:]-.19))
        if leaf!="none":
            tubes(np.array([[-.025*up,roots[-1]]]),[trunk,.002],3)
            if conifer:
                k = rng.permutation(branches)
                for group in (k[:18],k[18:]):
                    d = limbs[group,-1]-roots[group]
                    leaves(roots[group],d*1.15,(side[group]*.83+up*.51)*reach[group]*spread,green*rand(.53,1.12,(len(group),1)),15)
                    cut()
            else:
                k = rng.permutation(len(j))
                for group in (k[:48],k[48:]):
                    if kind=="willow":
                        leaves(tips[group],-up*fall[group],fan[group]*size[group]*.29,green*.77,14)
                    else:
                        leaves(tips[group]-up*size[group]*.7,up*size[group]*1.37,fan[group]*size[group]*.8,green*.77,18)
                    cut()
            if not conifer:
                tubes(limbs[:,::5],trunk*(1-z)**.91*[.47,.32,.2,.12,.018],3)
            k = rng.permutation(len(j))
            cross = norm(np.cross(step[k],up)+.024*up)*size[k]
            leaves(p[k],1.24*step[k],cross*.52,green*rand(.45,1.08,u.shape),15 if conifer else 18)
            if not conifer and kind!="willow":
                for sign in (-1,1):
                    leaves(tips[k],.67*step[k]+sign*.54*cross,cross*.47,green*rand(.51,1.12,u.shape),18)
            cut()
        trunk_z = np.linspace(-.028,1,19 if conifer else 57)[:,None]
        spine = bole(trunk_z)
        if kind=="vine":
            spine = np.vstack((-up*.025,roots))
            trunk_z = spine[:,2:]
        radius = trunk*np.maximum(.021,1-trunk_z[:,0])**.91
        radius *= 1+.58*np.exp(-np.maximum(trunk_z[:,0],0)*29)
        tubes(spine[None],radius,7 if conifer else 22,rough=.09)
        base = len(parts)
        taper = (.032+.63*(1-t[:,:,0])**1.26+.26*np.exp(-t[:,:,0]*17))
        tubes(limbs,trunk*(1-z)**.91*taper*rand(.48,1.04,z.shape),4 if conifer else 8,rough=.065)
        if not conifer and kind not in ("vine","bush","coral"):
            foot = out[:9]*trunk
            v = np.linspace(0,1,10)[None,:,None]
            root = bole(2.4*trunk*(1-v)**2)+foot[:,None]*(3.6*v*v)-up*trunk*v*.67
            root += side[:9,None]*.41*trunk*np.sin(6*v)
            tubes(root,trunk*(.68-.62*v[:,:,0]),9,rough=.16)
            stump = roots[::6]
            tubes(np.stack((stump,stump+out[::6]*trunk*1.6+up*.038,stump+out[::6]*trunk*2+up*.041),1),
                  trunk*np.array([.35,.18,.001]),7)
        v = np.linspace(0,1,3 if conifer else 5)[None,:,None]
        shoots = p[:,None]+step[:,None]*v+fan[:,None]*size[:,None]*.112*np.sin(4*v)
        tips = shoots[:,-1]
        tubes(shoots,size*(.13 if kind=="coral" else .047)*(1-.92*v[:,:,0]),3 if conifer else 5)
        if kind=="willow":
            tips = tips-up*fall
            tubes(np.stack((shoots[:,-1],tips),1),[.0016,.0004],3)
        if leaf!="none":
            i = np.repeat(np.arange(len(j)),3 if conifer or kind=="bush" else 5 if kind=="birch" else 8)
            delta = norm(normal(size=(len(i),3))+up*.19)*size[i]*rand(.18,.64,(len(i),1))
            start = tips[i]+(shoots[i,-2]-tips[i])*rand(0,1,(len(i),1))
            if kind=="willow":
                start = tips[i]+(shoots[i,-1]-tips[i])*rand(0,1,(len(i),1))
                delta = .39*delta-up*size[i]*.28
            if kind=="oak": delta += size[i]*(.16*up+.12*out[j[i]])
            if conifer: delta *= [.84,.84,.54]
            tubes(np.stack((start,start+delta),1),size[i]*[.009,.001],3)
            cut()
            k = np.repeat(np.arange(len(i)),3 if conifer or kind=="bush" else 6)
            rng.shuffle(k)
            center = start[k]+delta[k]*rand(.09,1,(len(k),1))
            a = norm(normal(size=center.shape)+norm(delta[k])*.91-up*droop)
            b = norm(np.cross(a,normal(size=a.shape)))
            scale = length*rand(1.62,3.03,(len(k),1))*(.53 if kind=="bush" else 1)
            if kind=="fir": scale *= 1.53
            if kind=="willow":
                a = norm(a-1.6*up)
                scale *= .73
            tint = green*rand(.43,1.24,(len(k),1))*(.52+center[:,2:]*.71)
            tint[:,0] *= rand(.65,1.36,len(k))
            tint[rand(0,1,len(k))<.025] *= [1.84,.54,.32]
            shape = dict(needle=5,blade=4,round=1 if kind=="oak" else 2,heart=3)[leaf]
            leaves(center,a*scale,b*scale*(.31 if conifer else .44),tint,10+shape)
            if kind in ("oak","birch","willow","bush"):
                # Single leaves break the outline, especially at the ends of sprays.
                leaves(center+a*scale*.72,norm(a+.48*b)*scale*.44,b*scale*.16,tint*[1.08,1.15,.92],shape)
            cut()
    if kind in ("oak","birch","fir","pine","willow","palm","bush","grass"):
        crown = len(parts)
        # Ground details belong to the tree so clearing a path clears its litter too.
        count = 24 if kind=="grass" else 128
        scale = min(.12/h,.15)
        d = radial(rand(0,6.28,count))
        p = d*rand(0,spread*1.18,(count,1))+up*scale*.053
        e = radial(rand(0,6.28,count))
        size = scale*rand(.51,1.26,(count,1))
        leaves(p,(e+up*.09)*size,np.cross(e,up)*size*.48,pigment("#87542c")*rand(.41,1.36,(count,1)),1)
        # Small, partly buried stones catch the light among the leaves.
        pebble = np.vstack((radial(1.047*np.arange(6)),up*.67))
        i = np.arange(6)
        add(p[:8,None]+scale*pebble*rand(.07,.31,(8,1,1)),np.broadcast_to(pebble+up*.24,(8,7,3)),
            pigment("#7a6956")*rand(.38,1.17,(8,1)),np.stack((i,(i+1)%6,i*0+6),1))
        if kind!="grass":
            x = p[:12]
            tubes(np.stack((x,x+e[:12]*scale,x+(2*e[:12]+.4*d[:12])*scale),1),scale*np.array([.073,.043,.021]),3)
            if kind in ("birch","oak","pine","fir","palm"):
                x = p[:17]
                v = np.linspace(0,1,5)[None,:,None]
                if seed%5==1:
                    log = x[:1,None]+up*.007+v*d[:1,None]*.33
                    tubes(log,[.009,.012,.011,.009,.0001],8,rough=.17)
                # Interleave fine undergrowth with the larger fronds.
                j = np.repeat(np.arange(len(p)),5)
                shoot = radial(rand(0,6.28,len(j)))
                length_ = scale*rand(.46,2.8,(len(j),1))
                leaves(p[j],length_*(.58*shoot+up),np.cross(shoot,up)*scale*.15,
                       pigment("#829039")*rand(.32,1.03,(len(j),1)),4)
                j = np.repeat(np.arange(len(x)),9)
                stem = radial(rand(0,6.28,len(j)))
                leaves(x[j],scale*(stem*3.7+up*rand(.6,4.3,(len(j),1))),scale*np.cross(stem,up),
                       pigment("#5c7726")*rand(.41,1.3,(len(j),1)),16)
        if len(cuts)==5:
            # Put the forest floor just after the trunk. Bring it in before the individual leaves.
            parts[base:] = parts[crown:]+parts[base:crown]
            extra = sum(len(a[3]) for a in parts)//3-cuts[-1]
            cuts[3] += extra
            cuts[4] += extra
    if not cuts or kind=="grass": cut()
    p,n,f,indices,bud = zip(*parts)
    order = np.concatenate([q+k for q,k in zip(indices,np.cumsum([0]+list(map(len,p))))])
    p = np.concatenate(p)
    scale = h/max(.001,p[:,2].max())
    mesh = Figure(p*scale,np.concatenate(n),np.concatenate(f).astype("f4"),order.astype("u4"))
    if kind in STONE: mesh.surface[:,5] = .74
    if kind=="mushroom": mesh.surface[-len(parts[-1][0]):,5] = .31
    if kind=="crystal": mesh.surface[:,3:6] = .23,.41,1
    mesh.buds = np.asarray(np.concatenate(bud)*scale,"f4")
    mesh.cuts = tuple(cuts)
    mesh.radius = np.linalg.norm(mesh.positions[:,:2],axis=1).max()
    mesh.rule = kind,seed,(h,trunk,spread,branches,droop,leaf,length,color)
    return settle(mesh)


def scatter(ground, barriers, radius, *, count=500, slope=(0,60), height=(-1e9,1e9), size=(.8,1.25),
            seed=0, lean=0, clumps=.25, stand=None):
    """Sample in proportion to face area, then leave room round every foot."""
    from scipy.spatial import cKDTree
    from .swarm import turns
    rng = np.random.default_rng(seed)
    m = ground.mesh
    q = m.positions @ ground.transform.T+ground.position
    a,b,c = (q[m.corners] if hasattr(m,"corners") else q).reshape(-1,3,3).transpose(1,0,2)
    cross = np.cross(b-a,c-a)
    area = np.linalg.norm(cross,axis=1)
    n = cross/np.maximum(1e-12,area[:,None])
    low,high = np.cos(np.radians(slope))
    area[(n[:,2]<high-1e-7)|(n[:,2]>low+1e-7)] = 0
    if getattr(m,"alive",0)==20:
        area[np.rint(m.surface[m.corners[::3],5]*128).astype(int)%16==0] = 0
    area[(np.maximum.reduce([a[:,2],b[:,2],c[:,2]])<height[0])|
         (np.minimum.reduce([a[:,2],b[:,2],c[:,2]])>height[1])] = 0
    total = area.cumsum()
    i = np.searchsorted(total,rng.random(count)*total[-1],side="right") if total[-1] else np.array([],int)
    u,v = rng.random((2,len(i),1))
    u = np.sqrt(u)
    p = a[i]*(1-u)+(b[i]*(1-v)+c[i]*v)*u
    scale = rng.uniform(*size,len(i))
    mountain = stand=="fir" and len(i)>1 and np.ptp(q[:,2])>25
    if mountain:
        # Compare each foot with the neighbouring slope. Hollows hold water and shelter seedlings.
        tree_line = min(height[1],q[:,2].max())
        high = np.clip((p[:,2]-max(height[0],q[:,2].min()))/max(1,tree_line-max(height[0],q[:,2].min())),0,1)
        _,near = cKDTree(p[:,:2]).query(p[:,:2],k=min(13,len(i)))
        hollow = np.clip((p[near,2].mean(1)-p[:,2])*.23,-.45,.45)
        scale *= (1-.64*high**3)*np.where(rng.random(len(i))<.24,.44,1.)
    r = radius*scale
    keep = (p[:,2]>=height[0])&(p[:,2]<=height[1])
    if mountain:
        keep &= rng.random(len(i))<.91+hollow-.81*high**3
    for close,margin,boxes in barriers:
        gap = np.full(len(p),np.inf)
        for lo,hi in boxes:
            d = np.maximum(0,np.maximum(lo[:2]-p[:,:2],p[:,:2]-hi[:2]))
            gap = np.minimum(gap,np.linalg.norm(d,axis=1))
        keep &= gap<=margin if close else gap>margin+r
    if clumps:
        x,y = p[:,:2].T/max(1e-4,np.sqrt(total[-1]/count)*1.6)
        patch = np.sin(x+.71*y+seed)+np.sin(y-.36*x)+np.cos(2.7*x-1.9*y)+.53*np.cos(.32*y+seed)
        keep &= rng.random(len(i)) < 1-clumps+clumps*np.clip(.44+.44*patch,0,1)
    # At most one candidate per cell bounds the neighbour search even on a tiny surface.
    j = np.flatnonzero(keep)
    if len(j)>1 and radius>0:
        cell = np.floor(p[j,:2]/(radius*size[1])).astype(np.int64)
        j = j[np.unique(cell,axis=0,return_index=True)[1]]
        x,y = cKDTree(p[j,:2]).query_pairs(2*radius*size[1],output_type="ndarray").T
        a,b = j[x],j[y]
        overlap = np.linalg.norm(p[a,:2]-p[b,:2],axis=1)<r[a]+r[b]
        # Keep the first in each neighbourhood. Its losers no longer get to reject their neighbours.
        a,b = np.minimum(a,b)[overlap],np.maximum(a,b)[overlap]
        while len(a):
            first = np.ones(len(i),bool)
            first[b] = False
            keep[b[first[a]]] = False
            live = keep[a]&keep[b]
            a,b = a[live],b[live]
        j = j[keep[j]]
    turn = turns([0,0,1],rng.uniform(0,6.283,len(j)))
    if lean:
        axis = n[i[j]]
        turn = turns(np.cross([0,0,1],axis),lean*np.arccos(np.clip(axis[:,2],-1,1))) @ turn
    tint = rng.uniform(.72,1.17,(len(j),1))*rng.uniform(.88,1.12,(len(j),3))
    if stand=="grass" and len(j):
        turn[:,:,:2] *= np.clip(np.sqrt(total[-1]*.5/len(j))/max(.001,radius),1,1.92)
    return p[j],turn*scale[j,None,None],tint,j


def cover(scene, names, requests, cache):
    from hashlib import blake2b
    from .scene import bounds, corners
    from .schema import Problem
    from .swarm import Swarm
    labeled = [*names, *(getattr(o,"owner",None) for o in scene.objects[len(names):])]
    objects = list(scene.objects)
    def find(name):
        indices = [i for i,k in enumerate(labeled) if k and (k==name or k.startswith(name+"."))]
        if not indices: raise Problem("cover", f"Nothing called {name}. Give the name of an object")
        return indices
    for keys,options in requests:
        opts = dict(options)
        on = opts.pop("on")
        for field in ("slope","height","size"):
            if field in opts and opts[field][0]>opts[field][1]:
                raise Problem("cover."+field,"Give the lower limit first")
        ground = objects[find(on)[0]]
        ids = [i for i,key in enumerate(labeled) if key in keys]
        if any(hasattr(objects[i],"records") for i in ids):
            raise Problem("cover","Give cover one thing or a group without copies")
        barriers = []
        for close in (False,True):
            near = opts.pop("near" if close else "away",{})
            if isinstance(near,str): near = [near]
            if not isinstance(near,dict): near = dict.fromkeys(near,5 if close else 0)
            if not close:
                near = {**{k:0 for k,o in zip(labeled,objects) if k and k!=on and k.split(".")[-1] in ("road","roads","water")
                           and not (scene.reflection_z is not None and o.material.reflection)},**near}
            for k,margin in near.items():
                barriers.append((close,margin,[bounds(objects[i]) for i in find(k)]))
        low,high = opts.get("height",(-1e9,1e9))
        if scene.reflection_z is not None: low = max(low,scene.reflection_z+.001)
        opts["height"] = low,high
        radius = 0
        if len(ids)==1 and hasattr(objects[ids[0]].mesh,"rule"):
            opts["stand"] = objects[ids[0]].mesh.rule[0]
        for i in ids:
            o = objects[i]
            if hasattr(o.mesh,"rule"):
                kind,seed,args = o.mesh.rule
                meshes = [grown(kind,seed+k,*args) for k in range(8)]
                if not o.transform[:2,2].any() and not opts.get("lean"):
                    width = max(m.radius for m in meshes)
                    # Crowns interlace. Leave elbow room at the trunk, not at the furthest leaf.
                    width *= {"birch":.20,"oak":.41,"palm":.31,"fir":.34,"pine":.42,"willow":.64,
                              "bush":.44,"fern":.34,"grass":.22}.get(kind,1)
                    radius = max(radius,width*np.linalg.norm(o.transform[:2,:2],2)+np.linalg.norm(o.position[:2]))
                    continue
            else: meshes = [o.mesh]
            box = np.vstack([corners(m) for m in meshes]) @ o.transform.T+o.position
            radius = max(radius,np.linalg.norm(box if opts.get("lean") else box[:,:2],axis=1).max())
        m = ground.mesh
        key,source = tuple(keys),m
        if m.positions.flags.writeable:
            digest = blake2b(digest_size=16)
            for a in (m.positions,getattr(m,"corners",())): digest.update(np.ascontiguousarray(a))
            source = digest.digest()
        signature = source,ground.position.tobytes(),ground.transform.tobytes(),repr((barriers,opts,radius))
        if key not in cache or cache[key][0]!=signature:
            cache[key] = signature,scatter(ground,barriers,radius,**opts),{}
        p,turn,tint,j = cache[key][1]
        for i in ids:
            o = objects[i]
            saved = cache[key][2]
            state = id(o.mesh),o.position.tobytes(),o.transform.tobytes(),o.material,o.casts_shadow,getattr(o,"traced",True)
            if i in saved and state==saved[i][0]:
                many = copy(saved[i][1])
            elif not len(j):
                many = Swarm(o.mesh,[])
            else:
                many = Swarm.of(o,turn,p)
                many.records[:,24:27] *= tint
                many.ids = j
                saved[i] = state,many
            if hasattr(o,"studio_primitive"): many.studio_primitive = o.studio_primitive
            many.owner = labeled[i]
            many.covered = True
            scene.objects[i] = many


@lru_cache(maxsize=16)
def reduced(points, indices, want):
    """Keep a mesh's paint and normals. Only the order of corners changes, shared by all copies."""
    from .lighter import thin
    p = np.frombuffer(points,"f4").reshape(-1,3)
    if indices is None:                         # s.mesh expands faces. Join shared edges again before thinning.
        p,first,f = np.unique(p,axis=0,return_index=True,return_inverse=True)
        face = first[thin(p,f,want)]
    else:
        face = thin(p,np.frombuffer(indices,"u4"),want)
    order = np.asarray(face.ravel(),"u4")
    order.flags.writeable = False
    return order


def seen(scene, camera, aspect, height):
    """Keep a margin for shadows. Only trees that can be seen need their finest leaves."""
    from .swarm import Swarm
    view = camera.matrix(aspect)
    sides = np.array([view[3]+s*view[k] for k in (0,1) for s in (1,-1)])
    sides /= np.linalg.norm(sides[:,:3],axis=1,keepdims=True)
    for i,o in enumerate(list(scene.objects)):
        plant = hasattr(o.mesh,"rule")
        if not plant and not getattr(o,"covered",False): continue
        if not hasattr(o,"records"):
            o = Swarm.of(o,np.eye(3)[None],np.zeros((1,3)))
        if not o.count: continue
        p = o.records[:,3:12:4]
        visible = lambda q: ((q @ sides[:,:3].T+sides[:,3]) > -2*o.reach[:,None]).all(1)
        keep = visible(p)
        if scene.reflection_z is not None: keep |= visible(p*[1,1,-1]+[0,0,2*scene.reflection_z])
        if not plant:
            # Give the engine its own near, middle and distant swarms for shapes it can recut.
            mesh = o.mesh
            trim = (384 < triangle_count(mesh) <= 50000 and
                    not any(hasattr(mesh,k) for k in ("seen","skin","bones","smoke","alive")))
            if trim or hasattr(mesh,"seen"):
                distance = np.linalg.norm(p-camera.eye,axis=1)
                level = np.searchsorted([5,23],distance/np.maximum(.001,o.reach))
                for k in range(3):
                    part = o.subset(keep & (level==k))
                    if trim and k and part.count:
                        indices = np.asarray(mesh.corners,"u4").tobytes() if hasattr(mesh,"corners") else None
                        order = reduced(np.asarray(mesh.positions,"f4").tobytes(),indices,360 if k==1 else 84)
                        if len(order):
                            part.mesh = copy(mesh)
                            part.mesh.corners = order
                    part.known_as = f"cover.{i}.{k}"
                    if k: scene.objects.append(part)
                    else: scene.objects[i] = part
            else:
                scene.objects[i] = o.subset(keep)
            continue
        kind,seed,args = o.mesh.rule
        variants = 8 if o.count>1 else 1
        for j in range(variants):
            which = keep if variants==1 else keep & ((o.ids if o.ids is not None else np.arange(o.count))%variants==j)
            part = o.subset(which)
            if j: part.mesh = growing(grown(kind,seed+j,*args),getattr(o.mesh,"age",1))
            mesh,r = part.mesh,part.records
            part.known_as = f"plant.{i}.{j}"
            if j: scene.objects.append(part)
            else: scene.objects[i] = part
            if not part.count: continue
            h = args[0]
            delta = r[:,3:12:4]+r[:,2:12:4]*h*.5-camera.eye
            dots = height*.5*np.linalg.norm(view[1,:3])*h*np.linalg.norm(r[:,2:12:4],axis=1)/np.maximum(.001,np.linalg.norm(delta,axis=1))
            cuts = mesh.cuts
            # This mesh supplies its own finish. The unused metal channel and data.w bracket the draw.
            r[:,29:31] = 0,-22
            if kind not in STONE: r[:,32:34] = getattr(scene,"wind",(0,0))
            r[:,34] = h*max(.0001,getattr(mesh,"age",1))**.75
            r[:,35] = cuts[-1]
            if kind=="grass":
                r[:,35] = 12*np.ceil(np.clip(dots/84,.12,1)*args[3])
                r[:,35] += 2*np.ceil(np.clip((dots-84)/87,0,1)*(cuts[1]-cuts[0])*.5)
            if len(cuts)==5:
                # Overlap the two trunks until the finer one has reached the crown.
                far,middle,coarse,wood,full = cuts
                if not getattr(o,"covered",False): dots *= 5
                elif kind in ("fir","pine"): dots *= .56
                elif kind in ("bush","willow"): dots *= 1.53
                elif kind=="birch": dots *= 1.17
                r[:,35] = 2*np.ceil(np.interp(dots,[24,102,215,365,690],[far,middle,coarse,wood,full])*.5)
                r[:,29] = 2*np.floor(np.interp(dots,[293,420,670],[6,middle,coarse],left=0)*.5)
            part.drawn = int(np.sum(r[:,35]-r[:,29],dtype=float))
