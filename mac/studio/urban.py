"""One mesh for the blocks, swarms for trees, lamps and moving traffic."""
from copy import copy, deepcopy
from functools import lru_cache
import numpy as np
from ashen_core import Mesh

from .sculpt import Figure, norm, pigment, triangle_count
from .swarm import Swarm, turns
from .world import settle

ROAD, WALK, SHOP, BRICK, STONE, GLASS, TRIM, ROOF, LAMP, SIGN, AWNING, SIGNAL, TREE, CAR, GRASS = range(15)
SLATE, IRON, LIGHT = "#424750", "#34343a", "#ffdfae"


def ring(n, radius, angle=0, square=0):
    a = np.arange(n)*2*np.pi/n
    r = radius/np.maximum(abs(np.cos(a)),abs(np.sin(a)))**square
    return np.column_stack((np.cos(a+angle)*r,np.sin(a+angle)*r))


def rect(w,d):
    return np.array([[w,-d],[w,d],[-w,d],[-w,-d]])*.5


class Blocks:
    def __init__(self,course=()):
        self.course = course
        self.boxes, self.faces, self.dice = [], [], .5
        self.trees, self.posts, self.grove = [], [], []

    def box(self, kind, paint, x,y,w,d,lo,hi):
        for z in self.course:
            if lo<z<hi:
                self.boxes.append((x,y,w,d,lo,z,*pigment(paint),self.dice,kind))
                lo = z
        self.boxes.append((x,y,w,d,lo,hi,*pigment(paint),self.dice,kind))

    def loft(self, kind, paint, x,y,a,b,lo,hi):
        for z in self.course:
            if lo<z<np.min(hi):
                cut = a+(b-a)*((z-lo)/(np.asarray(hi)-lo)).reshape(-1,1)
                self.shell(kind,paint,x,y,a,cut,lo,z)
                lo,a = z,cut
        self.shell(kind,paint,x,y,a,b,lo,hi)

    def shell(self,kind,paint,x,y,a,b,lo,hi):
        # The same outline, turned or cut back at the next floor. Close the roof.
        bottom, top = (np.column_stack((p+[x,y], np.broadcast_to(z,len(p)))) for p,z in ((a,lo),(b,hi)))
        self.faces.append((np.stack((bottom,np.roll(bottom,-1,0),np.roll(top,-1,0),top),1),kind,paint,self.dice))
        mid = np.broadcast_to(top.mean(0),top.shape)
        lid = (ROOF,SLATE) if kind==GLASS else (kind,paint)
        self.faces.append((np.stack((top,np.roll(top,-1,0),mid,mid),1),*lid,self.dice))

        if self.course:
            mid = np.broadcast_to(bottom.mean(0),bottom.shape)
            self.faces.append((np.stack((np.roll(bottom,-1,0),bottom,mid,mid),1),TRIM,IRON,self.dice))

    def tube(self, kind, paint, path, n=6):
        # A tapering pole or bough. Carry the section round each bend.
        p = np.asarray(path)
        axis = norm(np.gradient(p[:,:3],axis=0))
        side = norm(np.cross(axis,[1,0,0] if abs(axis[0,0])<.8 else [0,1,0]))
        a,b = ring(n,1).T
        rim = p[:,None,:3]+p[:,None,3:]*(a[:,None]*side[:,None]+b[:,None]*np.cross(axis,side)[:,None])
        next_ = np.roll(rim,-1,1)
        strip = np.stack((rim[:-1],next_[:-1],next_[1:],rim[1:]),2)
        self.faces.append((strip.reshape(-1,4,3),kind,paint,self.dice))

    def ledges(self, walls, kinds, pitch, square):
        # Only street fronts need projecting stonework. Match the bays cut by the shader.
        p = walls[:,:4].reshape(-1,4,3)
        kind = kinds.repeat(4)
        side = p[:,1]-p[:,0]
        out = norm(np.cross(side,[0,0,1]))
        street = (p[:,0]*out).sum(1)/pitch-.5*int(square)
        front = ((kind==BRICK)|(kind==STONE)) & (p[:,0,2]==5) & ((-street%1)*pitch<14)
        brick = kind[front]==BRICK
        count = np.maximum(1,np.round(np.linalg.norm(side[front],axis=1)/np.where(brick,2.75,2.2))).astype(int)
        story = np.where(brick,3.7,3.85)
        floors = np.minimum(4,((p[front,2,2]-5.3)/story+.14).astype(int))
        i = np.repeat(np.arange(len(count)),count*floors)
        j = np.arange(len(i))-np.r_[0,np.cumsum(count*floors)][i]
        axis = side[front][i]/count[i,None]
        at = p[front,0][i]+(j%count[i]+.5)[:,None]*axis
        at[:,2] += story[i]*(j//count[i]+.5)
        along = axis*np.where(brick[i],.32,.39)[:,None]
        for top in (False,True):
            z = np.where(brick[i],1.11,1.36)[:,None]*(1 if top else -1)
            edge = at+z*[0,0,1]
            nose = edge+out[front][i]*(.19 if top else .29)
            back = edge+[0,0,.26 if top else -.19]
            a,c,d = (back,nose,edge) if not top else (edge,nose,back)
            for left,right in ((a,c),(c,d)):
                self.faces.append((np.stack((left-along,left+along,right+along,right-along),1),TRIM,"#b6aa94",.5))
            for sign in (-1,1):
                u,v = (a,d) if sign>0 else (d,a)
                self.faces.append((np.stack((u,c,v,v),1)+sign*along[:,None],TRIM,"#b6aa94",.5))

    def mesh(self, weather, pitch=None):
        # Each face shares four corners. Finish carries the building's seed, the part and the weather.
        x,y,w,d,lo,hi,*look = np.array(self.boxes,"f4").T
        xy = rect(2,2)[None]*np.stack((w,d),1)[:,None]*.5+np.stack((x,y),1)[:,None]
        v = np.concatenate([np.concatenate((xy,np.broadcast_to(z[:,None,None],(*xy.shape[:2],1))),2) for z in (lo,hi)],1)
        q = [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]]
        walls = v[:,q]
        if pitch:
            self.ledges(walls,look[-1],pitch,bool(weather&4))
        faces = [walls.reshape(-1,4,3)]
        looks = [np.repeat(np.stack(look,1),6,0)]
        for p,kind,paint,dice in self.faces:
            faces.append(p)
            looks.append(np.broadcast_to([*pigment(paint),dice,kind],(len(p),5)))
        p, look = np.concatenate(faces).astype("f4"), np.concatenate(looks).astype("f4")
        normal = np.cross(p[:,1]-p[:,0],p[:,3]-p[:,0])
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
        finish = np.column_stack((look[:,:4],look[:,4]*0,(look[:,4]+16*weather)/128))
        ids = np.arange(len(p),dtype="u4")[:,None]*4+[0,1,2,0,2,3]
        ids = ids.reshape(-1,3)[np.column_stack((np.ones(len(p),bool),np.any(p[:,2]!=p[:,3],1))).ravel()]
        # Give every wall a whole number of bays, even as its outline twists between floors.
        finish = np.repeat(finish[:,None,:],4,1)
        walls = (look[:,4]>=SHOP)&(look[:,4]<=GLASS)&(abs(normal[:,2])<.6)
        width = np.linalg.norm(p[walls,1]-p[walls,0],axis=1)
        bays = np.maximum(1,np.round(width/np.choose(look[walls,4].astype(int)-SHOP,[3,2.75,2.2,2.15])))
        shop = look[walls,4]==SHOP
        bays[shop] = 2*np.maximum(1,np.round(width[shop]/6))
        finish[walls,:,4] = bays[:,None]*np.array([0,1,1,0])/1024
        mesh = settle(Figure(p.reshape(-1,3),np.repeat(normal,4,0),finish.reshape(-1,6),ids.astype("u4").ravel()))
        mesh.alive = 20
        return mesh


def building(b,r,x,y,w,d,h,style=None,color=None):
    """Row houses, courtyard blocks and offices below the skyline. Only tall, slender towers get a crown."""
    box, loft = b.box, b.loft
    b.dice = r.uniform(.31,.91)
    stone = r.choice(["#dbc6a8","#af9180","#a4b0b5","#806657","#e4dece"])
    brick = r.choice(["#965846","#77453a","#a47857","#684643","#965c45","#b69b7a"])
    glass = r.choice(["#3b7482","#20314b","#396181","#65493c","#22494b"])
    metal = r.choice(["#a39c92","#525c63","#776e64","#b6bdbe"])
    if color:
        brick = stone = glass = color
    def band(z,a=w,c=d,thick=.56):
        box(TRIM,stone,x,y,a+.64,c+.64,z-thick,z)
    def plant(z,a,c,offset=0,x=x,y=y):
        for e in (-1,1):
            box(ROOF,IRON,x+e*(a/2-.15),y+offset,.26,c,z,z+.55)
            box(ROOF,IRON,x,y+offset+e*(c/2-.15),a,.26,z,z+.55)
        if b.dice>.68 and min(a,c)>8:
            box(ROOF,"#51663c",x,y+offset,a-1.8,c-1.8,z,z+.16)
        for _ in range(3):
            u,v = x+r.uniform(-.32,.32)*a,y+offset+r.uniform(-.31,.31)*c
            w,d,top = a*r.uniform(.13,.29),c*r.uniform(.15,.31),z+r.uniform(.8,3.4)
            box(ROOF,SLATE,u,v,w,d,z,top)
            box(TRIM,metal,u,v,w+.2,d+.2,top-.21,top+.05)
            box(ROOF,IRON,u,v,w*.7,d*.7,top,top+.16)
    def piers(a,c,lo,hi,pitch):
        def edges(span):
            count = round(span/2.2)
            return np.round(np.linspace(0,count,max(3,round(span/pitch)+1)))/count-.5
        for e in (-1,1):
            for t in edges(a):
                box(TRIM,stone,x+t*a,y+e*c/2,.53,.77,lo,hi)
            for t in edges(c):
                box(TRIM,stone,x+e*a/2,y+t*c,.77,.53,lo,hi)
    if h<21 and style in (None,"brick"):
        # Terraces have separate party walls, cornices, chimneys and mansards.
        n = max(1,round(w/9))
        for i in range(n):
            a, u, z = w/n-.08, x+(i+.5-n/2)*w/n, h*r.uniform(.68,.87)
            b.dice = r.uniform(.31,.91)
            z = 5.24+3.7*max(1,round((z-5)/3.7))
            box(BRICK,r.choice([brick,stone,color or "#834e3c"]),u,y,a,d,5,z)
            box(TRIM,stone,u,y,a+.24,d+.34,z-.45,z)
            box(TRIM,stone,u,y,a+.33,d+.89,z-.18,z+.1)
            loft(ROOF,("#354351","#634e43","#445855",SLATE)[int(b.dice*31)%4],u,y,rect(a,d),rect(a*.94,d*r.uniform(.4,.88)),z,z+2.4)
            box(TRIM,brick,u+a*.4,y+2,1,1.8,z,z+3.6)
        return
    slim = h/max(w,d)
    if style=="brick" or style!="glass" and (h<43 or slim<1.12):
        if style=="stone" or style is None and r.random()<.5:
            top = 5.5+3.85*round((h-10)/3.85)
            box(STONE,stone,x,y,w,d,5,top)
            piers(w,d,5,top,8)
            band(top-.81,thick=.19)
            band(top,w+.47,d+.47,thick=.58)
            loft(ROOF,SLATE,x,y,rect(w,d),rect(w-4,d-4),top,h)
            for e in (-1,1):
                for t in (-.31,0,.31):
                    box(TRIM,stone,x+w*t,y+e*(d/2-.8),2.5,2,top,top+2.8)
                    box(SIGN,LIGHT,x+w*t,y+e*(d/2+.22),1.55,.12,top+.3,top+2.35)
        else:
            for e in (-1,1):
                z = h if e<0 else h*r.uniform(.68,.97)
                z = 5.28+3.7*round((z-5)/3.7)
                if e<0: h = z
                box(BRICK,brick,x,y+e*d*.3,w,d*.4,5,z)
                box(TRIM,stone,x,y+e*d*.3,w+.6,d*.4+.6,z-.65,z)
                box(TRIM,stone,x,y+e*d*.3,w+.97,d*.4+.97,z-.17,z+.12)
                plant(z,w,d*.4,e*d*.3)
                for zz in np.arange(9,z-1,3.7):
                    box(ROOF,IRON,x+e*w*.21,y+e*d*.51,5,1.4,zz,zz+.23)
            box(BRICK,brick,x,y,w*.72,d*.21,5,h*.88)
            if r.random()<.48:
                tank = ring(10,1.9)
                u,v = x-w*.28,y-d*.29
                box(ROOF,IRON,u,v,2,2,h,h+2)
                loft(TRIM,"#81583c",u,v,tank,tank,h+2,h+6)
                loft(ROOF,SLATE,u,v,tank,tank*.05,h+6,h+7)
        return
    if style=="stone":
        style = r.choice(["deco","gothic"])
    elif style=="glass":
        style = r.choice(["slab","stack","round","wedge","braced","taper"])
    else:
        style = r.choice(["slab","stack","round","wedge"] if h<72 or slim<1.9 else
                     ["deco","deco","gothic","slab","stack","round","twist","wedge","braced","taper"])
    if style in ("deco","gothic"):
        top = h*(.89 if style=="deco" else .79)
        lo = 5
        for z,f in ((.3*top,1),(.71*top,.81),(top,.62)):
            a,c = w*f,d*f
            box(STONE,stone,x,y,a,c,lo,z)
            piers(a,c,lo,z+.9,4.5)
            band(z,a,c,1)
            lo = z
        if style=="deco":
            for f in (.49,.36,.21):
                box(TRIM,stone,x,y,w*f,d*f,lo,lo+h*.018)
                lo += h*.018
                box(SIGN,LIGHT,x,y,w*f*.93,d*f*.93,lo,lo+h*.006)
                lo += h*.006
            box(TRIM,metal,x,y,.72,.72,lo,h)
            box(LAMP,"#ff3822",x,y,.55,.55,h,h+.7)
        else:
            loft(ROOF,"#44716a",x,y,rect(a,c),rect(.7,.7),lo,h)
            for i in (-1,1):
                for j in (-1,1):
                    loft(TRIM,stone,x+i*a*.44,y+j*c*.44,rect(3,3),rect(.3,.3),lo,lo+h*.085)
    elif style in ("twist","round","taper"):
        def outline(t):
            if style=="taper":
                return ring(8,.48-.21*t,0,1-t)*[w,d]
            return ring(16,.46-.06*t,t*1.5,.54)*[w,d] if style=="twist" else ring(20,.47)*[w,d*.92]
        steps = 12 if style=="twist" else 4
        for i in range(steps):
            a,c = outline(i/steps),outline((i+1)/steps)
            z = 5+(.95*h-5)*(i+1)/steps
            loft(GLASS,glass,x,y,a,c,5+(.95*h-5)*i/steps,z)
            loft(TRIM,metal,x,y,c*1.025,c*1.025,z-.58,z+.05)
        loft(SIGN,LIGHT,x,y,c*.89,c*.89,z,z+.8)
        loft(ROOF,metal,x,y,c*.8,c*.74,z+.8,h)
    elif style=="stack":
        lo = 5
        for z in np.linspace(5,h,max(4,round(h/16)))[1:]:
            u,v = x+w*r.uniform(-.09,.09),y+d*r.uniform(-.09,.09)
            box(GLASS,glass,u,v,w*.8,d*.8,lo,z)
            for zz in np.arange(lo,z,4):
                box(TRIM,stone,u,v,w*.8+1.6,d*.8+1.6,zz,zz+.44)
            lo = z
        plant(h,w*.8,d*.8,x=u,y=v)
    elif style=="braced":
        loft(GLASS,glass,x,y,rect(w,d),rect(.68*w,.68*d),5,h)
        for a,c,flip in ((w,d,False),(d,w,True)):
            for e in (-1,1):
                for i in range(3):
                    for sign in (-1,1):
                        def end(t,s):
                            f = 1-.32*t
                            u,v = s*a*.48*f,e*(c*.5*f+.24)
                            return rect(.95,.95)+([v,u] if flip else [u,v])
                        loft(TRIM,metal,x,y,end(i/3,sign),end((i+1)/3,-sign),5+(h-5)*i/3,5+(h-5)*(i+1)/3)
    elif style=="wedge":
        loft(GLASS,glass,x,y,rect(w,d),rect(w,d),5,h*np.array([.81,.81,1,1]))
        for z in np.arange(9,h*.8,4):
            box(TRIM,metal,x,y,w+.52,d+.52,z,z+.55)
    else:
        d *= .73
        box(GLASS,glass,x,y,w,d,5,h-4)
        for e in (-1,1):
            for t in np.linspace(-.49,.49,round(w/2)):
                box(TRIM,metal,x+w*t,y+e*d/2,.25,.68,5,h-3.4)
        for z in (.46*h,h-5):
            box(ROOF,IRON,x,y,w+.6,d+.6,z-1.4,z)
        box(TRIM,metal,x,y,w*.62,d*.63,h-4,h)
        plant(h,w*.62,d*.63)


@lru_cache(maxsize=64)
def tower(height=120,width=30,depth=26,style="glass",color=None,seed=0):
    if not (12<=height<=500 and 8<=width<=100 and 8<=depth<=100 and style in ("glass","stone","brick")):
        raise ValueError("Use height 12 to 500, width and depth 8 to 100 and style glass, brick or stone")
    # Cut the tall walls and their mouldings together. A course lands as one piece.
    course = tuple(np.arange(5,height-2,4*max(1,round(height/40))))
    b,r = Blocks(course),np.random.default_rng(seed)
    b.dice = r.uniform(.35,.92)
    b.box(SHOP,IRON,0,0,width,depth,0,4.84)
    b.box(TRIM,SLATE,0,0,width+.2,depth+.2,4.84,5)
    building(b,r,0,0,width,depth,height,style,color)
    mesh = b.mesh(0)
    # Fit the crown and plant room above the shop within the requested height.
    mesh.positions = mesh.positions.copy()
    z = mesh.positions[:,2]
    scale = (height-5)/(z.max()-5)
    z[z>5] = 5+(z[z>5]-5)*scale
    limits = 5+(np.array(course)-5)*scale
    spans = z[mesh.corners.reshape(-1,3)]
    # A horizontal lid goes with the wall below it, a base with the one above.
    level = spans.mean(1)-mesh.normals[mesh.corners[::3],2]*.01
    mesh.course = np.searchsorted(limits,level)
    return settle(mesh)


def posts(pitch,weather):
    b = Blocks()
    b.dice = pitch/128
    y = pitch/2-8.69
    for x in (-pitch/6,pitch/6):
        b.tube(TRIM,IRON,[(x,y,.16,.22),(x,y,.31,.22),(x,y,.98,.14),(x,y,1.12,.09),
                          (x,y,5.7,.058),(x,y+.15,6.24,.055),(x,y+.58,6.55,.05),(x,y+2,6.63,.046)],5)
        a = ring(7,1)*[.31,.62]
        b.loft(TRIM,IRON,x,y+2,a,a*.58,6.54,6.71)
        b.loft(LAMP,LIGHT,x,y+2,a*.08,a*.89,6.375,6.54)
    x,y = pitch/2-9,pitch/2-9.6
    b.tube(TRIM,IRON,[(x,y,.16,.19),(x,y,.48,.16),(x,y,4.96,.1),(x,y+.28,5.54,.09),
                      (x,y+1,5.91,.08),(x,y+13,5.81,.045)])
    b.box(SIGNAL,"#24232a",x,y+13,.24,.49,4.26,5.85)
    for z in (4.56,5.055,5.55):
        b.tube(SIGNAL,IRON,[(x+.11,y+13,z,.21),(x+.25,y+13,z,.18)],10)
    return b.mesh(weather)


@lru_cache(maxsize=2)
def tree(snow):
    b,r = Blocks(),np.random.default_rng(91)
    bark = "#514237"
    b.box(TRIM,IRON,0,0,1.43,1.43,-.01,.048)
    b.tube(TREE,bark,[(0,0,0,.26),(.04,0,.42,.18),(-.07,.04,2.2,.135),(.1,0,3.65,.095),
                      (0,.13,4.8,.058),(.23,.12,6.8,.014)],9)
    tips, twigs = [],[]
    for k in range(11):
        angle = 2.4*k
        along = np.array([np.cos(angle),np.sin(angle),0])
        z = 2.28+k*.28
        root = np.array([np.interp(z,[2.2,3.65,4.8,6.8],[-.07,.1,0,.23]),.045+.07*k/10,z])
        end = root+along*(1.8-.09*k)+[0,0,r.uniform(1.4,2.28)]
        bend = root+.55*(end-root)+r.uniform(-.26,.26,3)
        b.tube(TREE,bark,[(*root,.087),(*bend,.057),(*end,.021)],4)
        for j in range(5):
            start = bend+(end-bend)*j/4
            tip = start+r.uniform([-.8,-.8,.18],[.8,.8,1.04])+.33*along
            twigs.append([(*start,.032),(*tip,.006)])
            tips.append(tip)
            if snow:
                for _ in range(3):
                    a = start+(tip-start)*r.uniform(.4,.87)
                    twigs.append([(*a,.016),(*(a+r.uniform([-.44,-.44,.1],[.44,.44,.6])),.003)])
    leaves = []
    if not snow:
        # Scatter pointed leaves in sprays. Keep the broad inner leaves first for distant copies.
        for count,length,color in ((132,.34,"#335623"),(1700,.174,"#3c682d"),(2800,.138,"#648b3a")):
            p = np.asarray(tips)[r.integers(len(tips),size=count)]
            delta = norm(r.normal(size=p.shape))*r.random((count,1))**.4
            p += delta*[.72,.72,.65]
            a = norm(r.normal(size=p.shape)+delta)*length
            side = norm(np.cross(a,r.normal(size=p.shape)))*length*.32
            leaves.append((np.stack((p-.54*a,p-side,p+a,p+side),1),TREE,color,b.dice))
        b.faces.append(leaves.pop(0))
    for path in twigs:
        b.tube(TREE,bark,path,3)
    b.faces.extend(leaves)
    mesh = b.mesh(2*int(snow))
    mesh.minimum = triangle_count(mesh)-6*len(twigs)-sum(2*len(p) for p,*_ in leaves)
    return mesh


def park(b,r,x,y,width,color):
    # Four lawns with a gravel walk between them and seats facing the walk.
    b.box(TRIM,"#c1ab8b",x,y,width,width,.16,.18)
    a = width/2-1.65
    for i in (-1,1):
        for j in (-1,1):
            u,v = x+i*(a/2+1.65),y+j*(a/2+1.65)
            b.box(GRASS,color or "#70873c",u,v,a,a,.18,.28)
            for dx,dy in ((-.28,-.27),(.25,-.26),(.17,.24),(-.29,.21)):
                at = np.array([u,v])+a*([dx,dy]+r.uniform(-.085,.085,2))
                b.grove.append((*at,.16,r.uniform(0,6.28),r.uniform(1.35,2.35),r.integers(3)))
            b.box(TRIM,IRON,x+i*1.84,y+j*1.84,.17,.17,.28,1.04)
            b.box(LAMP,LIGHT,x+i*1.84,y+j*1.84,.16,.16,1.04,1.28)
            b.box(TRIM,IRON,x+i*1.84,y+j*1.84,.2,.2,1.28,1.34)
            for e in (-.7,.7):
                b.box(TRIM,IRON,u+e,y+j*1.23,.08,.54,.18,.62)
                b.box(TRIM,IRON,u+e,y+j*1.48,.08,.06,.62,1.08)
            for k in range(4):
                b.box(TRIM,"#aa683c",u,y+j*(1.02+.13*k),1.96,.11,.62,.68)
                b.box(TRIM,"#985032",u,y+j*1.43,1.96,.06,.76+.1*k,.84+.1*k)


def block(b,r,x,y,pitch,h,empty,kind=None,style=None,color=None,height=None):
    box = b.box
    side = pitch-16
    b.dice = pitch/128
    if kind=="empty":
        box(TRIM,color or "#a59a89",x,y,side,side,-.1,.16)
    else:
        box(WALK,color if color and kind=="square" else "#888481",x,y,side,side,-.1,.16)
    for e in (-1,1):
        for flip in (False,True):
            b.posts.append((x,y,0,np.arctan2(-e if flip else 0,0 if flip else e)))
            if r.random()<.85:
                u,v = r.uniform(-3,3),e*(side/2-1.35)
                tx,ty = (x+v,y+u) if flip else (x+u,y+v)
                # Keep the five old crown draws in sequence so the same seed still finds the same street.
                for _ in range(5):
                    shape, green = r.random(10),r.integers(3)
                b.trees.append((tx,ty,.16,shape[0]*6.28,.84+.29*shape[1],green))
    width = side-9
    if kind=="park":
        return park(b,r,x,y,width,color)
    if kind in ("square","empty") or empty and not (kind or height or style):
        return
    h = height or dict(houses=18,offices=39,towers=124).get(kind,h)
    n = 1 if h>78 and width<55 else 2
    for i in range(n):
        for j in range(n):
            u,v = x+width*((i+.5)/n-.5),y+width*((j+.5)/n-.5)
            a = width/n
            b.dice = r.uniform(.35,.92)
            box(SHOP,r.choice(["#795a45","#a19787","#665751","#555660"]),u,v,a-.12,a-.12,.16,4.84)
            box(TRIM,IRON,u,v,a+.08,a+.08,4.84,5)
            z = max(11,h*(1 if i==j==0 else r.uniform(.38,1.04)))
            building(b,r,u,v,a-r.uniform(.6,2),a-r.uniform(.6,2),z,style,color)
    for e in (-1,1):
        for flip in (False,True):
            shops = n*round((width/n-.12)/6)
            for i in range(len(np.arange(3,width-2,6))):
                if r.random()<.56:
                    v = e*(width/2+.8)
                    paint = r.choice(["#7b2022","#175450","#292f42","#dfa349","#e9d7b6"])
                    if i>=shops: continue
                    u = (i+.5)*width/shops-width/2
                    span = width/shops-.31
                    a,c = (v+e*.86,u) if flip else (u,v+e*.86)
                    box(AWNING,paint,x+a,y+c,*((.12,span) if flip else (span,.12)),2.94,3.21)
                    edge = rect(*((1.84,span) if flip else (span,1.84)))
                    z = 3.38-.212*e*edge[:,0 if flip else 1]
                    at = (x+v,y+u) if flip else (x+u,y+v)
                    b.loft(AWNING,paint,*at,edge,edge,z-.065,z)


def vehicle(stations,radius,axles,taxi=False,close=False):
    # Smooth around the shoulders and along the bonnet. Keep the ends and wheel faces sharp.
    rings = []
    for y,w,belt,top in stations:
        roof = .87 if radius>.4 else .74
        left = [(.86,.15),(.99,.265),(1,belt-.14),(.93,belt),
                (roof,top-.052),(.44,top+.028)]
        rings.append([(x*w,y,z) for x,z in left]+[(-x*w,y,z) for x,z in reversed(left)])
    points, normals, ids = [],[],[]
    def shell(p,tyre=False):
        p = np.asarray(p)
        n = norm(np.cross(np.gradient(p,axis=0),np.roll(p,-1,1)-np.roll(p,1,1)))
        width = len(p[0])
        for j,(a,side) in enumerate(zip(p,n)):
            k = len(points)
            points.extend(a)
            normals.extend(side)
            if j:
                for i in range(width):
                    u,v = k+i,k+(i+1)%width
                    ids.extend((u-width,u,v,u-width,v,v-width))
        for a in ((p[-1][::-1],) if tyre else (p[0],p[-1][::-1])):
            k = len(points)
            points.extend(a)
            normals.extend([norm(np.cross(a[1]-a[0],a[-1]-a[0]))]*len(a))
            for i in range(2,len(a)):
                ids.extend((k,k+i-1,k+i))
    if close:
        # Round the shoulders and bonnet while keeping the crease under the windows.
        for axis in (0,1):
            for _ in range(2):
                a = np.asarray(rings)
                b = np.roll(a,-1,axis)
                rings = np.stack((.82*a+.18*b,.18*a+.82*b),axis+1)
                rings = rings.reshape(-1,a.shape[1],3)[:-2] if not axis else rings.reshape(len(a),-1,3)
                if not axis:
                    rings = np.concatenate(([a[0]],rings,[a[-1]]))
    shell(rings)
    if taxi:
        shell([[(.32,y,1.42),(.26,y,1.63),(-.26,y,1.63),(-.32,y,1.42)] for y in (-.52,-.28)])
    body = len(ids)//3
    width = max(s[1] for s in stations)
    tyre = [(-.19,1),(.025,1)] if not close else [(-.2,.93),(-.17,1),(.016,1),(.04,.92),(.04,.655),(.048,.62),(.041,.58)]
    for e in (-1,1):
        for y in axles:
            shell([[(e*(width+x),y+u,z+radius) for u,z in ring(36 if close else 12,radius*f)[::-e]]
                   for x,f in tyre],True)
    if radius<.4:
        for e in (-1,1):
            shell([[(e*x,y,z) for x,z in ((.83,.92),(1.09,.96),(1.065,1.055),(.88,1.08))][::e]
                   for y in (.63,.80)])
    # Mesh takes triples even when the corners set the draw order.
    pad = -len(points)%3
    points.extend(points[:pad])
    normals.extend(normals[:pad])
    mesh = Mesh(points,normals)
    mesh.corners = np.asarray(ids,"u4")
    mesh.body,mesh.profile = body,(stations,radius,axles)
    return settle(mesh)


SEDAN = [(-2.35,.74,.73,.79),(-2.24,.88,.84,.9),(-1.68,.93,.94,1),(-1.03,.94,.95,1.36),
                 (-.68,.94,.95,1.45),(.26,.94,.92,1.43),(1.14,.94,.88,.95),
                 (2.04,.90,.78,.86),(2.23,.863,.71,.79),(2.31,.789,.68,.76),(2.34,.714,.67,.744)]
CARS = (vehicle(SEDAN,.34,(-1.45,1.45)),
        vehicle([(-2.4,.84,.95,1.24),(-2.23,.96,1.02,1.61),(-1.92,.98,1.04,1.73),
                 (.16,.98,1.01,1.74),(.45,.98,1,1.65),(1.19,.97,.95,1.04),
                 (2.12,.94,.88,.96),(2.37,.82,.75,.82)],.38,(-1.45,1.45)),
        vehicle([(-6,1.19,1.2,2.95),(-5.75,1.3,1.2,3.1),(5.75,1.29,1.2,3.1),(6,1.19,1.1,2.9)],.5,(-3.65,3.65)))
KINDS = {"car":0,"taxi":-1,"van":1,"bus":2}


@lru_cache(maxsize=4)
def motor(kind):
    if kind not in KINDS:
        raise ValueError("Choose car, taxi, van or bus")
    mesh = vehicle(*CARS[max(0,KINDS[kind])].profile,taxi=kind=="taxi",close=True)
    mesh.alive = 20
    return mesh


def wheel(scene,i,kind,metres,path):
    # Traffic meshes point up the avenue (+Y). Tracks turn -Y towards the next point.
    one = scene.objects[i]
    car = one if hasattr(one,"records") else Swarm.of(one,np.eye(3)[None],np.zeros((1,3)))
    car.records[:,:24].reshape(-1,6,4)[:,:,:2] *= -1
    car.records[:,32:35] = KINDS[kind],metres,1
    car.traced = bool(getattr(scene,"daylight",0))
    car.known_as = getattr(one,"known_as",None)
    scene.objects[i] = car
    if not hasattr(scene,"drivers"):
        scene.drivers = []
    scene.drivers.append((car,path))
    return car


def reserve(scene):
    for car,_ in scene.drivers:
        rows = car.records[:,:12].reshape(-1,3,4)
        at = rows[:,:,3].copy()
        at[:,2] += .01
        beam = Swarm(POOL,at,rows[:,:,:3],light=True,data=car.records[:,32],tag=car.material.tag)
        beam.records[:,30] = -20
        beam.owner = "headlights"
        scene.objects.append(beam)
    # Keep the lane clear for the whole shot, including the approach to a turn.
    for town in getattr(scene,"towns",{}).values():
        roads = [[],[]]
        for _,path in scene.drivers:
            p = (np.asarray(path)-town.origin) @ town.turn
            for axis in (0,1):
                a = p[:,axis]
                if len(a)>1:
                    a = a[:-1][abs(np.diff(a))<=abs(np.diff(p[:,1-axis]))]
                roads[axis].extend(a)
        for i,fixed,east in town.traffic:
            keep = np.ones(len(fixed),bool)
            for axis,a in enumerate(roads):
                if a:
                    values = np.unique(fixed[east==axis])
                    held = values[(abs(values[:,None]-a)<2.45).any(1)]
                    keep &= (east!=axis)|~np.isin(fixed,held)
            if not keep.all():
                for j in (i,i+1):
                    scene.objects[j] = scene.objects[j].subset(keep)


_quad = np.float32([[-2,-10,0],[2,-10,0],[2,16,0],[-2,-10,0],[2,16,0],[-2,16,0]])
POOL = settle(Mesh(_quad,np.tile(np.float32([0,0,1]),(6,1))))


def lanes(r,roads,pitch,density):
    # All crossings are a block apart. A car has cleared the last lane (5.7 m)
    # plus half a bus width and its own nose before the other stream arrives.
    rows = []
    span = pitch/4-10
    for east in (False,True):
        for road in roads:
            for way in (-1,1):
                for lane in (1.9,5.7):
                    for cell in roads[:-1]:
                        if r.random()>=min(.98,.69*density):
                            continue
                        bus = lane>4 and r.random()<.12
                        count = 1 if bus else min(int(2*span/7)+1,1+int(r.random()<.6*density)+int(r.random()<.17*density))
                        offsets = (0,) if bus else np.arange(count)*7+r.uniform(-span,span-7*(count-1))
                        for offset in offsets:
                            kind = 2 if bus else int(r.random()<.32)
                            rows.append((kind,east,way,road+lane*way*(-1 if east else 1),cell+offset+east*pitch/2))
    if not rows:
        return ()
    kind, east, way, fixed, start = np.array(rows).T
    colors = np.array([pigment(c) for c in ("#171820","#f7f5ed","#a2abb6","#575864","#14264d","#a41e19","#ffb52e","#1c4743")])
    paint = colors[r.choice(len(colors),len(rows),p=[.17,.23,.17,.12,.08,.09,.11,.03])]
    turn = turns([0,0,1],(1-way-east)*np.pi/2)
    return [(car,east[i],way[i],fixed[i],start[i],paint[i],turn[i]) for car in range(3) if len(i:=np.flatnonzero(kind==car))]


def city(size=720,height=190,seed=0,traffic=1,wet=False,snow=False,square=False,blocks=None):
    if blocks:
        from .schema import CITY, validate
        validate(blocks,CITY["blocks"],"blocks")
    changes = tuple((key,tuple((dict(kind=v) if isinstance(v,str) else v).items())) for key,v in (blocks or {}).items())
    return streets(size,height,seed,traffic,wet,snow,square,changes)


@lru_cache(maxsize=3)
def streets(size,height,seed,traffic,wet,snow,square,changes):
    if not (144<=size<=1000 and 12<=height<=500 and 0<=traffic<=2):
        raise ValueError("Use city size 144 to 1000, height 12 to 500 and traffic 0 to 2")
    r = np.random.default_rng(seed)
    if square and size<196:
        raise ValueError("Use size 196 or more to leave the middle block free")
    n = min(range(2+int(square),min(12,int((size-16)/60))+1,2),key=lambda k:abs((size-16)/k-72))
    pitch = (size-16)/n
    roads = (np.arange(n+1)-n*.5)*pitch
    b = Blocks()
    b.dice = pitch/128
    b.box(ROAD,"#36383d",0,0,size,size,-.3,0)
    numbers = [k for k in range(-(n//2),n//2+1) if k or square]
    centers = dict(zip(numbers,roads[:-1]+pitch/2))
    edits = {key:dict(fields) for key,fields in changes}
    for i,x in centers.items():
        for j,y in centers.items():
            radius = np.hypot(x,y)/size
            h = max(12,min(height,height*r.uniform(.24,1.12)*np.exp(-6.1*radius**2)))
            empty = i==j==0
            change = edits.pop(f"{i},{j}",None)
            if change:
                # Spend the original block's draws so every later lot and car keeps its place.
                local = np.random.default_rng(change.pop("seed")) if "seed" in change else deepcopy(r)
                block(Blocks(),r,x,y,pitch,h,empty)
                block(b,local,x,y,pitch,h,empty,**change)
            else:
                block(b,r,x,y,pitch,h,empty)
    if edits:
        raise ValueError(f"Unknown block {next(iter(edits))}. Use x,y with each of x and y in {numbers}")
    weather = int(wet or snow)+2*int(snow)+4*int(square)
    mesh = b.mesh(weather,pitch)
    mesh.roads,mesh.pitch,mesh.centers = roads,pitch,centers
    mesh.addresses = [key for key,_ in changes]
    mesh.street = []
    for name,places,model in (("trees",b.trees,tree(snow)),("grove",b.grove,tree(snow)),("posts",b.posts,posts(pitch,weather))):
        if not places:
            continue
        a = np.asarray(places)
        size_ = a[:,4] if name!="posts" else 1
        data = np.zeros((len(a),4))
        if name!="posts":
            # A park tree is twice the size of the saplings at the kerb.
            data[:,0],data[:,3] = a[:,5],model.minimum if name=="trees" else max(model.minimum,3700)
        else:
            data[:,0] = abs(np.sin(a[:,3]))
        group = Swarm(model,a[:,:3],turns([0,0,1],a[:,3]),size_,data=data,traced=False)
        group.records[:,30] = -20
        mesh.street.append((name,group))
    mesh.lanes = lanes(r,roads,pitch,traffic) if traffic else ()
    mesh.size, mesh.wet = size, wet or snow
    # Studio counts a swarm once against its geometry budget. The receipt counts every copy.
    mesh.cost = triangle_count(mesh)+sum(triangle_count(group.mesh) for _,group in mesh.street)
    mesh.cost += sum(triangle_count(CARS[row[0]])+2 for row in mesh.lanes)
    return mesh


class Town:
    def __init__(self,host):
        self.mesh,self.pitch = host.mesh,host.mesh.pitch
        self.origin,self.turn = host.position,host.transform
        self.free = self.pitch-25

    def point(self,x,y,z):
        return tuple(self.turn @ [x,y,z]+self.origin)

    def block(self,address):
        try:
            x,y = (self.mesh.centers[int(k)] for k in address.split(","))
        except (ValueError,KeyError):
            raise ValueError(f"Use x,y from {list(self.mesh.centers)}") from None
        return self.point(x,y,.16),self.free

    def corner(self,address,side="sw"):
        middle,_ = self.block(address)
        if side not in ("sw","se","nw","ne"):
            raise ValueError("Choose sw, se, nw or ne")
        delta = self.pitch/2-10.25
        return tuple(middle+self.turn @ [delta if side[1]=="e" else -delta,delta if side[0]=="n" else -delta,0])

    def lane(self,way,along=0,street=None,outer=False):
        if street is None:
            street = self.pitch/2 if 0 in self.mesh.centers else 0
        if way not in ("north","east","south","west"):
            raise ValueError("Choose north, east, south or west")
        across = street+(5.7 if outer else 1.9)*(1 if way in ("north","west") else -1)
        x,y = (across,along) if way in ("north","south") else (along,across)
        return self.point(x,y,.015)

    def plan(self):
        m = self.mesh
        # Rotated streets have no single world x or y. Read offsets on the two city axes.
        aligned = np.array_equal(self.turn,np.eye(3))
        streets = {k:np.round(m.roads+(self.origin[i] if aligned else 0),5).tolist() for i,k in enumerate("xy")}
        blocks = {key:dict(middle=np.round(self.block(key)[0],5).tolist(),size=round(self.free,5)) for key in m.addresses}
        return dict(pitch=round(self.pitch,5),streets=streets,
                    lanes=dict(north=[1.9,5.7],south=[-1.9,-5.7],east=[-1.9,-5.7],west=[1.9,5.7]),
                    pavement=[-10.25,10.25],blocks=blocks,origin=self.origin.tolist(),
                    **({} if aligned else dict(axes=self.turn[:,:2].T.round(6).tolist())))


def drive(scene,host,t,name):
    mesh = host.mesh
    town = Town(host)
    host.block,host.corner,host.lane,host.pitch,host.plan = town.block,town.corner,town.lane,town.pitch,town.plan
    scene.towns = {**getattr(scene,"towns",{}),name:town}
    daylight = bool(getattr(scene,"daylight",0))
    if not daylight and scene.fog==.009:
        scene.fog = .00068
    if mesh.wet and scene.reflection_z is None:
        scene.reflection_z = float(host.position[2])
    for label,group in mesh.street:
        part = copy(group)
        if daylight: part.traced = True
        part.records = group.records.copy()
        part.records[:,23] = host.material.tag
        part.records[:,27] = 0 if host.casts_shadow else -1
        if np.any(host.position) or not np.array_equal(host.transform,np.eye(3)):
            rows = part.records[:,:24].reshape(-1,2,3,4)
            rows[:,:,:,:3] = host.transform @ rows[:,:,:,:3]
            at = rows[:,0,:,3]
            at[:] = at @ host.transform.T+host.position
            part.low,part.high = (at-part.reach[:,None]).min(0),(at+part.reach[:,None]).max(0)
        part.owner,part.known_as,part.casts_shadow = name,f"{name}.{label}",host.casts_shadow
        scene.objects.append(part)
    town.traffic = []
    host.people(scene,host,t,name)
    loop = mesh.size-16
    for car,east,way,fixed,start,paint,turn in mesh.lanes:
        travel = start+way*t*10.5
        along = (travel+loop/2)%loop-loop/2
        at = np.column_stack((np.where(east,along,fixed),np.where(east,fixed,along),np.full(len(east),.015)))
        ids = np.arange(len(at))+len(at)*np.floor((travel+loop/2)/loop).astype(int)
        at, turn = at @ host.transform.T+host.position, host.transform @ turn
        cars = Swarm(CARS[car],at,turn,color=paint,
                     shadow=host.casts_shadow,traced=daylight,ids=ids,tag=host.material.tag,data=car)
        cars.records[:,30] = -20
        cars.records[:,35] = CARS[car].body
        cars.owner, cars.known_as = name, f"{name}.cars{car}"
        town.traffic.append((len(scene.objects),fixed,east))
        scene.objects.append(cars)
        # Pools are light only. The reflected view already sees the headlamps.
        beam = Swarm(POOL,at,turn,light=True,ids=ids,
                     data=car,tag=host.material.tag)
        beam.records[:,30] = -20
        beam.owner, beam.known_as = name, f"{name}.lights{car}"
        scene.objects.append(beam)
