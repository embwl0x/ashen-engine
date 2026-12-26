"""One mesh for the blocks, swarms for trees, lamps and moving traffic."""
import json
from copy import copy, deepcopy
from functools import lru_cache
import numpy as np
from .traffic import CARS, lanes, ride, ring, routes

from .sculpt import Figure, norm, pigment, triangle_count
from .swarm import Swarm, turns
from .world import settle

ROAD, WALK, SHOP, FACE, LAID, COURSE, TRIM, ROOF, LAMP, SIGN, AWNING, SIGNAL, DOOR, CAR, GRASS, PANE = range(16)
QUADS = [[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7],[3,2,1,0]]
WATER = 7+128*31
SLATE, IRON, LIGHT = "#424750", "#34343a", "#ffdfae"


def rect(w,d):
    return np.array([[w,-d],[w,d],[-w,d],[-w,-d]])*.5


# Roof sections are height, half span and (when different) half depth, all as shares.
ROOFS = dict(flat=[[0,1],[1,1]],gable=[[0,1],[1,0,1]],hip=[[0,1],[1,0,.48]],
             mansard=[[0,1],[.66,.79],[1,.24]],spire=[[0,1],[1,0]],
             thatch=[[0,1],[.15,.88],[.82,.23,.82],[1,0,.72]],
             dome=[[float(np.sin(a)),float(np.cos(a))] for a in np.linspace(0,np.pi/2,13)])
HOME = dict(width=8,depth=9,storeys=[3.3,3],bay=2.6,wall="plaster",frame="wood",tiles="brick",
            color="#ffebc6",trim="#6b4632",cap="#bb7051",roof="hip",rise=2.4,eaves=.32,
            parts=["window","door"],reveal=.24,lay=[.24,.19],chimney=.55,age=.23,abandoned=0,broken=0,grown=0)
STYLES = dict(
    timber=dict(parts=["window","door","column","beam","brace"],roof="gable",door="#337173",trim="#502e22",tiles="rock",cap="#636975"),
    adobe=dict(roof="flat",lay=[],chimney=0,rise=.48,wall="plaster",tiles="plaster",color="#ffbd83",cap="#ffc393",eaves=.03,parts=["window","studded","joist"]),
    gothic=dict(reveal=.48,chimney=0,storeys=[7,6],width=14,depth=24,bay=4,roof="gable",rise=7,wall="stone",frame="stone",tiles="rock",
                parts=["window","door","arch","buttress"],trim="#decbae",cap="#495668"),
    deco=dict(storeys=[4]+[3.6]*9,setbacks={"5":.85,"8":.66},roof="flat",rise=1.3,parts=["window","door","column","beam"],tiles="concrete"),
    japanese=dict(door="#c16039",wall="wood",tiles="rock",roof="hip",eaves=.89,cap="#485161",parts=["window","lattice","column","beam","shutter","brow"]),
    concrete=dict(lay=[],chimney=0,storeys=[3]*6,width=21,wall="concrete",frame="concrete",tiles="concrete",trim="#c6c5bc",roof="flat",rise=.36,parts=["window","door","balcony","pipe"]),
    barn=dict(lay=[.56,0],storeys=[5],depth=16,bay=3,wall="wood",color="#a33d2c",roof="gable",rise=4,trim="#ffdead",tiles="rust",parts=["door","beam","column","brace"]),
    stilt=dict(lay=[.033,.52],chimney=0,storeys=[2.9],lift=2,wall="wood",tiles="grass",roof="thatch",eaves=.7,parts=["window","door","balcony","column"]))
DISTRICTS = dict(park=dict(lawn=True,plots=0),square=dict(plots=0),empty=dict(plots=0,paving="#a59a89"),
                 houses=dict(height=18),offices=dict(height=39),towers=dict(height=124))
TOWNS = dict(city=dict(size=720,height=190,grid=True),village=dict(style="timber",winding=6,spacing=15,trees="birch"),
             small_town=dict(style="japanese",spacing=11,lamps=True,rows=3),
             old_town=dict(style="timber",spacing=9,width=4,winding=4,rows=4,lamps=True))


def row(book, value):
    fields = dict(like=value) if isinstance(value,str) else dict(value or {})
    base = fields.pop("like",None)
    if base is None: return fields
    if base not in book: raise ValueError(f"Unknown {base}. Start with {next(iter(book))} or give fields")
    for k in ("front","fill"):
        if k in fields: fields[k] = {**book[base].get(k,{}),**fields[k]}
    return {**book[base],**fields}


# A part is a list of boards in bay coordinates. Centre across, out from the face, up,
# then width, projection and height. Across and up are fractions, out is in metres.
PARTS = dict(
    window=dict(opening=True,cut=[.52,.25,.81],boards=[[0,-.03,.53,.52,.06,.56,"pane"],
                [0,.063,.236,.63,.27,.043],[0,.03,.837,.63,.17,.055],
                *[[s*.27,.019,.53,.034,.12,.59] for s in (-1,1)]]),
    door=dict(entry=True,side=0,storey=0,at="middle",cut=[.42,.034,.715],boards=[
              [0,-.03,.364,.43,.06,.697,"panel"],[0,.04,.744,.59,.23,.064],[0,.14,.017,.56,.46,.034,"#958672"],
              [0,.064,.783,.63,.32,.019],*[[k*.232,.03,.36,.05,.16,.72] for k in (-1,1)],
              *[[-.147,.012,h,.12,.024,.024,"#302821"] for h in (.14,.574)],
              [.155,.015,.335,.035,.03,.084,"#423322"],[.155,.063,.351,.017,.11,.015,"#b08037"],
              [.126,.116,.35,.068,.028,.012,"#e5bc69"],[.155,.032,.32,.008,.012,.015,"#231c17"]]),
    cornice=dict(profile=[[.882,0],[.9,.07],[.93,.074],[.963,.16],[.97,.2],[1,.2],[1,0]]),
    vent=dict(boards=[[0,.035,.76,.27,.08,.13,"#292621"],*[[0,.085,.71+.03*i,.28,.08,.014] for i in range(5)]]),
    line=dict(boards=[[0,.49,.72,1.01,.017,.006,"#36251c"],[-.16,.49,.56,.32,.02,.32,"cloth",3],[.19,.49,.6,.22,.02,.24,"#ededcc",-4]]),
    column=dict(boards=[[-.478,.06,.5,.057,.24,1]]),beam=dict(boards=[[0,.06,.956,1.01,.2,.08]]),
    brace=dict(boards=[[.378,.06,.47,.041,.15,.89,None,9]]),joist=dict(boards=[[-.31,.14,.88,.069,.42,.06]]),
    brow=dict(boards=[[0,.32,.9,1.04,.82,.052,"cap"]]),pipe=dict(at=0,boards=[[-.4,.15,.5,.045,.12,1,"#494848"]]),
    shutter=dict(opening=True,boards=[[s*.377,.095,.53,.18,.09,.56,"panel"] for s in (-1,1)]),
    balcony=dict(boards=[[0,.54,.045,.98,1.21,.079],[0,1.09,.32,.98,.066,.033],
                         *[[i*.09,1.09,.19,.014,.036,.26] for i in range(-5,6)]]),
    buttress=dict(boards=[[-.47,.36,.42,.14,1.09,.84],[-.47,.2,.91,.117,.74,.18]]),
    sign=dict(storey=0,boards=[[0,.29,.832,.92,.13,.12,"light"]]),
    shop=dict(storey=0,entry=True,cut=[.94,0,1],boards=[[0,-.145,.5,.94,.29,1,"shop"],[0,.65,.725,1,1.34,.067,"cloth"]]),
    arch=dict(boards=[[s*(.27-.24*t*t),.09,.798+.168*t,.064,.2,.069,None,s*t*60]
                      for s in (-1,1) for t in np.linspace(0,1,7)]))

# Keep the jambs, head and step when changing the leaf.
jamb = PARTS["door"]["boards"][1:6]
PARTS["lattice"] = dict(PARTS["door"],boards=[*jamb,[0,-.045,.37,.43,.09,.69,"pane"],
    *[[i*.049,.023,.36,.009,.04,.66] for i in range(-4,5)],
    *[[0,.025,.065+i*.098,.4,.05,.012] for i in range(7)],
    [0,.035,.36,.024,.06,.66],[.03,.066,.35,.012,.06,.096,"#a67b3e"]])
PARTS["studded"] = dict(PARTS["door"],boards=[*jamb,
    *[[i*.055,-.058,.371,.062,.117,.69] for i in range(-3,4)],
    *[[0,.027,h,.39,.052,.023,"#40352f"] for h in (.13,.37,.6)],
    *[[i*.079,.06,h,.01,.024,.009,"#b79863"] for h in (.13,.37,.6) for i in range(-2,3)],
    [.13,.071,.335,.019,.075,.073,"#39281d"]])


def outline(points):
    p = np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3: raise ValueError("Give a footprint of at least three XY pairs")
    if np.array_equal(p[0],p[-1]): p = p[:-1]
    x,y = p.T
    area = x@np.roll(y,-1)-y@np.roll(x,-1)
    if not area or (np.diff(p,axis=0)==0).all(1).any(): raise ValueError("Use distinct corners enclosing an area")
    return p if area>0 else p[::-1]


def floors(levels,sides=4):
    if not isinstance(levels,int): return levels
    if sides*levels*2>750000: raise ValueError("Use fewer storeys or a simpler footprint to fit 750000 triangles")
    return [3.2]*levels


def house(b,r,s,xy=(0,0),turn=0,z=0):
    w,d = s["width"],s["depth"]
    if s.get("curve",0)*2>750000: raise ValueError("Use fewer sides for curve to fit 750000 triangles")
    eye,scale = b.lens or ((0,0,0),.0001)
    pixel = max(.001,(np.linalg.norm(np.subtract(eye,(*xy,z)))-max(w,d))*scale)
    a = np.array([np.cos(turn),np.sin(turn)])
    axes = np.array([a,[-a[1],a[0]]])
    p = outline(s["footprint"]) if "footprint" in s else ring(s["curve"],.5,-np.pi/2)*[w,d] if s.get("curve") else np.roll(rect(w,d),1,0)
    p = p@axes
    court = s.get("court")
    inside = outline(court)@axes if isinstance(court,list) else p*float(court or 0)
    levels = floors(s["storeys"],len(p))
    if not len(levels) or min(w,d,s["bay"],*levels)<=0: raise ValueError("Give positive widths, bay and storey heights")
    lift = s.get("lift",0)
    heights = np.r_[0,np.cumsum(levels)]+z+lift
    abandoned = s["abandoned"]
    age,broken,grown = (max(s[k],abandoned*f) for k,f in zip(("age","broken","grown"),(.87,.52,.61)))
    damage = sum(round(np.clip(v,0,1)*15)<<i for v,i in zip((age,broken,grown),(12,16,20)))
    def paint(color,made=None,part=TRIM):
        from .scene import Surface
        from .schema import MATTER
        if made is None or isinstance(made,str) and made in MATTER:
            return part+damage+(128*(1+MATTER.index(made)) if made else 0),color
        mat = Surface(made=made)
        # The palette uses the slot which holds a panel's vertical coordinate.
        if mat.palette and part==DOOR: part = TRIM
        return part+damage+128*(mat.matter&31),mat.palette or color
    wall,trim,cap = [paint(s[c],s[k]) for c,k in (("color","wall"),("trim","frame"),("cap","tiles"))]
    dyes = {None:trim,"cap":cap,"panel":paint(s.get("door",s["trim"]),s["frame"],DOOR),
            "pane":(PANE+damage,"#a8d2ed"),"shop":(SHOP+damage+128*30,s["trim"]),"light":(SIGN,LIGHT),
            "cloth":(AWNING,s.get("awning","#9e402b"))}
    def strip(low,high,look):
        b.faces.append((np.stack((low,np.roll(low,-1,0),np.roll(high,-1,0),high),1),*look,b.dice))
    def rim(f,h):
        return np.column_stack((xy+f,np.full(len(f),h)))
    def laid(ink,unit,part):
        if not unit: return ink
        if len(unit)!=2 or unit[0]<=0 or unit[1]<0: raise ValueError("Use [width, lap] in metres, [width,0] for seams or [] for a plain face")
        key = len(b.units)+1
        b.units[key] = [round(2048+64*np.log2(x)) if x else 0 for x in unit]
        return ink[0]-TRIM+part+key*2**24,ink[1]
    wall = laid(wall,s.get("courses"),COURSE)
    if s["parts"] and not lift and pixel<.075:
        foot = paint("#968471","stone")
        strip(rim(p*1.013,z-.045),rim(p*1.013,z+.094),foot)
        strip(rim(p*1.013,z+.094),rim(p,z+.11),foot)
    if lift:
        for point in p+xy: b.box(*trim,*point,.28,.28,z,z+lift)
        if s["parts"] and len(p)==4:
            b.boards(trim,np.asarray(xy)[None],z+lift-.09,axes[:1],-axes[1:],np.array([w]),d,.18)
    rules = [row(PARTS,k) if not isinstance(k,str) or k in PARTS else dict(object=k) for k in s["parts"]]
    # A centred pane alone suffices for a new window.
    for part in rules:
        for x,y,t,l,m,n,*look in part.get("boards",[]):
            if look and look[0]=="pane" and x==0 and "cut" not in part:
                part["cut"] = [l,t-n/2,t+n/2]
    pitch = np.mean(levels)
    if pixel>.084 and not s.get("setbacks"): heights = heights[[0,-1]]
    f = 1
    for j,(lo,hi) in enumerate(zip(heights,heights[1:])):
        g = s.get("setbacks",{}).get(str(j),f)
        if g!=f: strip(rim(p*f,lo),rim(p*g,lo),cap)
        f = g
        for path in ([p*f,inside[::-1]] if court else [p*f]):
            bottom = rim(path,lo)
            if not rules or pixel>.084:
                exterior = wall
                if rules and any(k.get("cut") for k in rules):
                    b.fronts.append((s["bay"],pitch,.52,.56,1,0))
                    exterior = (1-len(b.fronts),s["color"])
                strip(bottom,rim(path,hi),exterior)
                if s.get("curve"): b.smooth.append((len(b.faces)-1,len(b.faces),len(path)))
                continue
            sides = np.roll(path,-1,0)-path
            widths = np.linalg.norm(sides,axis=1)
            counts = np.maximum(1,np.rint(widths/s["bay"]).astype(int))
            if counts.sum()>375000: raise ValueError("Increase bay to fit the scene budget of 750000 triangles")
            ix = np.repeat(np.arange(len(path)),counts)
            bay = np.arange(len(ix))-np.repeat(np.cumsum(counts)-counts,counts)
            along = norm(sides)[ix]
            out = along[:,::-1]*[1,-1]
            span = widths[ix]/counts[ix]
            at = bottom[ix,:2]+along*((bay+.5)*span)[:,None]
            # A recess is a succession of rings, from the whole bay to the glass.
            # The same cut works on an inner court or on an oblique wall.
            h = hi-lo
            occupied = np.zeros(len(ix),bool)
            doors = occupied.copy()
            for part in sorted(rules,key=lambda k:not k.get("entry")):
                if part.get("storey",j)!=j: continue
                which = part.get("at")
                keep = (ix==part.get("side",ix)) & (bay%part.get("rhythm",1)==0)
                if which is not None: keep &= bay==(counts[ix]//2 if which=="middle" else which)
                cut = part.get("cut")
                if cut: keep &= ~occupied
                elif part.get("opening"): keep &= ~doors
                if "chance" in part: keep &= r.random(len(ix))<part["chance"]
                if not keep.any(): continue
                u,v = along[keep],out[keep]
                place,width = at[keep],span[keep]
                if cut:
                    occupied |= keep
                    if part.get("entry"): doors |= keep
                    wide,sill,head = cut
                    if not (0<wide<=1 and 0<=sill<head<=1): raise ValueError("Use cut=[width,sill,head] in shares, such as [.5,.25,.8]")
                    def opening(w,a,c,y):
                        q = np.empty((len(width),4,3))
                        q[:,:,:2] = (place+v*y)[:,None]+u[:,None]*width[:,None,None]*w*np.array([-.5,.5,.5,-.5])[:,None]
                        q[:,:,2] = lo+h*np.array([a,a,c,c])
                        return q
                    deep = min(s["reveal"],.24*min(w,d))
                    outer = last = opening(1,0,1,0)
                    for edge in (opening(wide,sill,head,0),opening(wide,sill,head,-deep)):
                        q = np.stack((last,np.roll(last,-1,1),np.roll(edge,-1,1),edge),2)
                        if s.get("curve") and not court and last is outer:
                            b.rounded.append((len(b.faces),xy,axes.T@np.diag([w**-2,d**-2])@axes))
                        b.faces.append((q.reshape(-1,4,3),*wall,b.dice))
                        last = edge
                if "object" in part: b.objects(part,place,u,v,lo,width,h)
                profile = part.get("profile",[])
                for (a,y),(c,t) in zip(profile,profile[1:]):
                    q = np.empty((len(u),4,3))
                    q[:,:,:2] = place[:,None]+u[:,None]*width[:,None,None]*np.array([-.5,.5,.5,-.5])[:,None]+v[:,None]*np.array([y,y,t,t])[:,None]
                    q[:,:,2] = lo+h*np.array([a,a,c,c])
                    b.faces.append((q,*paint(part.get("color",s["trim"]),part.get("made",s["frame"])),b.dice))
                for x,y,t,l,m,n,*look in part.get("boards",[]):
                    dye = part.get("color",look[0] if look else None)
                    ink = dyes[dye] if dye in dyes else paint(dye,part.get("made"))
                    if min(width.max()*l,n*h)<pixel*1.25 and not cut: continue
                    # Hardware travels with the leaf, lintels stay at the outer face.
                    inset = cut and (y<=0 or part.get("entry") and t+n/2<=head and t-n/2>=sill-.008 and abs(x)+l/2<=wide/2+.001)
                    depth = -deep-m/2 if cut and dye=="pane" else y-(deep if inset else 0)
                    mid = place+u*(width*x)[:,None]+v*depth
                    b.boards(ink,mid,lo+t*h,u,v,width*l,m,n*h,look[1] if len(look)>1 else 0)
            keep = ~occupied
            if keep.any():
                u,v = along[keep],out[keep]
                if s.get("curve") and not court:
                    b.rounded.append((len(b.faces),xy,axes.T@np.diag([w**-2,d**-2])@axes))
                b.boards(wall,at[keep],lo+h/2,u,v,span[keep],0,h)
    # Draw the same section round every outline, including the eaves of the court.
    # A fascia closes the shadow below the overhang.
    spread = 1+2*s["eaves"]/np.array([w,d]) if pixel<.12 else 1
    eave = ((p*f@axes.T)*spread)@axes
    if pixel<.12: strip(rim(eave,heights[-1]-.17),rim(eave,heights[-1]+.018),trim)
    profile = s["roof"]
    if isinstance(profile,str):
        if profile not in ROOFS: raise ValueError("Give roof points [height,radius] or try hip")
        profile = ROOFS[profile]
    top = heights[-1]
    lay = s["lay"] if not s.get("curve") else []
    tiles = laid(cap,lay,LAID)
    if lay and pixel<.06 and rules:
        for a,c in zip(eave,np.roll(eave,-1,0)):
            if np.linalg.norm(a-c)>.3: b.tube(TRIM,IRON,[(*q,top-.076,.071) for q in (a+xy,c+xy)])
    last = rim(p*f,top-.17)
    start = len(b.faces)
    for t,radius,*other in profile:
        scale = np.array([radius,other[0] if other else radius])
        edge = ((p*f@axes.T)*spread*scale)@axes
        if court: edge = (edge+p*f)*.5
        new = rim(edge,top+s["rise"]*t)
        if t==0:
            if pixel<.12: strip(last,rim(edge,top-.17),trim)
            start = len(b.faces)
        else:
            if not radius and other and other[0]==1 and len(p)==4 and not court and len(profile)==2 and "footprint" not in s:
                # Gable ends belong to the wall. Set the verge ahead of the plaster.
                ends = rim(p*f,top)
                peaks = rim(((p*f@axes.T)*[0,other[0]])@axes,top+s["rise"]*t)
                strip(ends,peaks,wall)
                b.faces[-1] = (b.faces[-1][0][::2],*wall,b.dice)
                strip(last,new,tiles)
                b.faces[-1] = (b.faces[-1][0][1::2],*tiles,b.dice)
                if pixel<.065:
                    for k in range(4): b.tube(*trim,[(*last[k],.085),(*new[k],.085)])
            else: strip(last,new,tiles if radius<1 else cap)
        last = new
    # For a lip larger than a pixel, carry the lower edge over the course below it.
    if lay and lay[1]>pixel and lay[1]>0 and pixel<.018 and len(profile)==2 and not court and radius<1:
        for k in range(start,len(b.faces)):
            faces,kind,color,dice = b.faces[k]
            if kind!=tiles[0]: continue
            bands = []
            for a,c,g,h in faces:
                span = np.linalg.norm((h+g-a-c)/2)
                rows = np.linspace(0,1,1+max(1,round(span/lay[1])))[:,None]
                left,right = a+rows*(h-a),c+rows*(g-c)
                lip = np.array([0,0,min(.024,lay[1]*.15)])*min(1,(.018-pixel)/.01)
                bands.extend([np.stack((left[:-1]+lip,right[:-1]+lip,right[1:],left[1:]),1),
                              np.stack((left[:-1],right[:-1],right[:-1]+lip,left[:-1]+lip),1)])
            b.faces[k] = (np.concatenate(bands),kind,color,dice)
    if lay and not radius and other and other[0] and pixel<.15 and len(p)==4:
        ridge = new[[0,2]]
        b.tube(*cap,[(*q,.12) for q in ridge],8)
    if rules and not court and not s.get("curve") and pixel<.13 and (b.dice*13)%1<s["chimney"]:
        pos = xy+np.array([.13*w,.24*d])@axes
        flue = paint("#b88868","brick")
        peak = top+s["rise"]+.5+b.dice
        for a,c,l,ink in ((top-.1,peak,.62,flue),(peak-.2,peak,.78,trim),(peak,peak+.31,.38,flue),(peak+.31,peak+.34,.32,(TRIM,"#231e1b"))):
            b.box(*ink,*pos,l,l,a,c)
    if s.get("curve") and len(profile)>2 and len(b.faces)>start:
        b.smooth.append((start,len(b.faces),len(p)))
    if court:
        # Match unequal rings by perimeter, starting at the closest pair of corners.
        inner = np.roll(inside,-np.linalg.norm(inside-p[0],axis=1).argmin(),axis=0)
        def around(q):
            q = np.vstack((q,q[0]))
            length = np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
            return length/length[-1],q
        a,c = around(last),around(rim(inner,top))
        knots = np.union1d(a[0],c[0])[:-1]
        strip(*(np.column_stack([np.interp(knots,l,x) for x in q.T]) for l,q in (a,c)),cap)
    elif radius>1e-8:
        from .model import clip_ears
        ids = np.array(clip_ears(last))
        b.faces.append((last[ids[:,[0,1,2,2]]],*cap,b.dice))


def dye(paint):
    return pigment(paint) if isinstance(paint,str) else np.asarray(paint[:3])/16777216


class Blocks:
    def __init__(self,course=(),models=None,lens=None):
        self.lens,self.units,self.weeds = lens,{},[]
        self.models,self.marks,self.sites = models or {},[(0,0,"")],{}
        self.course,self.smooth,self.rounded = course,[],[]
        self.fronts = [(0,0,0,0,0,0)]
        self.boxes, self.faces, self.dice = [], [], .5
        self.trees,self.posts,self.grove,self.tracks,self.walks = [],[],[],[],[]

    def box(self, kind, paint, x,y,w,d,lo,hi):
        for z in self.course:
            if lo<z<hi:
                self.boxes.append((x,y,w,d,lo,z,*pigment(paint),self.dice,kind))
                lo = z
        self.boxes.append((x,y,w,d,lo,hi,*dye(paint),self.dice if isinstance(paint,str) else paint[3],kind))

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
        lid = (ROOF,SLATE) if kind<0 else (kind,paint)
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

    def boards(self,ink,mid,z,u,v,w,d,h,angle=0):
        # Make a whole course at once. The front faces out, the long edge runs along the wall.
        x,y,t = np.array([[-1,1,-1],[1,1,-1],[1,-1,-1],[-1,-1,-1],
                          [-1,1,1],[1,1,1],[1,-1,1],[-1,-1,1]]).T*.5
        dx,dz = w[:,None]*x,t*h
        if angle:
            a = np.radians(angle)
            dx,dz = dx*np.cos(a)+dz*np.sin(a),dz*np.cos(a)-dx*np.sin(a)
        points = np.empty((len(w),8,3))
        points[:,:,:2] = mid[:,None]+dx[:,:,None]*u[:,None]+(y*d)[:,None]*v[:,None]
        points[:,:,2] = z+dz
        # Glazing sits inside its surround. The back of a board is buried in the wall.
        sides = QUADS[:1] if not d or ink[0]%16 in (PANE,SHOP) else QUADS
        self.faces.append((points[:,sides].reshape(-1,4,3),*ink,self.dice))

    def objects(self,part,at,u,v,lo,width,h):
        name = part["object"]
        if name not in self.models: raise ValueError(f"Add {name} before this building or use a part such as window")
        model = self.models[name]
        p = model.positions
        q = (p-(p.max(0)+p.min(0))*.5)/max(.0001,np.ptp(p,0).max())*part.get("size",1)
        q = q[np.asarray(getattr(model,"corners",np.arange(len(q)))).reshape(-1,3)[:,[0,1,2,2]]]
        for mid,a,c in zip(at,u,v):
            points = q.copy()
            points[:,:,:2] = mid+c*part.get("out",.2)+q[:,:,:2]@np.array([a,-c])
            points[:,:,2] += lo+h*part.get("up",.5)
            self.faces.append((points,TRIM,part.get("color","#ac937e"),self.dice))

    def mark(self,name):
        self.marks.append((len(self.boxes),len(self.faces),name))

    def ledges(self, walls, kinds, pitch, square):
        # Only street fronts need projecting stonework. Match the bays cut by the shader.
        p = walls[:,:4].reshape(-1,4,3)
        props = np.array(self.fronts)[np.maximum(0,-kinds.astype(int))].repeat(4,0)
        side = p[:,1]-p[:,0]
        out = norm(np.cross(side,[0,0,1]))
        street = (p[:,0]*out).sum(1)/pitch-.5*int(square)
        front = (props[:,4]>0) & (p[:,0,2]==5) & ((-street%1)*pitch<14)
        width,story,across,up = props[front,:4].T
        count = np.maximum(1,np.round(np.linalg.norm(side[front],axis=1)/width)).astype(int)
        floors = np.maximum(0,np.minimum(4,((p[front,2,2]-5.3)/story+.14).astype(int)))
        i = np.repeat(np.arange(len(count)),count*floors)
        j = np.arange(len(i))-np.r_[0,np.cumsum(count*floors)][i]
        axis = side[front][i]/count[i,None]
        at = p[front,0][i]+(j%count[i]+.5)[:,None]*axis
        at[:,2] += story[i]*(j//count[i]+.5)
        along = axis*(.5*across[i]+.077)[:,None]
        for top in (False,True):
            z = (.5*story[i]*up[i])[:,None]*(1 if top else -1)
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
        # One exact integer per face. Low seven bits are part and weather, then five
        # for made and four each for age, broken glass and growth.
        x,y,w,d,lo,hi,*look = np.array(self.boxes,"f4").reshape(-1,11).T
        xy = rect(2,2)[None]*np.stack((w,d),1)[:,None]*.5+np.stack((x,y),1)[:,None]
        v = np.concatenate([np.concatenate((xy,np.broadcast_to(z[:,None,None],(*xy.shape[:2],1))),2) for z in (lo,hi)],1)
        q = QUADS
        walls = v[:,q]
        if pitch:
            self.ledges(walls,look[-1],pitch,bool(weather&4))
        faces = [walls.reshape(-1,4,3)]
        looks = [np.repeat(np.stack(look,1),6,0)]
        units = []
        for p,kind,paint,dice in self.faces:
            key,kind = divmod(kind,2**24) if kind>0 else (0,kind)
            if key: units.append((len(faces),self.units[key]))
            faces.append(p)
            if not isinstance(paint,str): dice = paint[3]
            looks.append(np.broadcast_to([*dye(paint),dice,kind],(len(p),5)))
        p, look = np.concatenate(faces).astype("f4"), np.concatenate(looks).astype("f4")
        normal = np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1])
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
        # Repeated windows need no extra faces. Store their section in place of the
        # material recipe, and keep the random seed in the fraction below the floor height.
        shop,wall = look[:,4]==SHOP,look[:,4]<0
        width,story,across,up,sills,flags = np.array(self.fronts)[-look[wall,4].astype(int)].T
        look[wall,3] += np.rint(story*100)
        look[wall,4] = FACE+128*(np.rint(across*127)+128*np.rint(up*127)+16384*(sills+flags))
        finish = np.column_stack((look[:,:4],look[:,4]*0,(look[:,4]+16*weather)/128))
        ids = np.arange(len(p),dtype="u4")[:,None]*4+[0,1,2,0,2,3]
        ids = ids.reshape(-1,3)[np.column_stack((np.ones(len(p),bool),np.any(p[:,2]!=p[:,3],1))).ravel()]
        # Give every wall a whole number of bays, even as its outline twists between floors.
        finish = np.repeat(finish[:,None,:],4,1)
        for mask,unit,n in ((wall,width,1),(shop,6,2)):
            span = np.linalg.norm(p[mask,1]-p[mask,0],axis=1)
            bays = n*np.maximum(1,np.round(span/unit))
            finish[mask,:,4] = bays[:,None]*np.array([0,1,1,0])/1024
        kind = look[:,4].astype(int)%16
        panes = (kind==PANE)|(kind==DOOR)|((kind==SHOP)&(look[:,4]>SHOP))
        finish[panes,:,3:5] = [[0,0],[0,1],[1,1],[1,0]]
        finish[panes,:,3] += (2*np.flatnonzero(panes)%2048)[:,None]
        normals = np.repeat(normal,4,0)
        offsets = np.cumsum([len(q) for q in faces])
        timber = ((look[:,4].astype(int)>>7)&31)==10
        timber &= ~(panes|wall)
        finish[timber,:,4] = (np.ptp(p[timber,:,2],axis=1)>np.linalg.norm(p[timber,1,:2]-p[timber,0,:2],axis=1))[:,None]
        for i,(a,c) in units:
            finish[offsets[i-1]:offsets[i],:,4] = a+4096*c
        for i,xy,matrix in self.rounded:
            lo,hi = offsets[i:i+2]
            normals[4*lo:4*hi,:2] = norm((p[lo:hi,:,:2]-xy)@matrix).reshape(-1,2)
        for start,end,n in self.smooth:
            lo,hi = offsets[[start,end]]
            q = normal[lo:hi].reshape(-1,n,3)
            side = norm(q+np.roll(q,1,1))
            edge = norm(np.concatenate((side[:1],side[1:]+side[:-1],side[-1:])))
            around = np.roll(edge,-1,1)
            normals[4*lo:4*hi] = np.stack((edge[:-1],around[:-1],around[1:],edge[1:]),2).reshape(-1,3)
        mesh = settle(Figure(p.reshape(-1,3),normals,finish.reshape(-1,6),ids.astype("u4").ravel()))
        mesh.alive = 20
        stops = {}
        for boxes,patches,name in self.marks:
            if boxes<len(self.boxes): stops[6*boxes] = name
            stops[offsets[patches]] = name
        mesh.plots = stops
        return mesh


# For a skyline choose the section by height and slenderness. Draw all the lots from
# one stream so a change of address leaves the next corner and its traffic alone.
SLABS = [dict(fins=.73),dict(shift=.09),dict(sides=20),dict(rake=.81)]
CROWNS = [dict(spire=.11),dict(spire=.21)]
TALL = SLABS+[dict(braces=3),dict(sides=8,taper=.21)]
STYLES = {k:{**HOME,**s} for k,s in STYLES.items()}
HIGH = dict(width=30,depth=26,height=120,shops=True)
FRONT = dict(bay=2.2,floor=3.85,opening=[.62,.708],sills=True,mirror=False,small=False)
CURTAIN = dict(FRONT,bay=2.15,floor=4,opening=[.912,.778],sills=False,mirror=True)
STYLES.update(brick=dict(HIGH,terrace=9,wings=.4,front=dict(FRONT,bay=2.75,floor=3.7,opening=[.492,.6],small=True),
                         fill=dict(wall="brick",color="#dc9174")),
              stone=dict(HIGH,piers=8,crowns=CROWNS,front=FRONT,fill=dict(wall="stone",color="#f8dfbe")),
              glass=dict(HIGH,crowns=TALL,front=CURTAIN,
                         fill=dict(wall=None,color="#377487")),
              skyline=dict(HIGH,
                  tiers=[dict(below=21,styles=["brick"]),dict(below=43,slim=1.12,styles=["stone","brick"]),
                         dict(below=72,slim=1.9,styles=[dict(like="glass",crowns=SLABS)]),
                         dict(styles=[dict(like="glass",crowns=[CROWNS[0],*CROWNS,*SLABS[:3],dict(sides=16,twist=1.5),*TALL[3:]])])]))
TOWNS["city"]["style"] = "skyline"


def design(style, height=None):
    # Repeating shop floors fit on a single face. An explicit section takes their place.
    s = row(STYLES,style)
    if s.get("shops"):
        h = height or s.get("height",120)
        drawn = HOME.keys()-HIGH.keys()-{"color"} | {"footprint","court","curve","lift","setbacks","door","awning"}
        if h>=12 and not s.keys() & drawn:
            return {**HIGH,**s}
        if "storeys" in s and isinstance(style,dict) and "height" not in style: s.pop("height",None)
        front = {**FRONT,**s.get("front",{})}
        s = {**s.get("fill",{}),"bay":front["bay"],"parts":["window","shop"],"roof":"flat","rise":.58,
             "storeys":max(1,round(h/front["floor"])),**s,"shops":False}
    return {**HOME,**s}


def building(b,r,x,y,w,d,h,style=None,color=None):
    box,loft = b.box,b.loft
    b.dice = r.uniform(.31,.91)
    stone = r.choice(["#dbc6a8","#af9180","#a4b0b5","#806657","#e4dece"])
    brick = r.choice(["#965846","#77453a","#a47857","#684643","#965c45","#b69b7a"])
    glass = r.choice(["#3b7482","#20314b","#396181","#65493c","#22494b"])
    metal = r.choice(["#a39c92","#525c63","#776e64","#b6bdbe"])
    s = row(STYLES,style or TOWNS["city"]["style"])
    for tier in s.get("tiers",[]):
        if "below" not in tier or h<tier["below"] or h/max(w,d)<tier.get("slim",0):
            choices = tier["styles"]
            s = {**row(STYLES,choices[int(r.random()*len(choices)) if len(choices)>1 else 0]),**s}
            break
    color = color or s.get("color")
    if color: brick = stone = glass = color
    if s.get("crowns") and (not s.get("piers") or h>=43 and h/max(w,d)>=1.12):
        s = {**s,**r.choice(s["crowns"])}
    front = {**FRONT,**s.get("front",CURTAIN)}
    bay,floor = front["bay"],front["floor"]
    if min(bay,floor)<=0 or min(front["opening"])<0 or max(front["opening"])>1:
        raise ValueError("Give front positive bay and floor in metres and opening shares from 0 to 1")
    b.fronts.append((bay,floor,*front["opening"],front["sills"],2*front["mirror"]+4*front["small"]))
    face = 1-len(b.fronts)
    if h<21 and s.get("terrace"):
        n = max(1,round(w/s["terrace"]))
        for i in range(n):
            a,u,z = w/n-.08,x+(i+.5-n/2)*w/n,h*r.uniform(.68,.87)
            b.dice = r.uniform(.31,.91)
            z = 5.24+floor*max(1,round((z-5)/floor))
            box(face,r.choice([brick,stone,color or "#834e3c"]),u,y,a,d,5,z)
            box(TRIM,stone,u,y,a+.33,d+.89,z-.28,z+.1)
            loft(ROOF,("#354351","#634e43","#445855",SLATE)[int(b.dice*31)%4],u,y,rect(a,d),rect(a*.94,d*r.uniform(.4,.88)),z,z+2.4)
            box(TRIM,brick,u+a*.4,y+2,1,1.8,z,z+3.6)
        return
    def equipment(z,a,c,u,v):
        for e in (-1,1):
            box(ROOF,IRON,u+e*(a/2-.15),v,.26,c,z,z+.55)
            box(ROOF,IRON,u,v+e*(c/2-.15),a,.26,z,z+.55)
        for _ in range(3):
            X,Y = u+r.uniform(-.32,.32)*a,v+r.uniform(-.31,.31)*c
            W,D,top = a*r.uniform(.13,.29),c*r.uniform(.15,.31),z+r.uniform(.8,3.4)
            box(ROOF,SLATE,X,Y,W,D,z,top)
            box(TRIM,metal,X,Y,W+.2,D+.2,top-.21,top+.05)
    if f:=s.get("wings"):
        for e in (-1,1):
            z = 5.28+floor*round(((h if e<0 else h*r.uniform(.68,.97))-5)/floor)
            if e<0: h = z
            v = y+e*d*(1-f)/2
            box(face,brick,x,v,w,d*f,5,z)
            box(TRIM,stone,x,v,w+.97,d*f+.97,z-.47,z+.12)
            equipment(z,w,d*f,x,v)
            for zz in np.arange(9,z-1,floor):
                box(ROOF,IRON,x+e*w*.21,y+e*d*.51,5,1.4,zz,zz+.23)
        box(face,brick,x,y,w*.72,d*(1.01-2*f),5,h*.88)
        if r.random()<.48:
            u,v,tank = x-w*.28,y-d*.29,ring(10,1.9)
            box(ROOF,IRON,u,v,2,2,h,h+2)
            loft(TRIM,"#81583c",u,v,tank,tank,h+2,h+6)
            loft(ROOF,SLATE,u,v,tank,tank*.05,h+6,h+7)
        return
    lo = 5
    if (spire:=s.get("spire")) or s.get("piers"):
        top = h*(1-spire) if spire else 5.5+floor*round((h-10)/floor)
        for t,f in ([(.3,1),(.71,.81),(1,.62)] if spire else [(1,1)]):
            a,c,z = w*f,d*f,t*top
            box(face,stone,x,y,a,c,lo,z)
            box(TRIM,stone,x,y,a+.87,c+.87,z-.76,z)
            for flip,L,D in ((False,a,c),(True,c,a)):
                n = max(1,round(L/bay))
                for k in np.round(np.linspace(0,n,max(3,round(L/s.get("piers",4.5))+1)))/n-.5:
                    for e in (-1,1):
                        box(TRIM,stone,x+(e*D/2 if flip else k*L),y+(k*L if flip else e*D/2),.63,.63,lo,z+.38)
            lo = z
        loft(ROOF,"#44716a",x,y,rect(a,c),rect(.7,.7) if spire else rect(a-4,c-4),lo,h)
        if spire:
            for f in (.49,.36,.21):
                box(TRIM,stone,x,y,w*f,d*f,lo,lo+h*.018)
                lo += h*.018
                box(SIGN,LIGHT,x,y,w*f*.93,d*f*.93,lo,lo+h*.006)
                lo += h*.006
            box(LAMP,"#ff3822",x,y,.55,.55,h,h+.7)
        else:
            for e in (-1,1):
                for t in (-.31,0,.31):
                    box(TRIM,stone,x+w*t,y+e*(d/2-.8),2.5,2,top,top+2.8)
                    box(SIGN,LIGHT,x+w*t,y+e*(d/2+.22),1.55,.12,top+.3,top+2.35)
        return
    if count:=s.get("sides",s.get("curve")):
        twist,taper = s.get("twist",0),s.get("taper",0)
        def section(t):
            return ring(count,.47-taper*t,t*twist,1-t if taper else .54 if twist else 0)*[w,d]
        a = section(0)
        for t in np.linspace(0,1,1+max(4,round(twist*8)))[1:]:
            c,z = section(t),5+(.95*h-5)*t
            loft(face,glass,x,y,a,c,lo,z)
            loft(TRIM,metal,x,y,c*1.025,c*1.025,z-.58,z+.05)
            a,lo = c,z
        loft(SIGN,LIGHT,x,y,c*.89,c*.89,z,z+.8)
        loft(ROOF,metal,x,y,c*.8,c*.74,z+.8,h)
    if shift:=s.get("shift"):
        for z in np.linspace(5,h,max(4,round(h/16)))[1:]:
            u,v = x+w*r.uniform(-shift,shift),y+d*r.uniform(-shift,shift)
            box(face,glass,u,v,w*.8,d*.8,lo,z)
            for zz in np.arange(lo,z,floor): box(TRIM,stone,u,v,w*.8+1.6,d*.8+1.6,zz,zz+.44)
            lo = z
        equipment(h,w*.8,d*.8,u,v)
    if braces:=s.get("braces"):
        loft(face,glass,x,y,rect(w,d),rect(.68*w,.68*d),5,h)
        for a,c,flip in ((w,d,False),(d,w,True)):
            for e in (-1,1):
                for i in range(braces):
                    for sign in (-1,1):
                        def end(t,s):
                            f = 1-.32*t
                            u,v = s*a*.48*f,e*(c*.5*f+.24)
                            return rect(.95,.95)+([v,u] if flip else [u,v])
                        loft(TRIM,metal,x,y,end(i/braces,sign),end((i+1)/braces,-sign),5+(h-5)*i/braces,5+(h-5)*(i+1)/braces)
    if rake:=s.get("rake"):
        loft(face,glass,x,y,rect(w,d),rect(w,d),5,h*np.array([rake,rake,1,1]))
        for z in np.arange(9,h*.8,4): box(TRIM,metal,x,y,w+.52,d+.52,z,z+.55)
    if fins:=s.get("fins",0 if lo>5 or s.get("rake") or s.get("braces") else 1):
        d *= fins
        box(face,glass,x,y,w,d,5,h-4)
        for e in (-1,1):
            for t in np.linspace(-.49,.49,round(w/2)): box(TRIM,metal,x+w*t,y+e*d/2,.25,.68,5,h-3.4)
        for z in (.46*h,h-5): box(ROOF,IRON,x,y,w+.6,d+.6,z-1.4,z)
        box(TRIM,metal,x,y,w*.62,d*.63,h-4,h)
        equipment(h,w*.62,d*.63,x,y)


def tower(height=None,width=None,depth=None,style="glass",color=None,seed=0,models=()):
    return raised(height,width,depth,json.dumps(style),color,seed,models if isinstance(style,dict) else ())


@lru_cache(maxsize=32)
def raised(height,width,depth,style,color,seed,models):
    style = json.loads(style)
    rule = design(style,height)
    w,d = width or rule["width"],depth or rule["depth"]
    h = height or rule.get("height")
    if min(w,d,h or 1)<=0: raise ValueError("Use positive building dimensions")
    commercial = rule.get("shops") and min(w,d)>=8
    if not commercial and rule.get("shops"): rule = design(dict(rule,storeys=max(1,round(h/3.7))))
    course = tuple(np.arange(5,h-2,4*max(1,round(h/40)))) if commercial else ()
    b,r = Blocks(course,dict(models)),np.random.default_rng(seed)
    b.dice = r.uniform(.35,.92)
    if commercial:
        b.box(SHOP,IRON,0,0,w,d,0,4.84)
        b.box(TRIM,SLATE,0,0,w+.2,d+.2,4.84,5)
        building(b,r,0,0,w,d,h,style,color)
    else:
        rule.update(width=w,depth=d,color=color or rule["color"])
        house(b,r,rule)
        course = np.cumsum(floors(rule["storeys"]))
    mesh = b.mesh(0)
    z = mesh.positions[:,2]
    anchor = 5 if commercial else 0
    scale = (h-anchor)/(z.max()-anchor) if h else 1
    if scale!=1:
        mesh.positions = mesh.positions.copy()
        z = mesh.positions[:,2]
        z[z>anchor] = anchor+(z[z>anchor]-anchor)*scale
    limits = anchor+(np.array(course)-anchor)*scale
    level = z[mesh.corners.reshape(-1,3)].mean(1)-mesh.normals[mesh.corners[::3],2]*.01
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


def tree(snow,settings=True):
    from .grow import plant
    rule = dict(kind=settings) if isinstance(settings,str) else settings if isinstance(settings,dict) else {}
    defaults = dict(height=7,seed=91)
    if settings is True: defaults.update(kind="birch",branching=6,spread=.25,leaf_size=.018)
    return plant(**{**defaults,**rule,**(dict(leaf="none") if snow else {})})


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


def block(b,r,x,y,pitch,h,empty,address,lots=None,style=None,color=None,height=None,plots=None,lawn=False,paving=None,name=None):
    b.mark(address)
    box = b.box
    side = pitch-16
    b.dice = pitch/128
    box(TRIM if paving else WALK,paving or (color if color and plots==0 and not lawn else "#888481"),x,y,side,side,-.1,.16)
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
    if lawn:
        return park(b,r,x,y,width,color)
    if plots==0 or empty and not (height or style or plots):
        return
    h = height or h
    n = plots or (1 if h>78 and width<55 else 2)
    if n*n*12>750000: raise ValueError("Use fewer plots per block to fit 750000 triangles")
    def lot(b,r,edit):
        look = edit.get("style",style)
        if isinstance(look,list): look = look[r.integers(len(look))]
        tint = edit.get("color",color)
        if edit.get("plots")==0: return False
        b.dice = r.uniform(.35,.92)
        high = edit.get("height",height)
        rule = design(look or TOWNS["city"]["style"],high)
        if not rule.get("shops"):
            if tint: rule["color"] = tint
            if high:
                levels = np.array(floors(rule["storeys"]))
                rule["storeys"] = levels*high/levels.sum()
            house(b,r,rule,(u,v),np.pi if j else 0,.16)
            return False
        b.box(SHOP,r.choice(["#795a45","#a19787","#665751","#555660"]),u,v,a-.12,a-.12,.16,4.84)
        b.box(TRIM,IRON,u,v,a+.08,a+.08,4.84,5)
        z = max(11,edit.get("height",h)*(1 if i==j==0 else r.uniform(.38,1.04)))
        building(b,r,u,v,a-r.uniform(.6,2),a-r.uniform(.6,2),z,look,tint)
        return True
    fronts = set()
    for i in range(n):
        for j in range(n):
            u,v = x+width*((i+.5)/n-.5),y+width*((j+.5)/n-.5)
            a = width/n
            key = f"{address}/{i*n+j}"
            b.mark(key)
            b.sites[key] = ([u,v,.16],a)
            edit = (lots or {}).pop(key,{})
            local = r
            if edit:
                local = np.random.default_rng(edit["seed"]) if "seed" in edit else deepcopy(r)
                lot(Blocks(models=b.models),r,{})
            if lot(b,local,edit): fronts.add((i,j))
    b.mark(address)
    if not fronts: return
    for e in (-1,1):
        for flip in (False,True):
            shops = n*round((width/n-.12)/6)
            for i in range(len(np.arange(3,width-2,6))):
                if r.random()<.56:
                    v = e*(width/2+.8)
                    paint = r.choice(["#7b2022","#175450","#292f42","#dfa349","#e9d7b6"])
                    bank,k = (0 if e<0 else n-1),i*n//max(shops,1)
                    if i>=shops or ((bank,k) if flip else (k,bank)) not in fronts: continue
                    u = (i+.5)*width/shops-width/2
                    span = width/shops-.31
                    a,c = (v+e*.86,u) if flip else (u,v+e*.86)
                    box(AWNING,paint,x+a,y+c,*((.12,span) if flip else (span,.12)),2.94,3.21)
                    edge = rect(*((1.84,span) if flip else (span,1.84)))
                    z = 3.38-.212*e*edge[:,0 if flip else 1]
                    at = (x+v,y+u) if flip else (x+u,y+v)
                    b.loft(AWNING,paint,*at,edge,edge,z-.065,z)


def district(value):
    fields = dict(like=value) if isinstance(value,str) else dict(value or {})
    if "kind" in fields: fields["like"] = fields.pop("kind")
    return row(DISTRICTS,fields)


def city(size=None,height=None,seed=0,traffic=1,wet=False,snow=False,square=False,blocks=None,town=None,ground=None,models=(),lens=None):
    rule = row(TOWNS,town)
    if isinstance(town,dict) and not rule: rule["rows"] = 1
    if {"streets","radial","rows","winding","canal","ground","trams","terrace"} & rule.keys():
        rule.pop("grid",None)
    if not rule and not blocks: models = ()
    size = size or rule.get("size",120 if town is not None else 720)
    return streets(size,height or rule.get("height",190),seed,traffic,wet,snow,square,json.dumps(blocks or {}),json.dumps(rule),ground,models,lens if rule and not rule.get("grid") else None)


def paths(size,s):
    if "streets" in s: return s["streets"]
    count = s.get("radial",0)
    rows = s.get("rows",1)
    lines = {}
    for i in range(count or rows):
        a = i*2*np.pi/(count or 1)
        t = np.linspace(0,1,max(3,round(size/3)))
        x = (.5*t if count else t-.5)*size
        y = (i-(rows-1)*.5)*size/rows if not count else 0
        y += s.get("winding",0)*np.sin(7*t+i)
        z = np.full(len(t),s.get("terrace",0)*i)
        lines[str(i)] = np.column_stack((x*np.cos(a)-y*np.sin(a),x*np.sin(a)+y*np.cos(a),z)).tolist()
    return lines


def plots(b,s,lines,edits,ground,seed):
    from .movement import Footing
    from scipy.spatial import cKDTree
    width,step,walk = s.get("width",6),s.get("spacing",11),s.get("kerb",1.35)
    if "years" in s:
        s["abandoned" if s["years"]<0 else "age"] = min(1,abs(s["years"])/50)
    if ground:
        mesh,offset,matrix = ground
        from .world import TILE
        from scipy.ndimage import gaussian_filter1d
        # Work on a private copy. All six references to a grid corner get the same cut.
        b.land = copy(mesh)
        b.land.positions = mesh.positions.copy()
        land = b.land.positions[:6*TILE*TILE]
        world = land@np.array(matrix).reshape(3,3).T+offset
        floor = Footing((mesh,np.array(offset),np.array(matrix).reshape(3,3)),[0]*3,np.eye(3),1,np.eye(3),np.zeros(3),1)
    sites,occupied,crossings = {},{},{}
    for name,points in lines.items():
        q = np.array(points)[:,:2]
        crossings[name] = np.concatenate([np.linspace(a,c,2+int(np.linalg.norm(a-c))) for a,c in zip(q,q[1:])])
    styles = s.get("style",{})
    if not isinstance(styles,list): styles = [styles]
    for i,(name,points) in enumerate(lines.items()):
        p = np.asarray(points,float)
        if p.shape[1]==2: p = np.column_stack((p,np.zeros(len(p))))
        distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
        if np.any(np.diff(distance)<=0): raise ValueError(f"Give {name} distinct XY points along its length")
        length = distance[-1]
        samples = np.unique(np.r_[distance,np.linspace(0,length,1+int(np.ceil(length/(.8 if ground else 3))))])
        if b.lens and not ground and "streets" not in s:
            pixel = max(0,(abs(b.lens[0][2])-abs(p[0,2]))*b.lens[1])
            samples = np.linspace(0,length,2+int(length/max(3,42*pixel)))
        path = np.column_stack([np.interp(samples,distance,u) for u in p.T])
        left = norm(np.gradient(path[:,:2],samples,axis=0))[:,::-1]*[-1,1]
        half = width/2
        canal = s.get("canal")
        if ground:
            path[:,2] += gaussian_filter1d(floor.heights(path),width,mode="nearest")
            dist,idx = cKDTree(path[:,:2]).query(world[:,:2])
            blend = np.clip((half+walk+3-dist)/2,0,1)
            level = path[idx,2]-(1.25 if canal else .22)
            land[:,2] += (level-land[:,2]*matrix[-1]-offset[-1])*blend/matrix[-1]
        others = [q for road,q in crossings.items() if road!=name]
        obstacles = np.vstack(others) if others else np.empty((0,2))
        nearby = cKDTree(obstacles)
        b.mark(name)
        def edge(across,up):
            q = path.copy()
            q[:,:2] += left*across
            q[:,2] += up
            return q
        def band(a,c,color,kind=ROOF):
            b.faces.append((np.stack((a[:-1],a[1:],c[1:],c[:-1]),1),kind,color,b.dice))
        level = .018 if canal else .098
        wear = (round(max(s.get("age",0),s.get("abandoned",0))*15)<<12)+(round(max(s.get("grown",0),s.get("abandoned",0))*15)<<20)
        pave = TRIM+128*2+wear
        road = s.get("paving","#205565" if canal else "#ae9c87")
        a,c = edge(-half,level),edge(half,level)
        if not canal:
            # Replace a steep run with level treads, closing the vertical face of each.
            runs = np.diff(path[:,2])
            count = np.where(abs(runs)>.31*np.diff(samples),np.ceil(abs(runs)/.17),1).astype(int)
            if max(count)>1:
                def steps(q):
                    t = np.repeat(np.arange(len(count)),count)
                    f = (np.arange(len(t))-np.repeat(np.cumsum(count)-count,count))/count[t]
                    low = q[t]+(q[t+1]-q[t])*f[:,None]
                    high = np.vstack((low[1:],q[-1]))
                    high[:,2] = np.where(count[t]>1,low[:,2],high[:,2])
                    return np.vstack((np.stack((low,high),1).reshape(-1,3),q[-1]))
                a,c = steps(a),steps(c)
        band(a,c,road,WATER if canal else COURSE+wear)
        if s.get("trams"):
            for k in (-.74,.74): band(edge(k-.047,.109),edge(k+.047,.109),IRON)
        b.tracks.append((name,samples,edge(0,level+.012),left))
        count = s.get("plots",int(length/step))
        for sign in (-1,1):
            near,far = sign*half,sign*(half+walk)
            if walk:
                # End the kerb at the mouth of a crossing.
                lip = edge(near,.21)
                open_ = nearby.query(lip[:,:2])[0]<half+.33
                def walk_edge(x,z):
                    q = edge(x,z)
                    q[open_,2] = path[open_,2]+.096
                    return q
                b.walks.append(walk_edge(sign*(half+walk*.66),.21)[::sign])
                band(walk_edge(near,-1.3 if ground or canal else -.04),walk_edge(near,.21),"#75634d",pave)
                band(walk_edge(min(near,far),.21),walk_edge(max(near,far),.21),"#cabb9e",pave)
                band(walk_edge(far,.21),walk_edge(far,-2 if ground or canal else -.24),"#887365",pave)
                if not canal: band(edge(near-sign*.16,.101),edge(near,.101),"#645647",pave)
            if sign not in s.get("sides",[-1,1]): continue
            block = name+("+" if sign>0 else "-")
            fields = district(edits.pop(block,{}))
            sites[block] = (path[len(path)//2].tolist(),length)
            lots = fields.get("plots",count)
            if lots*8>750000: raise ValueError("Use fewer plots or wider spacing to fit 750000 triangles")
            for j in range(lots):
                address = f"{block}{j}"
                change = {**fields,**district(edits.pop(address,{}))}
                if not change.get("plots",1): continue
                r = np.random.default_rng([change.get("seed",seed),i,sign+1,j])
                at = length*(j+.5)/lots
                k = np.searchsorted(samples,at)
                f = (at-samples[k-1])/(samples[k]-samples[k-1])
                mid = (1-f)*path[k-1]+f*path[k]
                away = sign*norm((1-f)*left[k-1]+f*left[k])
                u = away[::-1]*[1,-1]
                style = change.get("style",styles[r.integers(len(styles))])
                rule = row(STYLES,style)
                if rule.get("shops"): rule = design({"parts":["window","shop"],**rule},change.get("height",s.get("height",14)))
                rule = {**HOME,**rule,**{k:s[k] for k in ("age","abandoned","broken","grown") if k in s}}
                variation = s.get("variation",.17)
                scale = r.uniform(1-variation,1+variation,3)
                w = rule["width"] = min(length/lots*.92,rule["width"]*scale[0])
                d = rule["depth"] = rule["depth"]*scale[1]
                height = change.get("height",s.get("height"))
                levels = floors(rule["storeys"])
                rule["storeys"] = np.array(levels)*((height/sum(levels)) if height else scale[2])
                if s.get("colors"): rule["color"] = r.choice(s["colors"])
                rule["color"] = change.get("color",rule["color"])
                rule["rise"] *= scale[0]
                front = mid[:2]+away*(half+walk+.08)
                axes = np.array([u,away])
                # Clip the frontage against nearby streets and earlier plots in its own axes.
                cells = [(x,y) for x in range(int((front[0]-w-d)//16),int((front[0]+w+d)//16)+1)
                               for y in range(int((front[1]-w-d)//16),int((front[1]+w+d)//16)+1)]
                lo,hi = -w/2,w/2
                road = obstacles[nearby.query_ball_point(front,w+d+width+2*walk)]
                neighbours = {key:q for cell in cells for key,q in occupied.get(cell,())}
                for barrier,pad in [(road,half+walk)]+[(q,.1) for q in neighbours.values()]:
                    X,Y = ((barrier-front)@axes.T).T
                    hit = (X>lo-pad)&(X<hi+pad)&(Y>-pad)&(Y<d+pad)
                    if not hit.any(): continue
                    a,c,t = X[hit].min()-pad,X[hit].max()+pad,Y[hit].min()-pad
                    if t>0 and t*(hi-lo)>d*max(hi-c,a-lo): d = t
                    elif hi-c>a-lo: lo = c
                    else: hi = a
                if hi<=lo: continue
                if min(hi-lo,d)<min(rule["bay"]*.55,w,d):
                    b.mark(address)
                    b.boards((pave,"#97836b"),(front+u*((lo+hi)/2)+away*d/2)[None],mid[2]+.11,u[None],-away[None],np.array([hi-lo]),d,.21)
                    continue
                rule["width"],rule["depth"] = w,d = hi-lo,d
                center = front+u*((lo+hi)/2)+away*d/2
                corners = rect(w,d)@axes+center
                border = np.concatenate([np.linspace(a,c,2+int(np.linalg.norm(a-c))) for a,c in zip(corners,np.roll(corners,1,0))])
                for cell in cells: occupied.setdefault(cell,[]).append((address,border))
                z = mid[2]+(.21 if walk else .098)
                b.mark(address)
                if ground or mid[2] or canal or walk and (not b.lens or np.linalg.norm(np.subtract(b.lens[0][:2],center))*b.lens[1]<.12):
                    bottom = min(z-.25,floor.heights(corners).min()-.55 if ground else -1.23 if canal else -.04)
                    b.boards((pave,"#947f68"),center[None],(z+bottom)*.5,u[None],-away[None],np.array([w+.08]),d+.12,z-bottom)
                sites[address] = ([*center,z],w)
                b.dice = r.uniform(.35,.92)
                house(b,r,rule,center,np.arctan2(*u[::-1]),z)
                if rule.get("lift") and walk:
                    n = int(np.ceil(rule["lift"]/.18))
                    for step_ in range(n):
                        h = rule["lift"]*(1-step_/n)
                        b.boards((pave,"#b1a089"),(front-away*((step_+.5)*walk/n))[None],z+h/2,u[None],-away[None],np.array([1.7]),walk/n,h)
                growth = max(rule["grown"],rule["abandoned"])
                for t in np.arange(.1,growth,.14):
                    pt = center-away*(d/2+.14)+u*w*(.45-((t+b.dice)*3.7)%.9)
                    b.weeds.append((*pt,z,b.dice*7,(.37+.86*t)*growth,0))
                post = mid[:2]+away*(half+walk*.46)+u*w*.44
                if s.get("trees") and j%2==0:
                    b.trees.append((*post,z,r.random()*6,r.uniform(.74,1.28),0))
                elif s.get("lamps"):
                    b.box(TRIM,IRON,*post,.115,.115,z,z+3.48)
                    b.box(LAMP,LIGHT,*post,.33,.33,z+3.47,z+3.98)
                    b.box(TRIM,IRON,*post,.47,.47,z+3.98,z+4.08)
    return sites


@lru_cache(maxsize=3)
def streets(size,height,seed,traffic,wet,snow,square,changes,settlement,ground,models,lens):
    s,edits = json.loads(settlement),json.loads(changes)
    if not 0<=traffic<=2: raise ValueError("Use traffic from 0 to 2")
    r = np.random.default_rng(seed)
    b = Blocks(models=dict(models),lens=lens)
    lines = paths(size,s) if s and not s.get("grid") else None
    if lines is not None and not lines: raise ValueError("Give a street with two points, or rows=1")
    if lines:
        sites = plots(b,s,lines,edits,ground,seed)
        pitch,roads,centers = s.get("spacing",11),[],{}
    else:
        if size<136+60*int(square): raise ValueError("Use size 196 or more for a square, 136 for a traffic grid or town='village' for a lane")
        n = min(range(2+int(square),int((size-16)/60)+1,2),key=lambda k:abs((size-16)/k-72))
        pitch = (size-16)/n
        roads = (np.arange(n+1)-n*.5)*pitch
        b.dice = pitch/128
        b.box(ROAD,"#36383d",0,0,size,size,-.3,0)
        numbers = [k for k in range(-(n//2),n//2+1) if k or square]
        centers = dict(zip(numbers,roads[:-1]+pitch/2))
        sites = b.sites
        for i,x in centers.items():
            for j,y in centers.items():
                radius = np.hypot(x,y)/size
                h = max(12,min(height,height*r.uniform(.24,1.12)*np.exp(-6.1*radius**2)))
                address = f"{i},{j}"
                change = {**{k:s[k] for k in ("style","plots","paving") if k in s and s[k]!=TOWNS["city"].get(k)},**district(edits.pop(address,{}))}
                lots = {k:district(edits.pop(k)) for k in list(edits) if k.startswith(address+"/")}
                local = r
                if change or lots:
                    local = np.random.default_rng(change.pop("seed")) if "seed" in change else deepcopy(r)
                    block(Blocks(),r,x,y,pitch,h,i==j==0,address)
                block(b,local,x,y,pitch,h,i==j==0,address,lots,**change)
                edits.update(lots)
    if edits: raise ValueError(f"Unknown address {next(iter(edits))}. Try {next(iter(sites),'1,1')} or read plan()")
    weather = int(wet or snow)+2*int(snow)+4*int(square)
    mesh = b.mesh(weather,None if lines else pitch)
    mesh.land = settle(b.land) if ground else None
    mesh.roads,mesh.pitch,mesh.centers = roads,pitch,centers
    mesh.sites,mesh.lines = sites,lines
    mesh.tracks = list(routes(b,s,traffic)) if lines else []
    mesh.walks,mesh.walkers = b.walks,s.get("walkers",{})
    changes = json.loads(changes)
    mesh.addresses = list(changes)
    mesh.names = {k:v["name"] for k,v in changes.items() if isinstance(v,dict) and "name" in v}
    for key in sites:
        parent = key.rstrip("0123456789") if lines else key.split("/")[0]
        if parent in mesh.names: mesh.names.setdefault(key,mesh.names[parent]+key[len(parent):])
    mesh.street = []
    for name,places in (("trees",b.trees),("grove",b.grove),("posts",b.posts),("weeds",b.weeds)):
        if not places or name!="weeds" and not s.get("lamps" if name=="posts" else "trees",True):
            continue
        model = posts(pitch,weather) if name=="posts" else tree(snow,dict(kind="vine",height=2.7,leaf_size=.022,branching=25) if name=="weeds" else s.get("trees",True))
        a = np.asarray(places)
        size_ = a[:,4] if name!="posts" else 1
        data = np.zeros((len(a),4))
        if name!="posts":
            data[:,0] = a[:,5]
        else:
            data[:,0] = abs(np.sin(a[:,3]))
        group = Swarm(model,a[:,:3],turns([0,0,1],a[:,3]),size_,data=data,traced=False)
        group.covered = hasattr(model,"rule")
        group.records[:,30] = -22 if group.covered else -20
        mesh.street.append((name,group))
    mesh.lanes = lanes(r,roads,pitch,traffic) if traffic and not lines else ()
    mesh.size, mesh.wet = size, wet or snow or s.get("canal",False)
    # Studio counts a swarm once against its geometry budget. The receipt counts every copy.
    mesh.cost = triangle_count(mesh)+sum(triangle_count(group.mesh) for _,group in mesh.street)
    mesh.cost += sum(triangle_count(model) for pieces,*_ in mesh.tracks for model,_ in pieces)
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
        if address in self.mesh.sites:
            p,w = self.mesh.sites[address]
            return self.point(*p),w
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
        if m.lines:
            return dict(streets=m.lines,blocks={k:dict(middle=list(self.point(*p)),size=w) for k,(p,w) in m.sites.items()})
        # Rotated streets have no single world x or y. Read offsets on the two city axes.
        aligned = np.array_equal(self.turn,np.eye(3))
        streets = {k:np.round(m.roads+(self.origin[i] if aligned else 0),5).tolist() for i,k in enumerate("xy")}
        blocks = {key:dict(middle=np.round(self.block(key)[0],5).tolist(),size=round(self.block(key)[1],5)) for key in m.addresses}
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
    ride(scene,host,t,name,town,daylight)
