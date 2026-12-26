"""A small piece, its size in metres and how it lies."""
from functools import cache
from pathlib import Path
import numpy as np
import json,re

FILE = Path(__file__).with_suffix(".npz")


def learn(rgb,h,r):
    """Store ranks in the colour's own axes. A small pixel needs the inverse curve.
    A large one needs its average over the variance lost to filtering."""
    from scipy.special import ndtri
    from scipy.ndimage import gaussian_filter1d
    c = rgb.reshape(-1,3)**2.2
    mu = c.mean(0)
    axes = np.linalg.eigh(np.cov(c.T))[1]
    values = np.column_stack(((c-mu)@axes,h.ravel(),r.ravel()))
    table = np.zeros((19,64,4),'f2')
    table[18,:3,:3],table[18,3,:3] = axes.T,mu
    fields = []
    for i,v in enumerate(values.T):
        # Ties take the middle rank, even on a piece with just two inks.
        s,back,count = np.unique(v,return_inverse=True,return_counts=True)
        ranks = ndtri((np.cumsum(count)-.5*count)/len(c))
        g = ranks[back].reshape(256,256)
        fields.append(np.clip(np.rint(g*10+31.5),0,63).astype('u1'))
        curve = np.interp(np.linspace(-6,6,241),ranks,s)
        for level in range(9):
            width = np.sqrt(max(0,1-g.var()))*20
            wide = gaussian_filter1d(curve,width) if width>.01 else curve
            table[9*(i//4)+level,:,i%4] = np.interp(np.arange(64)*2+57,np.arange(241),wide)
            if level<8: g = g.reshape(len(g)//2,2,-1,2).mean((1,3))
    return np.stack(fields),table


def photograph(path):
    from PIL import Image,ImageOps
    from scipy.ndimage import gaussian_filter
    with Image.open(path) as im:
        c = np.asarray(ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"),(256,256)),float)/255
    l = c @ [.21,.72,.07]
    c *= ((l.mean()+.06)/(gaussian_filter(l,32)+.06))[:,:,None]
    # Remove the jump across each edge without mirroring the entire picture.
    for a in (c,c.swapaxes(0,1)):
        jump = .5*(a[0]-a[-1])*np.linspace(1,0,15)[:,None,None]**2
        a[:15] -= jump
        a[:-16:-1] += jump
    l = c.mean(2)
    h = .002*(l-l.mean())/max(.05,l.std())
    return learn(np.clip(c,0,1),h,.85-.28*l)


def row(piece="split",across=1,color=None,lay="free",**fields):
    return dict(piece=piece,across=across,lay=lay,**({"color":color} if color else {}),**fields)


# The first rows have short addresses in building and figure meshes.
ROWS = dict(
    rock=row("bed",4,"#917e68","along",relief=2.8,range=1,cracks=.32),
    stone=row("split",.75,"#aca08a","laid",unit=[.59,.275],joint=.015,contrast=.49),
    earth=row("soil",1.2,"#704b31",relief=2), sand=row("sand",.65,"#dcb784",relief=.45),
    grass=row("litter",1.4,"#607136"), moss=row("litter",.45,"#54602b",relief=2),
    snow=row("snow",2.5,"#ecf2fb",roughness=.79), ice=row("split",1.2,"#82b4cc",roughness=.16,relief=.25),
    bark=row("furrow",.58,"#694834","along",relief=4,cracks=.46),
    wood=row("grain",.47,"#b37a4d","laid",unit=[2.7,.15],joint=.003,roughness=.43,mortar="#362418"),
    leaf=row("grain",.12,"#4b7827","along",angle=90,through=.42),
    brick=row("fired",.31,"#ac573c","laid",unit=[.225,.075],joint=.011,relief=.51,mortar="#a49984"),
    concrete=row("cast",1.5,"#999589",relief=3), plaster=row("cast",.65,"#e4d5ba",contrast=.64,relief=2.5),
    rust=row("oxide",.7,metal=.28,relief=2), paint=row("oxide",.85,"#39757c",roughness=.31,contrast=.18,metal=.32,rust=.3),
    cloth=row("weave",.16,"#8e3431"), leather=row("hide",.3), skin=row("hide",.09,"#c48b72",contrast=.28),
    scales=row("hide",1.9,"#35675b",cracks=.7), lava=row(color="#302421",colors=["#302421","#190f09","#692913","#ff6b17"],glow=6,cracks=.88),
    beech=row("smooth",.58,"#857e72","along",contrast=.46,relief=.32), birch=row("bed",.53,"#dddbca","along",contrast=.38,cracks=.48),
    pine=row("furrow",.58,"#775340","along",relief=4,cracks=.5), litter=row("litter",1.4),
    granite=row("split",2,"#969390",range=1,contrast=.72,relief=1.8),
    basalt=row("split",2,"#464342",range=1,cracks=.52,relief=2.5),
    sandstone=row("bed",3,"#be8759","along",range=1,relief=2),
    limestone=row("bed",1.8,"#c7bca4","along",range=1,relief=2,contrast=.65))
DEFAULT = row() | dict(relief=1,contrast=1,metal=0,angle=0,range=0,cracks=0,veins=0,glow=0,
                       moss=0,wet=0,dust=0,rust=0,years=0,through=0,joint=.01,mortar="#847965",grout="concrete")
WISH = {"darker":(-.55,-.55,-.55), "redder":(.65,-.2,-.2), "coarser":(0,0,0,1,.32),
        "more cracked":(0,0,0,0,.25,.54), "mossy":(0,0,0,0,0,0,.67),
        "polished":(0,0,0,0,-.22,0,0,-.62), "old":(0,0,0,0,0,0,0,0,.78)}


def resolve(value):
    from .schema import Problem
    d = dict(like=value) if isinstance(value,str) else dict(value)
    name = d.pop("like",None)
    if name and name not in ROWS: raise Problem("made.like",f"Unknown matter {name}. Try describe made or give piece and across")
    d = DEFAULT | ROWS.get(name,{}) | d
    if d["across"]<=0: raise Problem("made.across","Give the width in metres, such as 1.2")
    if "colors" in d:
        d.setdefault("color",d["colors"][0])
        if not name: d.update(veins=value.get("veins",.4),cracks=value.get("cracks",.45))
    if d["lay"]=="laid": d.setdefault("unit",[.225,.075])
    if "mix" in d:
        b = resolve(d.pop("mix"))
        t = d.pop("share",.5)
        if t==1: return b
        if not t: return d
        # The measured mean is the colour when no dye was given.
        def mean(a):
            curve = source(a["piece"])[1]
            a.setdefault("roughness",float(curve[17,32,0]))
            return rgb(a["color"]) if "color" in a else curve[18,3,:3]
        c = mean(d)*(1-t)+mean(b)*t
        d["color"] = "#"+bytes(np.rint(255*c**(1/2.2)).astype("u1")).hex()
        for k,x in b.items():
            if isinstance(x,(int,float)) and k in d: d[k] += t*(x-d[k])
        d["piece"] = (d["piece"],b["piece"],t)
    return d


def rgb(c):
    return (np.array(list(bytes.fromhex(c[1:])))/255)**2.2


def recipe(value,cover=0,wear=0):
    return _recipe(json.dumps(value,sort_keys=True),cover,wear)


@cache
def _recipe(key,cover,wear):
    from .schema import Problem
    value = json.loads(key)
    if isinstance(value,dict):
        from .schema import INVENT,validate
        validate(value,INVENT,"made")
    if not cover and not wear and isinstance(value,str) and value in ROWS: return list(ROWS).index(value)+1
    d = resolve(value) if value is not None else dict(color="#ffffff",contrast=0,relief=0,roughness=.55)
    if wish:=d.pop("wish",""):
        words = re.split(r"\s*(?:,|\band\b)\s*",wish.lower().strip())
        if any(w not in WISH for w in words): raise Problem("made.wish","Combine with and or commas: "+", ".join(WISH))
        # Solve for the smallest shift along all requested directions together.
        a = np.array([np.pad(WISH[w],(0,9-len(WISH[w]))) for w in words])
        d["shift"] = np.linalg.lstsq(a,(a*a).sum(1),rcond=None)[0]
    source(d.get("piece","split"))
    recipes.append((DEFAULT|d,cover,wear))
    return len(recipes)-1


recipes = [(DEFAULT,0,0)]+[(DEFAULT|d,0,0) for d in ROWS.values()]


@cache
def source(key):
    from .schema import Problem
    try:
        with np.load(FILE) as data: return piece(data,key)
    except (OSError,ValueError) as e:
        raise Problem("made.piece",f"Give a JPEG or PNG, or a piece such as bed: {e}") from e


def piece(data,key):
    if isinstance(key,str):
        if key in data and not key.endswith("_curve"): return data[key],data[key+"_curve"]
        if Path(key).suffix.lower() not in (".png",".jpg",".jpeg"): raise ValueError("Use a JPEG or PNG")
        return photograph(key)
    # Mix once in linear light so the draw still needs just three patches.
    def original(name):
        g,t = piece(data,name)
        a,b,c,h = t[0,g[:4],np.arange(4)[:,None,None]]
        ink = np.stack((a,b,c),2)@t[18,:3,:3]+t[18,3,:3]
        return np.dstack((ink,h,t[9,g[4],0])).astype(float)
    a,b,t = key
    m = original(a)*(1-t)+original(b)*t
    return learn(np.clip(m[:,:,:3],0,1)**(1/2.2),m[:,:,3],m[:,:,4])


def displacement(value,q):
    """The same corners and mirrors as printPiece, at the vertices already split for the lens."""
    from scipy.ndimage import map_coordinates
    d,_,_ = recipes[recipe(value)]
    size = d["across"]*d.get("scale",1)*2**d.get("shift",[0]*4)[3]
    if d["lay"]=="laid": return 0
    a = np.radians(d["angle"])
    u,v = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@q[:,:2].T/size
    a,b = (u-.57735027*v)*1.6,v*1.84752086
    x,y = np.floor(a),np.floor(b)
    f,g = a-x,b-y
    side = (f+g>1).astype(float)
    w = np.array([abs(1-f-g),np.where(side,1-g,f),np.where(side,1-f,g)])
    w /= np.linalg.norm(w,axis=0)
    ranks,table = source(d["piece"])
    h = 31.5
    for i,j,k in ((side,side,0),(1,0,1),(0,1,2)):
        r = (x+i).astype('i8').astype('u4')[:,None]+(y+j).astype('i8').astype('u4')[:,None]*12582917+np.array([0,317,113,79],'u4')
        r ^= r>>16; r *= 0x7feb352d; r ^= r>>15; r *= 0x846ca68b; r ^= r>>16
        l,m,s,t = r.T/4294967296-.5
        turn = (d["lay"]=="free") & (l>0)
        at = np.array([m+np.sign(t)*np.where(turn,u,v),l+np.sign(s)*np.where(turn,v,u)])
        h += w[k]*(map_coordinates(ranks[3],at*256-.5,order=1,mode="grid-wrap",output=float)-31.5)
    return np.interp(h,np.arange(64),table[0,:,3])*size*d["relief"]


def maps():
    """Two layers per piece. Curves count from the foot of the table, recipes from the head."""
    pieces,atlas,curves = {},[],[]
    table = np.zeros((len(recipes),64,4),"f4")
    for i,(d,cover,wear) in enumerate(recipes[:len(table)]):
        key = d["piece"]
        if key not in pieces:
            g,t = source(key)
            pieces[key] = len(curves)
            curves.append(t.astype("f4"))
            h = t[0,g[3],3].astype("f4")
            y,x = np.gradient(h*256)
            ranks = np.rint(np.arange(64)*255/63).astype("u1")[g]
            relief = np.clip(128+np.stack((x,y,h*76),2)*127.5,0,255).astype("u1")
            atlas.extend((ranks[:4].transpose(1,2,0),np.dstack((ranks[4],relief))))
        j = pieces[key]
        axes = curves[j][18,:4,:3]
        mean = axes[3]
        color = rgb(d["color"]) if "color" in d else mean
        delta = d.get("shift",np.zeros(9))
        size,bump,crack,moss,polish,age = delta[3:]
        rough = d.get("roughness",curves[j][17,32,0])
        ink = d.get("colors",[])
        unit = d.get("unit",[0,0])
        a = np.radians(d["angle"])
        table[i,:14] = [
            [j,d["across"]*d.get("scale",1)*2**size,d["lay"]=="free",d["range"]],
            [*color*np.exp2(delta[:3]),d["contrast"]],[*mean,d["relief"]*2**bump],
            [*unit,d["joint"],d["lay"]=="laid"],[*rgb(d["mortar"]),rough+polish-curves[j][17,32,0]],
            [d["metal"],d["cracks"]+crack,d["moss"]+moss,d["years"]/55+age+wear],
            [d["wet"],d["rust"],d["dust"],cover],[np.cos(a),np.sin(a),d["through"],len(ink)],
            *[[*(rgb(ink[min(k,len(ink)-1)]) if ink else [0,0,0]),v] for k,v in enumerate((d["veins"],d["glow"],0,0))],
            [*axes[0],0],[*axes[1],0]]
        table[i,14,:3] = axes[2]
        table[i,15,0] = list(ROWS).index(d["grout"])+1
    return np.stack(atlas),np.concatenate([table,*curves[::-1]])
