"""A small piece, its size in metres and how it lies."""
from functools import cache
from pathlib import Path
import numpy as np
import json,re

from .once import Agreed,hangs,shelf,stamp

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
    c *= ((l.mean()+.4)/(gaussian_filter(l,64)+.4))[:,:,None]
    # Remove the jump across each edge without mirroring the entire picture.
    for a in (c,c.swapaxes(0,1)):
        jump = .5*(a[0]-a[-1])*np.linspace(1,0,15)[:,None,None]**2
        a[:15] -= jump
        a[:-16:-1] += jump
    l = c.mean(2)
    h = .002*(l-l.mean())/max(.05,l.std())
    return learn(np.clip(c[::-1],0,1),h[::-1],.85-.28*l[::-1])


def row(piece="split",across=1,color=None,lay="free",**fields):
    return dict(piece=piece,across=across,lay=lay,**({"color":color} if color else {}),**fields)


# The first rows have short addresses in building and figure meshes.
ROWS = dict(
    rock=row("bed",4,"#917e68","along",relief=2.8,range=1,cracks=.32),
    stone=row("split",.75,"#aca08a","laid",unit=[.59,.275],joint=.015,contrast=.49,stain=.57),
    earth=row("soil",1.2,"#704b31",relief=2,drinks=.25), sand=row("sand",.65,"#dcb784",relief=.45,drinks=1),
    grass=row("litter",1.4,"#607136",drinks=1), moss=row("litter",.45,"#54602b",relief=2,drinks=1),
    snow=row("snow",2.5,"#ecf2fb",roughness=.79,drinks=1), ice=row("split",1.2,"#82b4cc",roughness=.16,relief=.25),
    bark=row("furrow",.58,"#694834","along",relief=4,cracks=.46,drinks=.5),
    wood=row("grain",.47,"#b37a4d","laid",unit=[2.7,.15],joint=.003,roughness=.43,mortar="#362418",drinks=.3),
    leaf=row("grain",.12,"#4b7827","along",angle=90,through=.42),
    brick=row("fired",.31,"#ac573c","laid",unit=[.225,.075],joint=.011,relief=.51,mortar="#c7bda7",stain=.64,drinks=.3),
    concrete=row("cast",.92,"#999589",relief=3,peel=.73,stain=.51), plaster=row("cast",.65,"#e4d5ba",contrast=.64,relief=2.5,peel=.92,stain=.62),
    rust=row("oxide",.38,"#91421d",contrast=.42,roughness=.9,relief=1.6), paint=row("oxide",.85,"#39757c",roughness=.31,contrast=.18,metal=.32,rust=.3),
    cloth=row("weave",.16,"#8e3431",drinks=1), leather=row("hide",.3), skin=row("hide",.09,"#c48b72",contrast=.28),
    scales=row("hide",1.9,"#35675b",cracks=.7), lava=row(color="#302421",colors=["#302421","#190f09","#692913","#ff6b17"],glow=6,cracks=.88),
    beech=row("smooth",.58,"#857e72","along",contrast=.46,relief=.32), birch=row("bed",.53,"#dddbca","along",contrast=.46,cracks=.48,peel=.46,relief=1.6),
    pine=row("furrow",.58,"#775340","along",relief=4,cracks=.5), litter=row("litter",1.4,drinks=1),
    granite=row("sand",.12,"#807974",crystal=.0036,roughness=.62,contrast=.52,relief=.52),
    basalt=row("split",2,"#464342",range=1,cracks=.52,relief=2.5),
    sandstone=row("bed",3,"#be8759","along",range=1,relief=2,drinks=.3),
    limestone=row("bed",1.8,"#c7bca4","along",range=1,relief=2,contrast=.65),
    copper=row("oxide",.36,"#a75930",contrast=.45,roughness=.32,metal=.92,patina=.73),
    weave=row("weave",.18,"#c5ac8a",through=.18,roughness=.88,drinks=1),
    peach=row("hide",.064,"#e88944",contrast=.35,relief=.15,through=.37,roughness=.87),
    wax=row("smooth",.17,"#ffc275",relief=.08,through=.58,roughness=.32,contrast=.13),
    clay=row("cast",.27,"#a15437",relief=.32,wet=.86),
    frost=row("snow",.09,"#deeffb",crystal=.001,roughness=.42,through=.22),
    oil=row("smooth",.43,"#403622",relief=.014,roughness=.08,contrast=.28))
DEFAULT = row() | dict(relief=1,contrast=1,metal=0,angle=0,range=0,cracks=0,veins=0,glow=0,
                       moss=0,wet=0,dust=0,rust=0,years=0,through=0,joint=.01,mortar="#847965",grout="concrete",
                       crystal=0,patina=0,stain=0,peel=0,frost=0,burn=0,rise=0,bleach=0,drinks=0)
# Pigment and tool depth are relative to the piece. Coatings are shares of the face.
WISH = {"darker":dict(dye=.28),"redder":dict(dye=[1.18,.31,.18]),"coarser":dict(width=2,depth=1.3),
        "cracked":dict(cracks=.6),"mossy":dict(moss=.76),"polished":dict(depth=.012,roughness=.085),
        "old":dict(years=44),"sun bleached":dict(bleach=.72),"salty":dict(frost=.34),
        "freshly cut":dict(depth=.29,roughness=.39,years=0),"burnt":dict(burn=1),
        "wet":dict(wet=1),"worn by hands":dict(depth=.12,roughness=.23,dye=.73),
        "frozen":dict(frost=.9,roughness=.27),"under the sea":dict(moss=.48,wet=.7,frost=.17),
        "dusty":dict(dust=.64),"rough":dict(roughness=.91)}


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
    """The number of a material, the same in all processes of a command. Whatever is made with it hangs on that number."""
    return hangs(numbered,json.dumps(value,sort_keys=True),cover,wear)


def numbered(key,cover,wear):
    i = _recipe(key,cover,wear)
    active.add(i)
    d = recipes[i][0]
    if d["lay"]=="laid": active.add(list(ROWS).index(d["grout"])+1)
    return i


@cache
def _recipe(key,cover,wear):
    value = json.loads(key)
    if not cover and not wear and isinstance(value,str) and value in ROWS: return list(ROWS).index(value)+1
    source(invented(key).get("piece","split"))
    i = len(ROWS)+1+invents.place(json.dumps([key,cover,wear],default=lambda v: v.item()))
    with shelf:
        while len(recipes)<=i:
            one,*rest = json.loads(invents.lines[len(recipes)-len(ROWS)-1])
            recipes.append((DEFAULT|invented(one),*rest))
    return i


invents = Agreed("matter")


@cache
def invented(key):
    """Everything about a material that somebody describes."""
    from .schema import INVENT,Problem,validate
    value = json.loads(key)
    if isinstance(value,dict): validate(value,INVENT,"made")
    d = resolve(value) if value is not None else dict(color="#ffffff",contrast=0,relief=0,roughness=.55)
    for word in re.split(r"\s*(?:,|\band\b)\s*",d.pop("wish","").lower().strip()):
        if not word: continue
        if word.endswith("at one end"): word,d["rise"] = word[:-10].strip(),1
        if word.endswith("from below"): word,d["rise"] = word[:-10].strip(),-1
        word = word.replace("a thousand","1000")
        if years:=re.match(r"(\d+) years *",word):
            d["years"],word = int(years[1]),word[years.end():]
            if not word: continue
        more = re.match(r"(more|less|very) ",word)
        if more: word = word[more.end():]
        change = WISH.get(word,{word:1} if isinstance(DEFAULT.get(word),(float,int)) or word=="roughness" else {})
        if not change: raise Problem("made.wish","Try more or less with a numeric field, or combine "+", ".join(WISH))
        for k,v in change.items():
            if k=="dye": d[k] = np.multiply(d.get(k,1),v)
            elif k=="depth": d["relief"] *= v
            elif k=="width": d["across"] *= v
            elif more:
                x = d[k] if k in d else float(source(d["piece"])[1][17,32,0])
                limit = INVENT["properties"][k].get("maximum",max(1.5*x,v))
                d[k] = x*.4 if more[1]=="less" else x+.74*(limit-x)
            else: d[k] = v
    return d


# A plain town still needs the paving stone and its grout.
active = {2,13}
recipes = [(DEFAULT,0,0)]+[(DEFAULT|d,0,0) for d in ROWS.values()]


def source(key):
    """The patch of a piece, or of a picture as it is now."""
    def seen(k): return tuple(map(seen,k)) if isinstance(k,tuple) else hangs(stamp,k) if isinstance(k,str) and Path(k).suffix else None
    return _source(key,seen(key))


@cache
def _source(key,_):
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


def dice(x,y,step):
    r = x.astype("i8").astype("u4")[:,None]+y.astype("i8").astype("u4")[:,None]*step+np.array([0,9,47,31] if step==317 else [0,317,113,79],"u4")
    r ^= r>>16; r *= 0x7feb352d; r ^= r>>15; r *= 0x846ca68b; r ^= r>>16
    return r.T/4294967296-.5


def displacement(d,q):
    """The same corners and mirrors as printPiece, on the dominant plane."""
    from scipy.ndimage import map_coordinates
    size = d["across"]*d.get("scale",1)
    a = np.radians(d["angle"])
    u,v = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@q.T/size
    ranks,table = source(d["piece"])
    def sample(x,y):
        return map_coordinates(ranks[3],np.array([y,x])*256-.5,order=1,mode="grid-wrap",output=float)
    depth = 0
    if d["lay"]=="laid":
        w,l = d["unit"]
        x,y = u*size/w+.31,v*size/l+.18
        x += .5*np.floor(y)
        edge = np.minimum((.5-abs(x%1-.5))*w,(.5-abs(y%1-.5))*l)
        joint = d["joint"]
        depth = joint*.49*np.clip(1.34-edge/max(joint,1e-8),0,1)
        m,n = dice(np.floor(x),np.floor(y),317)[:2]
        if max(d["unit"])<=size: u,v = u*np.sign(m),v*np.sign(n)
        u,v = u+m,v+n
    if d["lay"]=="laid" and max(d["unit"])<=size:
        h = sample(u,v)
    elif isinstance(d["piece"],str) and "." in d["piece"]:
        h = sample(u+.5,v+.5)
    else:
        a,b = (u-.57735027*v)*1.6,v*1.84752086
        x,y = np.floor(a),np.floor(b)
        f,g = a-x,b-y
        side = (f+g>1).astype(float)
        w = np.array([abs(1-f-g),np.where(side,1-g,f),np.where(side,1-f,g)])
        w /= np.linalg.norm(w,axis=0)
        h = 31.5
        for i,j,k in ((side,side,0),(1,0,1),(0,1,2)):
            l,m,s,t = dice(x+i,y+j,12582917)
            turn = (d["lay"]=="free") & (l>0)
            h += w[k]*(sample(l+np.sign(s)*np.where(turn,v,u),m+np.sign(t)*np.where(turn,u,v))-31.5)
    return np.interp(h,np.arange(64),table[0,:,3])*size*d["relief"]-depth


def maps():
    """Two layers per piece. Curves count from the foot of the table, recipes from the head."""
    pieces,atlas,curves = {},[],[]
    table = np.zeros((len(recipes),64,4),"f4")
    for i in sorted(active):
        d,cover,wear = recipes[i]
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
        rough = d.get("roughness",curves[j][17,32,0])
        ink = d.get("colors",[])
        unit = d.get("unit",[0,0])
        a = np.radians(d["angle"])
        table[i,:14] = [
            [j,d["across"]*d.get("scale",1),2 if isinstance(key,str) and "." in key else d["lay"]=="free",d["range"]],
            [*color*d.get("dye",1),d["contrast"]],[*mean,d["relief"]],
            [*unit,d["joint"],d["lay"]=="laid"],[*rgb(d["mortar"]),rough],
            [d["metal"],d["cracks"],d["moss"],d["years"]/55+wear],
            [d["wet"],d["rust"],d["dust"],cover],[np.cos(a),np.sin(a),d["through"],len(ink)],
            *[[*(rgb(ink[min(k,len(ink)-1)])*d.get("dye",1) if ink else [0,0,0]),v] for k,v in enumerate((d["veins"],d["glow"],0,0))],
            [*axes[0],0],[*axes[1],0]]
        table[i,14,:3] = axes[2]
        table[i,15:18] = [[list(ROWS).index(d["grout"])+1,curves[j][17,32,0],d["crystal"],d["stain"]],
                          [d["peel"],d["patina"],d["frost"],d["bleach"]],[d["burn"],d["rise"],0,0]]
    return np.stack(atlas),np.concatenate([table,*curves[::-1]])
