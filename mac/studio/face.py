"""A draw in proportions. The eyes are at zero, one unit is a centimetre."""
import numpy as np

# Adult anchors in mm, table 1 and country tables, J Craniofac Surg 16 (2005) 615–646.
# n-gn 111.8±5.2 / 121.3±6.8, zy-zy 129.9±5.3 / 137.1±4.3, go-go 91.1±5.9 / 97.1±5.8,
# al-al 31.4±1.9 / 34.7±2.6, ch-ch 49.8±3.2 / 53.3±3.3. Broadened for the street.
# Head length, breadth, bigonial, face height, bizygomatic, in that order.
# JMCJMS 2021 9(2) table 3, doi:10.3126/jmcjms.v9i2.43258 (pooled, one sample).
R = np.array([[1,.253,.361,.446,.374],[.253,1,.339,.395,.668],[.361,.339,1,.487,.572],
              [.446,.395,.487,1,.570],[.374,.668,.572,.570,1]])
# Mean, change with maturity and sex, spread. Relief and soft tissue are artistic.
FACE = dict(depth=(1,.04,.05),width=(1,.04,.054),jaw=(.988,.072,.087),length=(1,.085,.066),cheeks=(1,.06,.064),
    forehead=(1,.08,.10),slope=(1,.36,.35),ridge=(1,.73,.41),orbit=(1,.25,.38),spacing=(1,.035,.057),
    tilt=(0,-.028,.089),fold=(.54,-.1,.38),open=(1,-.12,.155),bridge=(1,.19,.23),root=(1,.09,.19),
    nose=(1,.105,.132),tip=(1,.18,.24),wings=(1,.08,.14),cheekHeight=(1,0,.21),cheekFront=(1,0,.20),
    bite=(1,.05,.23),angle=(1,.23,.25),chin=(1,.16,.17),chinWidth=(1,.24,.22),chinFront=(1,.2,.22),
    asymmetry=(0,0,.14),full=(.28,-.08,.24),mouth=(1,.07,.115),lips=(1,-.13,.26),smile=(0,0,.17),
    ear=(1,.066,.08),flare=(1,0,.23),point=(0,0,.15),brow=(1,.47,.23),arch=(1,-.34,.29))
BODY = dict(shoulders=(.94,.11,.044),hips=(1,-.035,.05),arms=(1,.02,.036),legs=(1,0,.041),
            muscle=(.18,.46,.15),belly=(.16,.14,.18),bust=(1,-1,.15))
BOOK = FACE | BODY
A = np.eye(len(BOOK))
A[:5,:5] = np.linalg.cholesky(R)
for child,parent,r in (("chinWidth","jaw",.62),("angle","jaw",.44),("chin","length",.52),("forehead","length",.33),
        ("spacing","cheeks",.46),("orbit","ridge",.42),("tip","bridge",.5),("wings","nose",.54),("root","nose",.39),
        ("mouth","jaw",.4),("shoulders","width",.32),("arms","legs",.57)):
    i = list(BOOK).index(child)
    A[i,i] = np.sqrt(1-r*r)
    A[i] += r*A[list(BOOK).index(parent)]
C = A@A.T


def draw(seed,age,male,weight,given):
    # Childhood reaches adult cranial size before nose and lower face (PMC4841054, table 4).
    young,old = np.clip([(18-age)/14,(age-34)/51],0,1)
    man = male*(1-young)
    mean,sex,sd = np.array(list(BOOK.values())).T
    mean += man*sex
    for k,d in dict(length=-.18*young,nose=.09*old-.15*young,tip=.14*old-.28*young,ridge=-.33*young,
            bridge=-.24*young,ear=.16*old,open=.13*young-.17*old,full=.53*young-.31*old+.49*weight,
            lips=-.32*old,smile=-.16*old,shoulders=.065*weight-.10*young,belly=.48*weight+.22*old,
            hips=.084*weight*(1-.68*man)-.1*young,bust=-young,muscle=-.16*old).items(): mean[list(BOOK).index(k)] += d
    z = A@np.random.default_rng([seed,37]).normal(size=len(mean))
    z = 2.45*np.tanh(z/2.45)
    # Keep the residual of the same draw when a measurement is pinned.
    ids = [i for i,k in enumerate(BOOK) if k in given]
    if ids:
        target = [given[list(BOOK)[i]] for i in ids]
        want = [(-1.65 if v in ("low","small","short","narrow","thin") else 1.65) if isinstance(v,str) else (v-mean[i])/sd[i] for i,v in zip(ids,target)]
        z += C[:,ids]@np.linalg.solve(C[np.ix_(ids,ids)],want-z[ids])
    return dict(zip(BOOK,mean+sd*z))


def skull(p,m,eyes=156.8):
    x,y,h = p.T
    z = h-eyes
    dx,dy,dz = q = p.astype(np.result_type(p,np.float32),copy=True).T
    cap = np.clip((z+6)/6,0,1)
    dx *= 1+(m["width"]-1)*cap
    dy *= 1+(m["depth"]-1)*cap*np.clip((y+7)/6,0,1)
    dz += np.maximum(z,0)*(m["forehead"]-1)*.73
    dy += .24*(m["slope"]-1)*np.maximum(z-2,0)*np.clip((-y-1)/4,0,1)
    return q.T


def head(p,m,eyes=156.8):
    x,y,h = p.T
    z,a,side = h-eyes,abs(x),np.tanh(x)
    old,man = min(1,m["age"]),m["male"]
    front = np.clip((-y-1)/4,0,1)
    def near(at,up,r,s): return np.exp(-((a-at)/r)**2-((z-up)/s)**2)*front
    dx,dy,dz = q = skull(p,m,eyes).T
    ear = np.clip((a-5.95)/1.46,0,1)*np.exp(-((z+1)/4)**4-((y-.8)/2.25)**4)
    dx += side*ear*(1.65*(m["flare"]-1)+.33*m["point"])
    dz += ear*((z+1.5)*(m["ear"]-1)+m["point"]*np.clip((z+1)/2,0,1))
    eye = near(3.12,0,2.32,1.66)
    brow = near(3,1.82,2.54,.88)
    dx += side*3.12*(m["spacing"]-m["width"])*eye
    dz += ((a-3.12)*m["tilt"]+z*(m["open"]-1)+.55*side*m["asymmetry"])*eye
    dz += ((m["arch"]-1)*(.56+.34*(a-3))-.28*man-.24*old)*brow
    dy += .54*(m["orbit"]-1)*eye-.43*(m["ridge"]-1)*brow
    dy += (.15*m["fold"]-.09)*near(3,.76-.08*(a-3)**2,1.52,.17)-.18*old*near(3,.94,1.8,.41)
    bone = near(4.6,-2.16,2.64,2.35)
    cheek = near(4,-4.65,2.16,2.22)
    dx += side*(5.8*(m["cheeks"]-1)*bone+.72*m["full"]*cheek-.34*old*near(6,1,2,2.3))
    dy -= 1.64*(m["cheekFront"]-1)*bone+.82*m["full"]*cheek
    dz += 1.75*(m["cheekHeight"]-1)*bone-.66*old*cheek
    nose = near(0,-3.48,2.2,1.55)
    bridge = near(0,-1.3,1.12,2.2)
    tip = near(0,-3.38,.94,1.02)
    dx += x*((m["nose"]-1)*nose+(m["root"]-1)*bridge+.63*(m["wings"]-1)*near(1.22,-3.81,.82,.86))+m["asymmetry"]*nose
    dy -= 1.6*(m["bridge"]-1)*bridge+1.34*(m["tip"]-1)*tip+.31*man*nose
    dz -= (.35*old+.35*(m["tip"]-1))*nose
    jaw = np.exp(-((z+7.5)/4.24)**2)*np.clip((2-y)/3,0,1)
    chin = near(0,-10,3.56,1.94)
    corner = near(4,-7.76,2.4,2)
    dx += x*((m["jaw"]-1)*jaw+.39*(m["chinWidth"]-1)*chin)+side*(.24*old+.23*m["muscle"]+.26*m["full"])*corner
    dy -= (m["bite"]-1)*near(0,-5.56,3.64,2.54)+1.7*(m["chinFront"]-1)*chin
    dz += np.minimum(z,0)*.79*(m["length"]-1)*np.clip((2-y)/6,0,1)*np.clip((z+15)/4,0,1)
    dz -= 1.27*(m["chin"]-1)*chin+(1.17*(m["angle"]-1)+.49*old)*corner
    mouth = near(0,-6.6,3.86,1.52)
    dx += x*(m["mouth"]-1)*mouth
    dy -= .58*(m["lips"]-1)*mouth
    dz += ((z+6.6)*(m["lips"]-1)+a*.61*m["smile"]+.39*x*m["asymmetry"])*mouth
    return q.T


def identity(w):
    """Colour is specified in sRGB. The blood also tints the thin places in complexion."""
    seed,age,male = w["seed"],w["age"],w["male"]
    rng = np.random.default_rng([seed,71])
    skin,hair = w["skin"],w["hair"]
    young,old = np.clip([(18-age)/14,(age-34)/51],0,1)
    weight = w.get("weight",(w["build"]-1)*4+(w["waist"]-1)*2)
    if isinstance(weight,str): weight = -1 if weight in ("thin","low","small") else 1
    if "weight" in w: w.update(build=1+.13*weight,waist=1+.18*weight)
    blood = skin.setdefault("blood",round(rng.uniform(.25,.82),3))
    mel = skin.setdefault("melanin",round(rng.uniform(.06,.93),3))
    def dye(rgb): return "#%02x%02x%02x"%tuple(np.clip(rgb,0,255).astype(int))
    if "color" not in skin:
        skin["color"] = dye(np.array([251,219,197])*np.exp(-mel*np.array([1.36,1.65,1.72])-blood*np.array([.04,.23,.23])))
    dark = rng.uniform(.2,.85)+.57*mel
    hair.setdefault("color",dye(np.array([224,177,120])*np.exp(-dark*np.array([2.76,2.96,2.79]))+12))
    hair.setdefault("grey",round(np.clip((old-.21+rng.normal(0,.08))*1.16,0,1),3))
    hair.setdefault("recession",round(max(0,old*male*rng.uniform(-.5,1.7)),3))
    hair.setdefault("stubble",round(male*(1-young)*rng.uniform(0,.67),3))
    given = {**w.get("measures",{}),**w.get("body",{}),**w.get("face",{})}
    if "mood" in w: given.setdefault("smile",.43*w["mood"])
    m = draw(seed,age,male,weight,given)
    w["face"] = {**{k:round(m[k],4) for k in FACE if k in given or k in ("arch","brow","point","ear","flare")},**{k:v for k,v in given.items() if k in ("eyes","iris")}}
    w["face"].setdefault("eyes",dye(np.array([88,108,112]) if dark<.51 else np.array([96,60,37])*(1.51-.67*dark)))
    w["face"].setdefault("iris",round(rng.uniform(.61,.72),3))
    w["body"] = {k:round(m[k],4) for k in BODY}
    w.setdefault("posture",round(rng.normal(1+6*old,2),2))
    return w
