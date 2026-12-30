"""A move belongs to no rig. Read where each bone points, then walk those directions in the other body's measures."""
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from . import recording
from .doing import align
from .once import ByteCache

UP, DOWN, AHEAD = np.array([0.,0.,1.]), np.array([0.,0.,-1.]), np.array([0.,-1.,0.])
SIDES = ("left", "right")
NECK = 20.          # degrees a neck leans when somebody stands, the same in every body here
DIGITS = ("thumb", "index", "middle", "ring", "pinky")


def length(v): return np.linalg.norm(v, axis=-1)
def unit(v): return v/np.maximum(length(v)[...,None], 1e-10)
def dot(a, b): return (a*b).sum(-1)
def apply(R, v): return np.einsum("...ij,...j->...i", R, v)


def frame(z, across):
    z = unit(z)
    y = np.cross(z, across)
    # At a vertical pole the other axis may go along the bone.
    y = unit(np.where((length(y)<1e-7)[...,None], np.cross(z, np.eye(3)[abs(z).argmin(-1)]), y))
    return np.stack((np.cross(y,z), y, z), -1)


def direction(v):
    """Bridge a lost marker with the directions on either side."""
    good = length(v)>1e-8
    if not good.any(): raise ValueError("Cannot find the direction of a bone of zero length")
    v = unit(v)
    if not good.all():
        recording.fill(v,good)
        if (length(v)<1e-8).any(): raise ValueError("Cannot tell which way a bone turns between opposite directions")
        v = unit(v)
    return v


def carried(z, edge, start=0):
    """Carry the cross axis by the shortest turn between successive bone directions."""
    R = frame(z,edge)
    x,y = R[:,:,0],R[:,:,1]
    # Reflect across the bisector. Sum the roll relative to the temporary frames.
    half = unit(z[1:]+z[:-1])
    next_x = x[:-1]-2*dot(x[:-1],half)[:,None]*half
    roll = np.r_[0,np.cumsum(np.arctan2(dot(next_x,y[1:]),dot(next_x,x[1:])))]
    return R @ Rotation.from_rotvec((roll-roll[start])[:,None]*UP).as_matrix()


def named(names):
    """For arrays with names alone, require a label for each end of every long bone."""
    result, digits = {}, {}
    for i, label in enumerate(names):
        text = label.lower().split(":")[-1]
        word = re.sub("[^a-z]", "", text)
        if word in ("pelvis","hips","hip","root"): result["root"] = i
        if word in ("spine","chest"): result[word] = i
        if word.endswith("head"): result["head"] = i
        if word.endswith("neck"): result["neck"] = i
        for side in SIDES:
            suffix = text.endswith(("_"+side[0],"."+side[0]))
            if not suffix and (text.endswith(("_l","_r",".l",".r")) or side not in word and not word.startswith(side[0])): continue
            if any(other in word for other in SIDES if other!=side): continue
            part = word.replace(side, "")
            digit = next((f for f in DIGITS if f in part.replace("little","pinky")),None)
            if digit:
                digits.setdefault(side+"_"+digit,[]).append((text,i))
                continue
            if text.endswith(("_"+side[0],"."+side[0])): part = part[:-1]
            for key, tail in dict(thigh="thigh|upleg|upperleg|hip", shin="calf|shin|knee|leg|lowerleg",
                                  foot="ankle|foot", toes="toebase|toe|toes|ball", arm="shoulder|upperarm|arm",
                                  forearm="forearm|elbow|lowerarm", hand="hand|wrist").items():
                if re.search("("+tail+")$", part):
                    if "forearm" in part or "lowerarm" in part: key = "forearm"
                    if part.endswith("shoulder") and side+"_arm" in result: continue
                    result[side+"_"+key] = i
                    break
    for k,line in digits.items():
        for j,(_,i) in enumerate(sorted(line)[:4]): result[k+str(j)] = i
    for s in SIDES:
        if s+"_middle0" in result: result[s+"_palm"] = result[s+"_middle0"]
    return result


def anatomy(names, up, p):
    """Find the fork with two long, parallel chains and a third going to the shoulder fork.
    Measure along each branch so helpers at the joint don't count as bones."""
    hints = named(names)
    children = [[] for _ in names]
    for i, parent in enumerate(up):
        if parent >= 0: children[parent].append(i)
    def dist(i,j): return length(p[i]-p[j])
    ends = {i for k,i in hints.items() if k.endswith(("_hand","_foot"))}
    tips = {i for k,i in hints.items() if k.endswith(("_toes","_palm")) or k[-1].isdigit()}
    paths = {}
    for i in reversed(list(recording.order(up))):
        paths[i] = (0,[i]) if i in ends else max([(dist(i,j)+paths[j][0], [i]+paths[j][1]) for j in children[i]],
                                                 key=lambda q:(q[1][-1] in ends,q[0]),default=(0,[i]))
    forks = [i for i,c in enumerate(children) if len(c)>=3]
    def branches(i):
        return sorted(((dist(i,j)+paths[j][0], paths[j][1]) for j in children[i]), reverse=True)[:8]
    def pair(i):
        for (a,x),(b,y) in combinations(branches(i),2):
            if min(a,b)<1e-8 or min(len(x),len(y))<3: continue
            yield min(a,b)**2/max(a,b)*(1+dot(unit(p[x[-1]]-p[i]),unit(p[y[-1]]-p[i]))),i,x,y
    found = max((q for i in forks for q in pair(i)), default=None)
    if not found:
        required = ["head", *(s+"_"+k for s in SIDES for k in ("thigh","shin","foot","arm","forearm","hand"))]
        missing = [k for k in required if k not in hints]
        if missing: raise ValueError("Cannot locate "+", ".join(missing)+". Give parents and a standing rest_positions array or name those joints")
        return hints
    _, root, x, y = found
    down = unit((p[x[-1]]+p[y[-1]])/2-p[root])
    axis = -np.eye(3)[abs(down).argmax()]*np.sign(down[abs(down).argmax()])
    def above(i):
        while up[i] >= 0 and up[i] != root: i = up[i]
        return up[i] == root and i not in (x[0], y[0])
    def spread(i):
        for (a,l),(b,r) in combinations(branches(i),2):
            others = [q for _,q in branches(i) if q != l and q != r]
            h = max(others, key=lambda q: (p[q[-1]]-p[i])@axis)
            wide = length(np.cross(p[l[-1]]-p[r[-1]],axis))
            yield (min(a,b)+wide)*min(a,b)/max(1e-8,a,b),i,l,r,h
    chest = max((q for i in forks if above(i) for q in spread(i)), default=None)
    if not chest: raise ValueError("Cannot find a shoulder fork with two arms and a head. Give the joint tree and a standing rest pose")
    _, top, l, r, h = chest
    # Centre each pair on its two longest stretches. A twist joint can divide a stretch in two.
    def chain(path, leg):
        base = root if leg else top
        d = np.cumsum([dist(i,j) for i,j in zip([base]+path,path)])
        # A long upper spine can branch well below the collars. Count its rise just once.
        if not leg:
            d -= min(d[0],max(0,(p[path[0]]-p[top])@axis))
        roles = ("thigh","shin","foot") if leg else ("arm","forearm","hand")
        answer = {}
        for key, f in zip(roles, (.10,.46,.82) if leg else (.21,.55,.84)):
            hit = next((hints[s+"_"+key] for s in SIDES if hints.get(s+"_"+key) in path),None)
            answer[key] = hit if hit is not None else path[np.argmin(abs(d-f*d[-1]))]
        if not leg and not any(hints.get(s+"_hand") in path for s in SIDES):
            wrist = next((j for j in path if len(children[j])>=3),None)
            if wrist is not None: answer["hand"] = wrist
        for a,b in zip(roles,roles[1:]):
            if dist(answer[a],answer[b]) < .09*d[-1]: raise ValueError(f"Cannot separate {a} and {b} in the rest pose")
        end = answer[roles[-1]]
        after = path[path.index(end)+1:]
        if end in ends:
            after = [i for j in children[end] for i in paths[j][1] if i in tips or not names[j]]
        more = next((j for j in after if dist(end,j)>.025*d[-1]),None)
        if more is not None: answer["toes" if leg else "palm"] = more
        return answer
    legs = [chain(v,True) for v in (x,y)]
    arms = [chain(v,False) for v in (l,r)]
    # With no labels, feet point forward. The left side is up cross forward in a right-handed file.
    toe = sum((p[q["toes"]]-p[q["foot"]] for q in legs if "toes" in q), np.zeros(3))
    left = np.cross(axis,toe)
    for part in ("thigh","arm","foot"):
        if all(s+"_"+part in hints for s in SIDES):
            across = p[hints["left_"+part]]-p[hints["right_"+part]]
            if length(across)>1e-8:
                left = across
                break
    if length(left)<1e-8: raise ValueError("Give left and right joint names or include toes to show which way the skeleton faces")
    # A head may end at its pivot, or have a final marker at the crown.
    head = hints.get("head")
    if head not in h:
        shoulders = (p[arms[0]["arm"]]+p[arms[1]["arm"]])/2
        line = [j for j in h if dist(j,top)>.03*dist(root,top)]
        head = line[-2] if len(line)>=3 else min(h,key=lambda j:abs((p[j]-shoulders)@axis-.36*length(shoulders-p[root])))
    out = dict(root=root, chest=top, head=head)
    neck = next((j for j in h if dist(j,top)>.05*dist(root,top)),top)
    out["neck"] = neck if neck != out["head"] else top
    if dist(h[-1],head)>1e-7: out["crown"] = h[-1]
    for pair_, key in ((legs,"thigh"),(arms,"arm")):
        for side,q in zip(SIDES, sorted(pair_,key=lambda q:p[q[key]]@left,reverse=True)):
            out.update({side+"_"+k:v for k,v in q.items()})
            if key != "arm": continue
            wrist = q["hand"]
            lines = [[i for i in paths[j][1] if dist(i,wrist)>1e-7] for j in children[wrist]]
            lines = [line for line in lines if line]
            # In an open hand the thumb leaves the wrist early. The other knuckles run in a row.
            guesses = {}
            if len(lines)==5:
                bases = [line[0] for line in lines]
                thumb = min(bases,key=lambda j:dist(wrist,j))
                bases.remove(thumb)
                if dist(wrist,thumb)<.85*np.median([dist(wrist,j) for j in bases]):
                    index = min(bases,key=lambda j:dist(thumb,j))
                    guesses = dict(zip([thumb]+sorted(bases,key=lambda j:dist(index,j)),DIGITS))
            for line in lines:
                digit = next((f for f in DIGITS if any(f in names[j].lower().replace("little","pinky") for j in line)), None)
                digit = digit or guesses.get(line[0])
                if digit:
                    if digit == "middle": out[side+"_palm"] = line[0]
                    for k,i in enumerate(line[:4]): out[f"{side}_{digit}{k}"] = i
    return out


def measured(b):
    """Only the outside points of the two parts of a sole can touch the ground."""
    if not hasattr(b,"shoes"):
        from scipy.spatial import ConvexHull
        from .led import sizes
        def hull(points):
            if len(points)>4 and np.linalg.matrix_rank(points-points[0])==3: points = points[ConvexHull(points).vertices]
            return np.asarray(points,float).tobytes()
        shoes = []
        for k in ("_l","_r"):
            sole,heel,ball = b.soles[k],b.joints["foot"+k],b.joints["ball"+k]
            ahead = sole[:,1]<ball[1]
            shoes.append((hull(sole[~ahead]-heel), hull(sole[ahead]-ball),tuple(ball-heel)))
        b.shoes = sizes(b),tuple(shoes)
    return b.shoes


def base(shoe, foot, toes):
    def low(points, normal):
        v = np.frombuffer(points,float).reshape(-1,3)
        # Bound the temporary table even for a long take.
        return np.concatenate([(a @ v.T).min(1,initial=np.inf) for a in np.array_split(normal,1+len(normal)*len(v)//1000000)])
    heel, tip, across = shoe
    return np.minimum(low(heel,foot[:,2]),low(tip,toes[:,2])+foot[:,2] @ across)


class Take:
    def __init__(self, names, parents, fps, rest, points, turns):
        if not all(np.isfinite(x).all() for x in (rest,points,turns) if x is not None): raise ValueError("Give finite joint coordinates and rotations")
        ids = self.ids = anatomy(names, parents, rest)
        self.names, self.fps, self.seconds = names, fps, (len(points)-1)/fps
        p = {k:points[:,i].astype(float) for k,i in ids.items()}
        hip = (p["left_thigh"]+p["right_thigh"])/2
        stand = rest[ids["head"]]-(rest[ids["left_foot"]]+rest[ids["right_foot"]])/2
        axis = abs(stand).argmax()
        z = np.eye(3)[axis]*np.sign(stand[axis])
        x = p["left_thigh"]-p["right_thigh"]
        if length(np.cross(x[0],z)) < 1e-7: raise ValueError("Need two separate hips and a standing rest pose to find up and facing")
        basis = frame(z,x[0])
        # Lengths along the legs survive a crouch, a wide stance and unknown units.
        leg = np.median([length(p[s+"_thigh"]-p[s+"_shin"])+length(p[s+"_shin"]-p[s+"_foot"]) for s in SIDES])
        if leg < 1e-7: raise ValueError("Cannot measure legs from these joints")
        self.unit = 1/leg
        p = {k:(v-hip[0])@basis/leg for k,v in p.items()}
        hip = (hip-hip[0])@basis/leg
        def delta(key): return basis.T @ turns[:,ids[key]] @ basis
        def ray(a,b): return direction(p[b]-p[a])
        def directed(a,b,d,edge):
            if turns is None: return carried(ray(a,b),edge) @ frame(d,edge).T
            rest_way = basis.T @ (rest[ids[b]]-rest[ids[a]])
            if length(rest_way)<1e-7: return delta(a)
            return delta(a) @ align(d,rest_way)
        shoulders = (p["left_arm"]+p["right_arm"])/2
        spine = direction(p.get("neck",shoulders)-hip)
        torso = frame(spine,p["left_arm"]-p["right_arm"])
        across = (rest[ids["left_thigh"]]-rest[ids["right_thigh"]])@basis
        rest_frame = frame(UP,across)
        pelvis = delta("root") @ rest_frame if turns is not None and "root" in ids else frame(spine,x@basis)
        head = delta("head") @ rest_frame if turns is not None else frame(direction(p["head"]-shoulders),torso[:,:,0])
        if "crown" in p: head = frame(ray("head","crown"),head[:,:,0])
        neck = directed("neck","head",UP,[1,0,0]) if "neck" in p else head
        # A standing neck leans forward with the head level on it. Many files start from one that is straight up, and there the
        # whole lean would be a nod. What of it people have anyway is taken off, the rest is how that one holds the head.
        if "neck" in p:
            def lean(v, R): return np.degrees(np.arctan2(-dot(v,R[...,1]),dot(v,R[...,2])))
            had = lean(basis.T @ (rest[ids["head"]]-rest[ids["neck"]]), rest_frame)
            much = np.clip(np.median(lean(neck[:,:,2],torso)),0,NECK)-np.clip(had,0,NECK)
            nod = np.degrees(np.arctan2(head[:,2,1],head[:,2,2]))
            much = min(much,np.median(nod))
            if much>0: head = head @ Rotation.from_euler("x",-much,degrees=True).as_matrix()
        neck = frame(neck[:,:,2],torso[:,:,0])
        W = dict(pelvis=pelvis, low_back=torso, back=torso, chest=torso, neck=neck, head=head)
        self.curls = np.full((len(points),2,5),.28)
        self.digits = {}
        self.soles = []
        for index, side in enumerate(SIDES):
            a,e,w,m,u,k,f,t = (side+"_"+n for n in ("arm","forearm","hand","palm","thigh","shin","foot","toes"))
            W[side+"_collar"] = torso
            for first,middle,last,sign in ((a,e,w,-1),(u,k,f,1)):
                upper,lower = ray(first,middle),ray(middle,last)
                if turns is None:
                    bend = sign*np.cross(upper,lower)
                    bent = np.flatnonzero(length(bend)>.02)
                    i = bent[0] if len(bent) else 0
                    edge = bend[i] if len(bent) else torso[0,:,0]
                    W[first],W[middle] = carried(-upper,edge,i),carried(-lower,edge,i)
                else:
                    for start,end,way in ((first,middle,upper),(middle,last,lower)):
                        W[start] = directed(start,end,DOWN,[1,0,0])
                        # Translations and nonuniform scales can change the direction after the joint has turned.
                        if np.max(length(-W[start][:,:,2]-way))>1e-5: W[start] = frame(-way,W[start][:,:,0])
            W[w] = directed(w,m,DOWN,AHEAD) if m in p else W[e]
            if m in p and turns is not None:
                palm = basis.T @ (rest[ids[m]]-rest[ids[w]])
                W[w] = delta(w) @ frame(palm,rest_frame @ AHEAD) @ frame(DOWN,AHEAD).T
            finger = side+"_"
            if finger+"index0" in p and finger+"pinky0" in p and m in p:
                W[w] = frame(ray(w,m),p[finger+"index0"]-p[finger+"pinky0"]) @ frame(DOWN,AHEAD).T
            for d,digit in enumerate(DIGITS):
                keys = [finger+digit+str(j) for j in range(4)]
                ways = [ray(s,b) for s,b in zip(keys,keys[1:]) if b in p]
                if ways:
                    self.digits[index,digit] = ways
                    angle = sum(np.arccos(np.clip(dot(v,r),-1,1)) for v,r in zip([-W[w][:,:,2]]+ways,ways))
                    self.curls[:,index,d] = np.clip(angle/np.radians(68*len(ways)),0,1)
            if t in p:
                if turns is None:
                    way = ray(f,t)
                    pitch = np.median(way[:,2])
                    W[f] = carried(way,np.cross(UP,way[0])) @ frame(unit(AHEAD+UP*pitch),[1,0,0]).T
                else:
                    toe = basis.T @ (rest[ids[t]]-rest[ids[f]])
                    W[f] = delta(f) @ frame(UP,np.cross(UP,toe))
                W[t] = delta(t) @ rest_frame if turns is not None else W[f]
            else: W[f] = W[t] = delta(f) @ rest_frame if turns is not None else pelvis
            # The lower of heel and ball carries the shoe. Subtract its own floor, since markers lie above the sole.
            self.soles.append(np.minimum(p[f][:,2]-.08,p[t][:,2]) if t in p else p[f][:,2]-.08)
        self.soles = np.stack(self.soles,1)
        self.soles -= np.percentile(self.soles,1)
        self.W, self.p, self.hip = W,p,hip
        self.yaw = np.degrees(np.unwrap(np.arctan2(pelvis[:,1,0],pelvis[:,0,0])))
        self.contacts, self.plants = [], []
        for i,s in enumerate(SIDES):
            ankle = p[s+"_foot"]
            speed = length(np.diff(ankle,axis=0))*fps
            low = self.soles[:,i]<.065
            down = (speed<.22)&low[1:]&low[:-1]
            edges = np.flatnonzero(np.diff(np.r_[False,down,False])).reshape(-1,2)
            spans = []
            for a,b in edges:
                if spans and a-spans[-1][1]<.06*fps and length(ankle[a]-ankle[spans[-1][1]-1])<.022:
                    a = spans.pop()[0]
                spans.append((a,b+1))
            self.plants.append(spans)
            self.contacts.append([(a,b) for a,b in spans if b-a>=max(2,.045*fps)])
            # Some rest poses have splayed legs. A planted foot tells us where its sole really is.
            if down.sum()>.12*fps:
                for part in ("_foot","_toes"):
                    R = W[s+part]
                    normal = np.median(R[:-1,2][down],axis=0)
                    if normal[2]>.6: W[s+part] = R @ align(UP,normal)
        self.revision = object()

    def targets(self, sizes):
        key = self.revision,sizes
        return fits.get(key) or fits.put(key,self.fit(sizes))

    def fit(self, sizes):
        """Rebuild the legs first. Move the pelvis with the supporting shoe so the knees keep their recorded bend."""
        sizes, shoes = sizes if isinstance(sizes,tuple) else (sizes,None)
        # A bust can take the upper body of the phrase without having measured shoes.
        size = dict(hips=0., heel=0., ball=0.) | json.loads(sizes)
        L = size["thigh"]+size["shin"]
        feet, floors, anchors, weights = [], [], [], []
        for i,s in enumerate(SIDES):
            W = self.W
            foot = W["pelvis"][:,:,0]*(.5-i)*size["hips"]-W[s+"_thigh"][:,:,2]*size["thigh"]-W[s+"_shin"][:,:,2]*size["shin"]
            feet.append(foot)
            R = W[s+"_foot"]
            floor = np.minimum(apply(R,[0,size["heel"],-size["ankle"]])[:,2],apply(R,[0,-size["ball"],-size["ankle"]])[:,2])
            if shoes: floor = base(shoes[i],R,W[s+"_toes"])
            floors.append(foot[:,2]+floor)
            xy = self.hip[:,:2]*L+foot[:,:2]
            # A contact owns a single point for its whole span. Transfer the load on the approach and release.
            fix, weight = np.zeros_like(xy), np.zeros(len(xy))
            ramp = max(1,round(.09*self.fps))
            spans = self.plants[i]
            for k,(a,b) in enumerate(spans):
                lo = max(0,a-ramp,spans[k-1][1] if k else 0)
                hi = min(len(xy),b+ramp,spans[k+1][0] if k+1<len(spans) else len(xy))
                j = np.arange(lo,hi)
                w = 1-np.maximum(a-j,0)/(a-lo+1)-np.maximum(j-b+1,0)/(hi-b+1)
                w = w*w*(3-2*w)
                # Beyond contact release the last correction. Following a swinging ankle here kicks the hips.
                fix[j] += (xy[a:b].mean(0)-xy[np.clip(j,a,b-1)])*w[:,None]
                weight[j] += w
            anchors.append(fix/np.maximum(1,weight)[:,None])
            weights.append(np.minimum(1,weight))
        root = self.hip*L
        shift = sum(anchors)/np.maximum(1,sum(weights))[:,None]
        root[:,:2] += shift
        root[:,:2] -= root[0,:2]
        # In double support a single hip shift cannot hold both ankles. Swing the whole bent leg
        # toward the remaining error, keeping its length and the side of the knee.
        for i,foot in enumerate(feet):
            hip = self.W["pelvis"][:,:,0]*(.5-i)*size["hips"]
            leg = foot-hip
            more = anchors[i]-weights[i][:,None]*shift
            more *= np.clip((-leg[:,2:3]/L-.25)*3,0,1)
            more *= np.minimum(1,.04*L/np.maximum(length(more),1e-9))[:,None]
            leg[:,:2] += more
            z = np.sqrt(np.maximum(0,dot(foot-hip,foot-hip)-dot(leg[:,:2],leg[:,:2])))
            leg[:,2] = np.copysign(z,leg[:,2])
            floors[i] += hip[:,2]+leg[:,2]-foot[:,2]
            feet[i] = hip+leg
        floor = -np.minimum(*floors)
        # In flight neither shoe drives the hips. Carry the recorded rise between takeoff and landing.
        support = np.flatnonzero(self.soles.min(1)<=.025)
        if len(support):
            rise = np.interp(np.arange(len(root)),support,floor[support]-root[support,2])
            root[:,2] = np.maximum(floor,root[:,2]+rise)
        else: root[:,2] = floor+np.maximum(0,self.soles.min(1))*L
        return root, feet, root[:,2]-floor


takes, fits = ByteCache(256 << 20), ByteCache(64 << 20)


def load(item):
    from .once import hangs, hung, stamp, tracked
    path = Path(item["move"]).expanduser().resolve()
    side = hangs(stamp,path.with_suffix(".json")) if path.suffix.lower()==".npy" else None
    name = item.get("clip")
    key = str(path),name,hangs(stamp,path),side
    take = takes.get(key)
    if take and all(hangs(stamp,p)==old for p,old in take.revision[-1]): return take
    (raw,_), asked = tracked(recording.read,path,name)
    take = Take(*raw)
    buffers = tuple((str(args[0]),hung(v,fn,*args)) for (fn,args),v in asked.items() if fn is stamp)
    take.revision = *key,buffers
    return takes.put(key,take)


def revisions(actions):
    return tuple(load(q).revision for q in actions or () if recorded(q))


def revised(actions):
    """Keep the file revision with the actions wherever the pose is remembered."""
    rows = [actions] if isinstance(actions,dict) else actions
    if not rows or not any(map(recorded,rows)): return actions
    return [dict(q,_revision=load(q).revision) if recorded(q) else q for q in rows]


def duration(item):
    take = load(item)
    start, end, speed = item.get("from",0), item.get("to",take.seconds), item.get("speed",1)
    if not 0 <= start < end <= take.seconds+.0001 or not speed > 0 or not np.isfinite((end-start)/speed):
        raise ValueError(f"Choose from < to in 0–{take.seconds:.6f} seconds and positive speed")
    return (end-start)/speed


def recorded(item): return isinstance(item,dict) and str(item.get("move","")).lower().endswith(recording.KINDS)


def pose(item, sizes, u):
    """A phrase seen from its own heading. Take the short arc even across the end of a turn."""
    from .steps import spin
    take = load(item)
    start = item.get("from",0)*take.fps
    end = item.get("to",take.seconds)*take.fps
    x = min(len(take.hip)-1,start+float(np.clip(u,0,1))*(end-start))
    def at(a,t=x):
        i = min(int(t),len(a)-2)
        return a[i]+(t-i)*(a[i+1]-a[i])
    origin, yaw = at(take.yaw,start), at(take.yaw)
    F = spin(-UP*yaw)
    root, feet, air = take.targets(sizes)
    xy = spin(-UP*origin) @ (at(root)-at(root,start))
    i = min(int(x),len(root)-2)
    A,B = (np.stack([v[j] for v in take.W.values()]) for j in (i,i+1))
    R = Rotation.from_matrix(B @ A.transpose(0,2,1)).as_rotvec()
    W = dict(zip(take.W, F @ Rotation.from_rotvec(R*(x-i)).as_matrix() @ A))
    size = json.loads(sizes[0] if isinstance(sizes,tuple) else sizes)
    pelvis = UP*at(root)[2]
    points = dict(pelvis=pelvis)
    for j,s in enumerate(SIDES):
        a,b,w = (s+k for k in ("_arm","_forearm","_hand"))
        points[a] = pelvis+W["chest"] @ [(1-2*j)*size.get("collar",.18),0,sum(size.get(k,0) for k in ("low_back","back","chest"))-size.get("drop",0)]
        points[b] = points[a]-W[a][:,2]*size.get("arm",.3)
        points[w] = points[b]-W[b][:,2]*size.get("forearm",.26)
        points[s+"_foot"] = pelvis+F @ at(feet[j])
        thigh, shin = s+"_thigh",s+"_shin"
        leg = -W[thigh][:,2]*size["thigh"]-W[shin][:,2]*size["shin"]
        goal = points[s+"_foot"]-pelvis-W["pelvis"][:,0]*(.5-j)*size.get("hips",0.)
        if min(length(leg),length(goal))>1e-6:
            swing = align(leg,goal)
            W[thigh], W[shin] = swing @ W[thigh], swing @ W[shin]
    digits = {k:[F @ unit(at(v)) for v in ways] for k,ways in take.digits.items()}
    lift = at(air)
    return dict(recorded=True, source=(item,sizes,float(u),take.revision), at=points, turn=W, lift=lift, home=(xy[:2],yaw-origin), fingers=at(take.curls), digits=digits,
                twist=(0,0), eyes=(0,0), soon=(1,1), down=at(take.soles)<.055, sits=False, fixed=0)


def bones(b, M, T, much, q, origin, world, turn, keep, ground):
    """Sample the same blend, holds and local turns on either side of this instant."""
    from .led import lead
    item, sizes, u, revision = q["source"]
    long = duration(item)
    base = () if much==1 and not any(keep.values()) and not ground else (M.tobytes(),T.tobytes(),origin.tobytes(),world.tobytes(),ground)
    key = revision,sizes,json.dumps((item,turn,keep),sort_keys=True,default=str),much,base
    def at(t): return lead(b,M,T,much,pose(item,sizes,t/long),origin,world,turn,keep,ground)
    return key,u*long,at


def landings(item, sizes, long):
    take = load(item)
    start, end = item.get("from",0), item.get("to",take.seconds)
    root, feet, air = take.targets(sizes)
    from .steps import spin
    x = start*take.fps
    i = min(int(x),len(root)-2)
    F = spin(-UP*((1-x+i)*take.yaw[i]+(x-i)*take.yaw[i+1]))
    base = (1-x+i)*root[i]+(x-i)*root[i+1]
    for j, spans in enumerate(take.contacts):
        for a,b in spans:
            u = (a/take.fps-start)/(end-start)
            if 0 < u < 1: yield u*long, 1-2*j, 1., (F @ (root[a]-base+feet[j][a]))*[1,1,0]


def timeline(actions):
    """In a sequence a file's from and to belong to the source. Ordinary moves still name shot seconds."""
    from .doing import ROUND
    rows, end = [], 0.
    for item in actions:
        if isinstance(item,str): item = dict(move=item)
        if recorded(item):
            start = item.get("at",end)
            stop = start+duration(item)
        else:
            start = item.get("from",end)
            stop = item.get("to",start+ROUND.get(item["move"],(2.,))[0])
        if rows and rows[-1][0]<start<end and not (recorded(rows[-1][2]) or "to" in rows[-1][2]):
            end = start
            rows[-1] = rows[-1][0],end,rows[-1][2]
        if start<end or stop<=start: raise ValueError("Put moves in order, each after the one before it")
        if start>end: rows.append((end,start,dict(move="idle")))
        rows.append((start,stop,item))
        end = stop
    return rows


def use(path, clip=None):
    do = [dict(move=str(path))]
    if clip: do[0]["clip"] = clip
    return dict(json=dict(shape="person",person=dict(do=do),material="floor"), python=f"s.person(do={do!r})")


def bring(path):
    data = recording.read(path, inspect=True)
    if not data: return
    raw, clips = data
    take = Take(*raw)
    return dict(kind="motion", ready=True, seconds=take.seconds, fps=take.fps, joints=len(take.names),
                clips=[dict(clip=k,seconds=v) for k,v in clips.items()], use=use(path,next(iter(clips),None)))
