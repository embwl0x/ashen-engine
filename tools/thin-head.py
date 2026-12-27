"""Rebuild `kept` and `faces` in mac/studio/head.npz: which of its own points a head keeps a few metres away.

Collapse the edge that changes the outline least, and pay more for one near the eyes, the nose and the mouth. Every
point of the full head remembers which kept point it went to, so that one can wear the mean of their colour and normals.
"""
import heapq
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).parents[1]/"mac"))
from studio import head, human

b,_,tris,_ = head.kit()
b = b.astype(float)
x,y,z = (b-[0,0,human.EYES]).T
a,front = abs(x),np.clip((-y-4)/2,0,1)
near = lambda u,v,r,s: front*np.exp(-((a-u)/r)**4-((z-v)/s)**4)
care = .004+.10*near(3.2,.3,1.9,1.5)+.07*near(0,-3.8,2.2,1.6)+.09*near(0,-7,3.2,1.5)+.012*near(0,-3,7,9)


def thin(lo,hi,want,care):
    t = tris[((tris>=lo)&(tris<hi)).all(1)]
    t = t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,2]!=t[:,0])]
    faces = {i:tuple(map(int,f)) for i,f in enumerate(t)}
    of = {}
    for i,f in faces.items():
        for v in f: of.setdefault(v,set()).add(i)
    Q = {v:np.zeros((4,4)) for v in of}
    mass = dict.fromkeys(of,0.)
    def cross(f): return np.cross(b[f[1]]-b[f[0]],b[f[2]]-b[f[0]])
    for f in faces.values():
        n = cross(f)
        s = np.linalg.norm(n)
        if s<1e-9: continue
        p = np.r_[n/s,-(n/s)@b[f[0]]]
        for v in f: Q[v] += s*np.outer(p,p); mass[v] += s/6
    edges = {}
    for f in faces.values():
        for i in range(3): edges.setdefault(tuple(sorted((f[i],f[i-2]))),[]).append(f)
    for (u,v),fs in edges.items():
        if len(fs)>1: continue
        n = np.cross(cross(fs[0]),b[u]-b[v])                         # hold a lid and a lip where they are
        n /= max(1e-9,np.linalg.norm(n))
        p = np.r_[n,-n@b[u]]
        for q in (u,v): Q[q] += 6*((b[u]-b[v])**2).sum()*np.outer(p,p)
    to,heap = {v:v for v in of},[]
    def ask(u,v):
        h = np.r_[b[v],1]
        d = ((b[u]-b[v])**2).sum()
        heapq.heappush(heap,((h@Q[u]@h+care[u]*d*mass[u]),u,v,mass[u]))
    def around(u): return {w for i in of[u] for w in faces[i]}-{u}
    for u in of:
        for v in around(u): ask(u,v)
    while len(of)>want and heap:
        cost,u,v,m = heapq.heappop(heap)
        if u not in of or v not in of or mass[u]!=m or v not in around(u): continue
        both = of[u]&of[v]
        if len(around(u)&around(v))!=len(both) or not both: continue
        move = of[u]-both
        bad = False
        for i in move:
            f = faces[i]
            g = tuple(v if w==u else w for w in f)
            c,d = cross(f),cross(g)
            if c@d<=.25*np.linalg.norm(c)*np.linalg.norm(d) or np.linalg.norm(d)<1e-7: bad = True; break
        if bad: continue
        for i in both:
            for w in faces[i]:
                if w!=u: of[w].discard(i)
            del faces[i]
        for i in move:
            faces[i] = tuple(v if w==u else w for w in faces[i])
            of[v].add(i)
        del of[u]
        to[u] = v
        Q[v] += Q[u]
        mass[v] += mass[u]
        for w in around(v): ask(v,w); ask(w,v)
    def end(v):
        while to[v]!=v: v = to[v]
        return v
    return [(v,end(v)) for v in to],list(faces.values())


# The skin, the dark behind lids and lips, and the clear front of each eye.
flat = np.full(len(b),.002)
home,faces = np.full(len(b),-1,"i2" if len(b)<32768 else "i4"),[]
for lo,hi,want,c in ((0,11248,1150,care),(11248,14062,90,flat),(21451,22221,58,.02+flat),(23021,23791,58,.02+flat)):
    pairs,f = thin(lo,hi,want,c)
    for u,v in pairs: home[u] = v
    faces += f
    print(lo,hi,len(f))
path = Path(head.__file__).with_suffix(".npz")
with np.load(path) as f: old = {k:f[k] for k in f.files}
old["kept"],old["faces"] = home,np.array(faces,home.dtype)
np.savez_compressed(path,**old)
