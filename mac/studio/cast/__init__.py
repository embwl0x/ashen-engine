"""Rest meshes shared by all moves of a sculpture."""
from functools import lru_cache
from copy import copy
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .. import clay, human, rig
from ..sculpt import Figure, rotate, norm
from .people import PEOPLE


def locks(p):
    """Keep the outline of the mass of strands. Individual ribbons vanish when clustered."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .. import cloth
    lo = p.min(0)-4
    grid = np.zeros(np.ceil(p.max(0)-lo+5).astype(int))
    np.add.at(grid,tuple((p-lo).round().astype(int).T),1)
    field = gaussian_filter(grid,.84)
    q,f = cloth.surface_nets(lambda x: 1.35-map_coordinates(field,(x-lo).T,order=1),lo,lo+grid.shape,1.2)
    t = cloth.triangles(f)
    return q,clay.normals(q,t),np.ones((len(q),6)),t.ravel()


def cluster(p,n,c,cell):
    """Keep one vertex per cell, on the surface, with the average normal. Never join different parts."""
    grid = p/cell+[0,.5,.5]
    if np.max(cell)>11.5:
        # Put a cell boundary through each shin and forearm. A limb inside one cell becomes a line.
        x,y,z = p.T
        legs = z<98
        arms = (np.abs(x)>18)&(z>60)&(z<140)
        axis = np.where(arms,np.interp(z,[80,107,135],[31,25,17]),8)
        grid[:,0] = np.where(arms|legs,np.sign(x)*(1+(np.abs(x)>axis)+arms*2),grid[:,0])
        grid[:,1] = (y-1)/16
        grid[:,2] = np.where(z>140,7+(z-140)/10,(z+16)/22.3)
    x,y,z = np.floor(grid).astype('i8').T
    _,first,k = np.unique((x*1000003+y)*1000003+z,return_index=True,return_inverse=True)
    a,b,d = k[c.reshape(-1,3)].T
    t = np.stack((a,b,d),1)[(a!=b)&(a!=d)&(b!=d)]
    # Front and back of a fold can land on the same three points.
    r,s,u = np.sort(t,axis=1).T
    t = t[np.unique((r*len(first)+s)*len(first)+u,return_index=True)[1]]
    used,order = np.unique(t.ravel(),return_inverse=True)
    many = np.bincount(k)[:,None]
    mean = lambda q: np.stack([np.bincount(k,w) for w in q.T],1)/many
    q = mean(p)
    dist = ((p-q[k])**2).sum(1)
    near = np.full(len(q),np.inf)
    np.minimum.at(near,k,dist)
    take = near[k]==dist
    first[k[take]] = np.flatnonzero(take)
    normals = norm(mean(n)[used])
    zero = ~normals.any(1)
    normals[zero] = n[first[used[zero]]]
    return first[used],normals,order.astype("u4")


DOTS = (3.86,8.1,17.)


def cells(p,dot):
    x,y,z = p.T
    face = (z>144)&(y<-3)&(np.abs(x)<8)
    hand = (np.abs(x)>17)&(z<126)
    return dot/np.where(face,4 if dot<4 else 1.6,np.where(hand,1.78 if dot<4 else 1.3,1))[:,None]


@lru_cache(maxsize=24)
def rest(i):
    with np.load(Path(__file__).with_name(f"{i}.npz")) as file:
        return [(file[f"v{k}"],file[f"t{k}"].astype("u4")) for k in range(3)]


@lru_cache(maxsize=96)
def loop(i,move):
    """The sculptor's step, with only the joints needed at street distance."""
    _,age,b,_,_,_,cut,extras = PEOPLE[i]
    m = human.settled(dict(male=i%2,shoulders=.9+.1*(i%2)+.4*(b-1)))
    bones = {k:q for k,q in human.bones(m).items() if q["as"] not in ("finger","lid")}
    body = rig.skeleton(bones,.01,0,human.stance(m),human.palms(m))
    mover = body.mover
    walk = move in ("walk","run")
    if move=="walk":
        mover.pace *= .79 if age>60 else .91+.045*(i%5)
        mover.gait = copy(mover.gait)
        mover.gait.lift *= .65 if age>60 else 1+i%4*.55
    period = dict(walk=mover.round,run=mover.quick_round,wave=4*np.pi/7.5,cheer=4*np.pi/7.5,
                  dance=1,clap=.64,talk=2.8).get(move,4.1)
    step = period*(mover.pace if move=="walk" else mover.dash if move=="run" else 0)
    act = move if move in mover.able else "idle"
    at = lambda k: body.start[body.named[k]]
    pick = [0,2,at("head"),*(at(side+k)+j for side in ("left_","right_") for k,n in (("arm",3),("leg",4)) for j in range(n)),0,at("head")]
    keys = 24 if walk else 12
    frames = []
    for u in np.arange(keys)/keys:
        a = 2*np.pi*u
        s,c = np.sin(a),np.cos(a)
        shift = {"body":{"move":[2.3*s,0,0]}} if move in ("talk","idle") else None
        pose,go,_ = body.turned(period*u,act,shift,0,None)
        go[1] += step*u
        if walk:
            pose["body.1"] = pose["body.1"] @ rotate(7 if age>60 else 1)
            pose["head"] = pose["head"] @ rotate(20 if "phone" in extras else -4 if age>60 else 0,0,3*s)
        elif act=="idle":
            pose["head"] = rotate(6*np.sin(2*a),2*c,5*s if move=="talk" else 19*s)
            pose["body.1"] = rotate(1.8*c,3*s,4*c)
            if move=="sit":
                go += [0,-.02,-.42]
                for side in ("left_leg","right_leg"):
                    pose[side],pose[side+".1"],pose[side+".2"] = rotate(-89),rotate(91),rotate(-2)
        for sign,arm in ((1,"left_arm"),(-1,"right_arm")):
            aim = None
            if move=="clap": aim = [(sign*.38,.52,-.8),(-sign*.75,1,.4),(-sign*(.67+.48*c),.7,.8)]
            elif move=="talk" and sign>0: aim = [(.25,.23,-.9),(-.2+.24*c,1,.12+.55*s),(-.35,1,.34+.52*s)]
            elif act=="idle" or walk:
                if "pockets" in extras: aim = [(sign*.28,-.35,-1),(-sign*.32,.64,-1),(-sign*.16,.12,-1)]
                elif "phone" in extras and sign>0: aim = [(.19,.48,-1),(-.52,.85,.7),(-.28,.48,1)]
                elif "bag" in extras and sign>0: aim = [(.22,.08*s,-1),(.02,.13,-1),(0,0,-1)]
                elif move=="sit": aim = [(sign*.3,.34,-1),(-sign*.36,1,-.2),(0,1,-.3)]
                else: pose[arm] = pose[arm] @ rotate(sign*(i%5-2)*3*np.cos(a+.75) if walk else 3*s,sign*((-4 if cut in ("skirt","coat","dress") else 1)-(b-1)*15))
            if aim: pose.update(mover.reach(arm,aim,1))
        R,T = body.turns(pose)
        R,T = R[pick],T[pick]+go
        for j,z in ((17,.91),(18,1.53)):
            shift = R[j] @ rotate((5 if j==17 else 7)*np.sin(a-.7)*(1 if walk else .25),2*c)
            T[j] += (R[j]-shift)[:,2]*z
            R[j] = shift
        frames.append(np.concatenate((R,T[:,:,None]),2))
    transforms = np.asarray(frames,"f4").transpose(1,3,0,2).reshape(-1,keys*3)
    levels = []
    for v,t in rest(i):
        # Two weighted homogeneous points per vertex. Normals receive no translation.
        pos = np.column_stack((v[:,:3],np.ones(len(v),"f4")))
        normal = np.column_stack((v[:,3:6],np.zeros(len(v),"f4")))
        w = np.stack((1-v[:,11],v[:,11]),1)
        col = v[:,9:11,None].astype(int)*4+np.arange(4)
        values = np.stack((pos,normal))[:,:,None]*w[None,:,:,None]
        skin = csr_matrix((values.ravel(),np.tile(col.ravel(),2),np.arange(2*len(v)+1)*8),shape=(2*len(v),len(transforms)))
        p,n = (skin @ transforms).reshape(2,len(v),keys,3).transpose(0,2,1,3).copy()
        if move=="walk": p[:,:,2] = np.maximum(0,p[:,:,2])
        surface = np.zeros((len(v),6),"f4")
        surface[:,:3],surface[:,5] = v[:,6:9],v[:,12]
        surface[:,3:5] = (v[:,[0,2]]+v[:,1,None]*[.37,-.57])*700
        levels.append([Figure(x,y,surface,t) for x,y in zip(p,n)])
    return levels,period,step
