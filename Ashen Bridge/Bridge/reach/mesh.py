"""World-space modelling primitives. Z is up; the camera travels north (+Y)."""
from contextlib import contextmanager
import math
import numpy as np

STONE, TRIM, SLATE, ROCK, EARTH, WOOD, GILT, VOID, LANCET, HOUSE, ARCADE, ROSE, ALPINE, PINE, WATER, FALL, PAVING, SNOW, LAMP, OCHRE = range(20)
TAU = math.tau
V = np.asarray
def norm(x):
    x = V(x, dtype=float)
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))

class Workshop:
    def __init__(self):
        self.parts = []
        self.matrix = np.eye(4)
    @contextmanager
    def place(self, x=0, y=0, z=0, angle=0, scale=1):
        c, s = math.cos(angle), math.sin(angle)
        m = np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,z],[0,0,0,1]],float)
        m[:3,:3] *= scale
        before = self.matrix
        self.matrix = before @ m
        try: yield
        finally: self.matrix = before
    def triangles(self, pts, faces, mat=STONE, tint=(1,1,1), uv=None, normals=None):
        pts, faces = V(pts, dtype=float), V(faces, dtype=int)
        p = pts[faces]
        if normals is None:
            n = norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))
            n = np.repeat(n[:,None,:],3,axis=1)
        else: n=V(normals)[faces]
        local = self.matrix[:3,:3]
        data = np.empty((len(faces),3,12), np.float32)
        data[:,:,:3] = p @ local.T + self.matrix[:3,3]
        data[:,:,3:6] = norm(n @ local.T)
        if uv is None: data[:,:,6:8] = 0
        else: data[:,:,6:8] = V(uv)[faces]
        data[:,:,8] = mat
        data[:,:,9:12] = V(tint)[faces] if np.ndim(tint)==2 else tint
        self.parts.append(data.reshape(-1,12))
    def quad(self,a,b,c,d,mat=STONE,tint=(1,1,1),uv=None):
        self.triangles([a,b,c,d],[[0,1,2],[0,2,3]],mat,tint,uv if uv is not None else [(0,0),(1,0),(1,1),(0,1)])
    def box(self,x,y,z,w,d,h,mat=STONE,tint=(1,1,1)):
        a,b=x-w/2,x+w/2; c,e=y-d/2,y+d/2
        p=[(a,c,z),(b,c,z),(b,e,z),(a,e,z),(a,c,z+h),(b,c,z+h),(b,e,z+h),(a,e,z+h)]
        self.triangles(p,[(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7),(4,5,6),(4,6,7),(0,3,2),(0,2,1)],mat,tint)
    def shaft(self,x,y,z,r1,r2,h,n=8,mat=STONE,tint=(1,1,1),phase=0):
        angles=phase+np.arange(n)*TAU/n
        ring=np.stack([np.cos(angles),np.sin(angles)],axis=1)
        v=np.vstack([np.column_stack([ring*r+[x,y],np.full(n,zz)]) for r,zz in [(r1,z),(r2,z+h)]])
        i=np.arange(n); j=(i+1)%n
        f=np.vstack([np.stack([i,j,j+n],1),np.stack([i,j+n,i+n],1),np.stack([np.full(n-2,n),i[1:-1]+n,i[2:]+n],1)])
        self.triangles(v,f,mat,tint)
    def bar(self,a,b,r,mat=TRIM,sides=5,tint=(1,1,1)):
        a,b=V(a),V(b); v=norm(b-a)
        p=norm(np.cross(v,[0,0,1] if abs(v[2])<.9 else [0,1,0])); q=np.cross(v,p)
        th=np.arange(sides)*TAU/sides
        ring=r*(np.cos(th)[:,None]*p+np.sin(th)[:,None]*q)
        i=np.arange(sides); j=(i+1)%sides
        self.triangles(np.vstack([a+ring,b+ring]),np.vstack([np.stack([i,j,j+sides],1),np.stack([i,j+sides,i+sides],1)]),mat,tint)
    def roof(self,x,y,z,w,d,h,hip=.15,tint=(1,1,1)):
        a,b=x-w/2,x+w/2; c,e=y-d/2,y+d/2
        p=[(a,c,z),(b,c,z),(b,e,z),(a,e,z),(a+w*hip,y,z+h),(b-w*hip,y,z+h)]
        self.triangles(p,[(0,1,5),(0,5,4),(1,2,5),(2,3,4),(2,4,5),(3,0,4)],SLATE,tint)
    def rectfront(self,x,y,z,w,h,mat,tint=(1,1,1)):
        self.quad((x-w/2,y,z),(x+w/2,y,z),(x+w/2,y,z+h),(x-w/2,y,z+h),mat,tint)
    def region(self):
        return np.concatenate(self.parts) if self.parts else np.empty((0,12),np.float32)
    def stamp(self, model, tint=(1,1,1)):
        b=model.copy(); rot=self.matrix[:3,:3]
        b[:,:3]=b[:,:3]@rot.T+self.matrix[:3,3]; b[:,3:6]=norm(b[:,3:6]@rot.T); b[:,9:12]*=tint
        self.parts.append(b)
