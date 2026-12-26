"""Pack the MIT ICT-FaceKit. Run python mac/studio/make_head.py PATH_TO_ICT_FACEKIT."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree


def points(path):
    with path.open() as f:
        return np.asarray([line.split()[1:4] for line in f if line.startswith("v ")],"f4")[:,[0,2,1]]*[1,-1,1]


def shade(p,t):
    # The fraction of the sky hidden by nearby skin stays with folds and cavities.
    a,b,c = t.T
    cross = np.cross(p[b]-p[a],p[c]-p[a])
    n = np.stack([np.bincount(t.ravel(),np.repeat(axis,3),len(p)) for axis in cross.T],1)
    area = np.linalg.norm(n,axis=1)
    n /= np.maximum(area[:,None],1e-8)
    r,i = cKDTree(p).query(p,96)
    d = (p[i]-p[:,None])/np.maximum(r[:,:,None],.001)
    view = np.maximum(0,np.einsum("ijk,ik->ij",d,n))*np.maximum(0,-np.einsum("ijk,ijk->ij",d,n[i]))
    dark = (view*area[i]/(6*np.pi*r*r+area[i]+.001)).sum(1)
    return np.clip(1-1.12*dark,.045,1).astype("f2")


if __name__=="__main__":
    folder = Path(sys.argv[1])/"FaceXModel"
    rest = folder/"generic_neutral_mesh.obj"
    b = points(rest)
    with rest.open() as f:
        faces = [[int(v.partition("/")[0])-1 for v in line.split()[1:]] for line in f if line.startswith("f ")]
    triangles = [t for f in faces for t in ([f[:3],[f[0],f[2],f[3]]] if len(f)==4 else [f])]
    # One byte per coordinate, with a separate step for each mode. Drop expression motion below .04 mm.
    modes = np.stack([points(p)-b for p in sorted(folder.glob("identity*.obj"))[:40]])
    step = abs(modes).max(1,keepdims=True)/127
    data = dict(base=b.astype("f4"),tri=np.asarray(triangles,"u2"),scale=step.astype("f4"),modes=np.rint(modes/step).astype("i1"))
    data["shade"] = shade(b[:11248],data["tri"][:22288])
    # The lash strips each have six rows. Keep them in order to grow individual hairs.
    q = np.array(faces[25304:]).reshape(12,5,18,4)
    steps = []
    for i,layer in enumerate(q.transpose(1,0,2,3)):
        other = q[:,i+1 if i<4 else 3].reshape(12,-1)
        same = (layer[:,:,:,None]==other[:,None,None,:]).any(3)
        for mask in ([~same,same] if not i else [same if i<4 else ~same]):
            v = np.array([np.unique(a[m]) for a,m in zip(layer,mask)])
            steps.append(np.take_along_axis(v,b[v,0].argsort(1),1))
    data["lashes"] = np.stack(steps,2).astype("u2")
    for p in sorted(folder.glob("*.obj")):
        if p==rest or p.stem.startswith("identity"): continue
        d = points(p)-b
        use = np.flatnonzero(abs(d).max(1)>.004)
        data[p.stem] = np.column_stack((use,np.rint(d[use]*4000))).astype("i2")
    np.savez_compressed(Path(__file__).with_name("head.npz"),**data)
