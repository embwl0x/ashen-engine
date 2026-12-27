"""Run python mac/studio/make_head.py ICT-FaceKit mpfb2 to pack the MIT and CC0 shapes."""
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


def growth(b,root):
    from scipy.interpolate import RBFInterpolator
    from scipy.sparse import csr_matrix
    import gzip
    base = points(root/"3dobjs/base.obj")
    def target(name):
        with gzip.open(root/"targets"/(name+".target.gz")) as f:
            rows = np.fromstring(f.read().decode(),sep=" ").reshape(-1,4)
        d = np.zeros_like(base)
        d[rows[:,0].astype(int)] = rows[:,[1,3,2]]*[1,-1,1]
        return d
    # The body weight targets stop at the neck. Carry the matching cheek and chin too.
    fat = [target("head/head-fat-"+k)+.55*sum(target(f"cheek/{s}-cheek-volume-{k}") for s in "lr")
           for k in ("decr","incr")]
    fat[1] += .45*target("neck/neck-double-incr")
    age = target("head/head-age-incr")
    rows = []
    for a in ("baby","child","young","old"):
        for s in ("female","male"):
            p = base+sum(target(f"macrodetails/{r}-{s}-{a}") for r in ("african","asian","caucasian"))/3
            # The rig sets stature. Remove the common change of scale about the eyes.
            eye = p[14598:14742].mean(0)
            scale = (2.17/(p[881,2]-p[5171,2]))**.82
            for muscle in ("min","average","max"):
                for i,w in enumerate(("min","average","max")):
                    d = target(f"macrodetails/universal-{s}-{a}-{muscle}muscle-{w}weight")
                    q = (p+d-eye)*scale+(fat[0],0,fat[1])[i]+age*(a=="old")
                    rows.append(q[:13380]*10-[0,6.98,0])
    rows = np.array(rows)
    rest = .28*rows[40]+.72*rows[49]
    # Warp the neutral scans together at the midline, eye corners, lip, ear and cheek.
    p = b-b[[21451,23021]].mean(0)-[0,8.55,0]
    def marks(q,i,j):
        return np.vstack((q[i],q[j],q[j]*[-1,1,1]))
    x = marks(p,[10527,10294,8315,978,4857,1147,0,5518,966],[3742,3721,6213,8441,7036,6865,3360,3924])
    y = marks(rest,[881,955,5243,136,5054,317,362,496,5171],[7821,7754,7167,7570,12359,12103,11710,7613])
    q = p+RBFInterpolator(x,y-x,smoothing=.3)(p)
    # Smooth nearest-surface residuals in the original volume so folded lips,
    # teeth and tongue move together and the cornea stays inside the lids.
    def field(a,b,k,r):
        d,i = cKDTree(a).query(b,k)
        w = np.exp((d[:,:1]**2-d*d)/(r*r))
        return csr_matrix(((w/w.sum(1,keepdims=True)).ravel(),i.ravel(),np.arange(len(b)+1)*k),shape=(len(b),len(a)))
    smooth = field(p[:11248],p,48,1.3)
    for _ in range(3):
        q += .58*(smooth@(field(rest,q[:11248],6,.42)@rest-q[:11248]))
    fit = field(rest,q,84,1.23)
    d = ((rows-rest)*np.clip((rest[:,2:3]+16)/6,0,1)).reshape(len(rows),-1)
    u = np.linalg.eigh(d@d.T)[1][:,-10:]
    v = (fit@(u.T@d).reshape(len(u.T),-1,3).transpose(1,0,2).reshape(len(rest),-1)).reshape(len(p),-1,3)
    v = (smooth@v[:11248].reshape(11248,-1)).reshape(v.shape)
    v *= np.clip((p[:,2:3]+16)/6,0,1)[:,:,None]
    step = abs(v).max((0,2))/127
    return dict(growth=np.rint(v/step[None,:,None]).transpose(1,0,2).astype("i1"),
                ages=(u*step).reshape(4,2,3,3,-1).astype("f4"))


def folds():
    """Where a face creases and which way, for the skin shader. A movement squeezes the skin, a lifetime of them leaves
    lines across the squeeze. Half a face, as the two halves of a doubled angle times how hard it is squeezed."""
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    from . import clay, head, human
    b,_,tris,moves = head.kit()
    p = b[:9409]-[0,0,human.EYES]
    way = clay.normals(b[:11248],tris[:22288])[:9409]
    seen = (p[:,1]<1)&(way[:,0]*p[:,0]+way[:,1]*p[:,1]>0)
    at = np.column_stack((np.arctan2(p[:,0],-p[:,1])*7.5,p[:,2]))[seen]     # round the head and up, in cm
    r = np.hypot(p[:,0],p[:,1])[:,None]
    side = np.column_stack((-p[:,1],p[:,0]))/r
    step = 19/256
    u,z = np.meshgrid(np.arange(-128,128)*step+step/2,7.5-np.arange(256)*step-step/2)
    total = np.zeros((2,256,256))
    for life in (dict(browInnerUp=1.1,browOuterUp=1.1),dict(browDown=.9,noseSneer=.4),dict(mouthSmile=1,cheekSquint=1,eyeSquint=.9),
                 dict(mouthPucker=.8,mouthPress=.3),dict(mouthFrown=.6)):
        d = sum(m[:9409]*v for k,v in life.items() for name,m in moves.items() if name.split("_")[0]==k)
        U,V = (gaussian_filter(griddata(at,q[seen],(u,z),fill_value=0),3) for q in ((d[:,:2]*side).sum(1),d[:,2]))
        across,up = np.gradient(U,step,axis=1),-np.gradient(V,step,axis=0)
        shear = np.gradient(V,step,axis=1)-np.gradient(U,step,axis=0)
        wide = np.hypot(across-up,shear)
        squeeze = np.clip((wide-across-up)/2-.05,0,.7)/np.maximum(wide,1e-6)
        total += -squeeze*np.array([across-up,shear])
    total[0] = (total[0]+total[0,:,::-1])/2
    total[1] = (total[1]-total[1,:,::-1])/2
    z,u = np.mgrid[:56,:28]
    from scipy.ndimage import map_coordinates
    table = [map_coordinates(gaussian_filter(t,1.6),[(z+.5)*256/56-.5,128+(u+.5)*128/28-.5],order=1) for t in total]
    packed = np.clip(np.rint(np.stack(table,-1)*127),-127,127).astype("i1").view("u2").ravel()
    rows = "\n".join("    "+",".join(map(str,packed[i:i+28]))+"," for i in range(0,len(packed),28))
    (Path(__file__).parents[1]/"metal/Folds.metal").write_text(
        "// Which way each place of a face is squeezed by what it does all its life, and how hard. make_head.py writes it.\n"
        "constant ushort FOLDS[56*28] = {\n"+rows+"\n};\n")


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
    data.update(growth(b,Path(sys.argv[2])))
    np.savez_compressed(Path(__file__).with_name("head.npz"),**data)
    folds()
