"""Pack the MIT ICT-FaceKit. Run python mac/studio/make_head.py PATH_TO_ICT_FACEKIT."""
from pathlib import Path
import sys
import numpy as np


def points(path):
    with path.open() as f:
        return np.asarray([line.split()[1:4] for line in f if line.startswith("v ")],"f4")[:,[0,2,1]]*[1,-1,1]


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
    for p in sorted(folder.glob("*.obj")):
        if p==rest or p.stem.startswith("identity"): continue
        d = points(p)-b
        use = np.flatnonzero(abs(d).max(1)>.004)
        data[p.stem] = np.column_stack((use,np.rint(d[use]*4000))).astype("i2")
    np.savez_compressed(Path(__file__).with_name("head.npz"),**data)
