"""python -I mac/studio/make_matter.py FOLDER containing ambientCG 1K JPG maps."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matter import FILE,learn

keep = dict(bed="Rock022",split="Rock026",furrow="Bark014",smooth="Bark007",
            soil="Ground106",litter="Ground048",sand="Ground080",snow="Snow006",
            cast="Concrete036",fired="Rock029",grain="Wood049",oxide="Metal041C",
            weave="Fabric045",hide="Leather033C")
root = Path(sys.argv[1])
pieces,slopes = {},{}
for name in json.loads((root/"sources.json").read_text()):
    def read(channel,mode="L"):
        with Image.open(root/name/f"{name}_1K-JPG_{channel}.jpg") as pic:
            return np.asarray(pic.convert(mode).resize((256,256),Image.Resampling.LANCZOS),float)/255
    h = read("Displacement")
    # Calibrate the unknown depth scale against normal maps across the whole set.
    n = read("NormalGL","RGB")*2-1
    slopes[name] = np.std(n[:,:,:2])/max(.001,np.std(np.gradient(h))*256)
    if name in keep.values():
        pieces[name] = read("Color","RGB"),h,read("Roughness")
depth = np.median(list(slopes.values()))
data = {}
for key,name in keep.items():
    c,h,r = pieces[name]
    g,t = learn(c,(h-h.mean())*np.clip(slopes[name],.5*depth,2*depth),r)
    data[key],data[key+"_curve"] = g,t
np.savez_compressed(FILE,**data)
