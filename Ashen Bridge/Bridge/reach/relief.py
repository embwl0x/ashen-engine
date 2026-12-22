"""Build an original mountain arrangement from public-domain USGS 3DEP elevations.
The sampled ranges are rotated, re-scaled and separated by the fictional valley.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

def build_ranges(m,grid,dem):
    raw=Image.open(dem)
    elev=np.asarray(raw); _,_,_,west,north,_=raw.tag_v2[33922];sx,sy,_=raw.tag_v2[33550]
    def get(lat,lon):return map_coordinates(elev,[(north-lat)/sy-.5,(lon-west)/sx-.5],order=1,mode='nearest')
    xx=np.linspace(-1550,1550,901)
    # A westward view up the glacial cirques. The foremost foothills use a separate cut.
    for k in range(2):
        yy=np.linspace(228,725,155) if k==0 else np.linspace(561,1640,315)
        X,Y=np.meshgrid(xx,yy);t=(Y-yy[0])/(yy[-1]-yy[0])
        if k==0:
            lat=43.410+X*.00016+t*.015
            lon=-110.778-.206*t+.012*np.sin(X*.004)
            ht=get(lat,lon);z=(ht-1840)*.082-67
        else:
            lat=43.754+X*.000145+.013*np.sin(t*4.3)
            lon=-110.684-.300*t+.012*np.sin(X*.002+.5)
            ht=get(lat,lon);z=(ht-1950)*.143-40
        apron=np.clip(t*6.,0,1);z=-68+(z+68)*apron
        # Terrain casts long shadows into its own gullies, even beyond city shadow maps.
        dx=xx[1]-xx[0];dy=yy[1]-yy[0];occ=np.zeros_like(z)
        for step in [2,4,7,11,17,25,38,52,75]:
            distance=step*dx
            shift_y=round(distance*.31/.88/dy)
            blocker=np.roll(z,(shift_y,step),axis=(0,1))
            excess=blocker-z-distance*.38/.88
            occ=np.maximum(occ,np.clip(excess/4.5,0,1))
        color=np.array([.91,.97,1.])*(1.-.28*occ[:,:,None])
        grid(m,X,Y,z,12,color.reshape(-1,3))
