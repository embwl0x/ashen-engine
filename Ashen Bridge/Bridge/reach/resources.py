"""The complete list of file resources for Ashen Reach."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
ART = ('ashlar', 'cliff', 'facades', 'sky', 'slate', 'flagstones', 'foliage')
GLSL = ('screen.vert','sky.frag','world.vert','world.frag','volume.frag',
        'air.frag','embers.vert','embers.frag','post.frag')
DEM = 'terrain/USGS_1_n44w111.tif'


def inputs():
    names = [f'artwork/{a}.png' for a in ART]+[DEM]+['shaders/'+g for g in GLSL]
    paths = {n: ROOT/n for n in names}
    for n, p in paths.items():
        if not p.is_file() or not p.resolve().is_relative_to(ROOT):
            raise FileNotFoundError('Missing Reach resource '+n)
    return paths
