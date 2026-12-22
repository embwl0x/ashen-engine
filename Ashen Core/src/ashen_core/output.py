from pathlib import Path
import math
import os
import tempfile

import numpy as np
from PIL import Image


def save_png(path, rgb):
    dest = Path(path)
    if dest.suffix.lower() != ".png":
        raise ValueError("output must have a .png suffix")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("save_png requires H×W×3 uint8")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False,suffix=".tmp") as tmp:
        name = tmp.name
    try:
        Image.fromarray(rgb).save(name,format="PNG")
        os.replace(name,dest)
    finally:
        Path(name).unlink(missing_ok=True)


def render_sequence(renderer, frame_scene, directory, count, fps=24, start=0):
    if not isinstance(count,int) or count < 1 or not isinstance(start,int) or start < 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("count and fps must be positive and start a nonnegative integer")
    folder = Path(directory)
    folder.mkdir(parents=True,exist_ok=True)
    paths = [folder/f"frame_{i:06d}.png" for i in range(start,start+count)]
    if any(p.exists() for p in paths):
        raise FileExistsError("sequence overlaps existing frames; choose another directory or range")
    for i,path in enumerate(paths,start):
        scene,camera = frame_scene(i/fps)
        save_png(path,renderer.render(scene,camera))
    return paths
