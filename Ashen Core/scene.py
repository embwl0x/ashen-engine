"""The Tide Harp. Start with an empty world and build a sculpture over water."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

from PIL import Image
from ashen_core import Camera, Material, Renderer, Scene, Sun, box, cylinder, render_sequence, save_png

# Try "#168e97" for enamel, or 9 for fewer reeds. Keep at least two.
ENAMEL = "#d4421b"
REEDS = 25
HERE = Path(__file__).resolve().parent


def build(t):
    # 1. A low light and a pool. The upper face of the water meets Z = 0.
    world = Scene(sun=Sun((-.85, -.46, .27), 4.0, (1, .71, .46)), ambient=.30,
                  horizon=(.56, .76, .84), zenith=(.07, .23, .37), fog=.016,
                  reflection_z=0, surface_time=t)
    water = Material("#094958", .18, .3, reflection=1)
    world.add(box(180, 180, .2), water, (0, 0, -.2), casts_shadow=False)

    # 2. Distant basalt and a stepped plinth. Meshes can be used many times.
    stone = Material("#173740", grain=.65)
    gold = Material("#ffc062", .24, .8)
    red = Material(ENAMEL, .35, .32)
    block = box()
    for row in range(2):
        for i in range(-36, 37):
            h = 1.8 + (1.4 + row) * (1 + math.sin(.33*i + row*3)) + .7*math.cos(i*1.5)
            world.add(block, stone, (i*1.6, 23+row*18, -.2),
                      scale=(1.58, 2, h), casts_shadow=False)
    for radius, z, height, finish in [(4, -.3, .55, stone), (3.7, .25, .07, gold),
                                       (3.65, .32, .26, stone)]:
        world.add(cylinder(radius, height, 96), finish, (0, 0, z))

    # 3. Brass axles hold the coloured vanes. A travelling wave turns them.
    if not 2 <= REEDS <= 25:
        raise ValueError("Choose between 2 and 25 reeds.")
    axle = cylinder(.04, 1, 16)
    for i in range(REEDS):
        u = i / (REEDS-1)
        x, y = 6.4*(u-.5), 1.25*math.sin(math.tau*u)
        h = 1.1 + 4.6*math.sin(math.pi*u)**2
        turn = 45 + 42*math.sin(math.tau*(u-t/4))
        world.add(axle, gold, (x, y, .58), scale=(1, 1, h+.5))
        world.add(block, red, (x, y, .94), (0, 0, turn), (.14, .22, h))
        world.add(block, gold, (x, y, .94+h), (0, 0, turn), (.14, .22, .09))

    # 4. The eye moves around the sculpture. The target stays still.
    return world, Camera.orbit((0, 0, 2.85), 15.4, -65-13*t, 1.5, 37)


def take(folder, film):
    out = (HERE / folder).resolve()
    if (HERE / "SOURCE.sha256").exists() or out.parent != HERE or out.suffix:
        raise ValueError("Run the working copy with a new folder name, e.g. Harp")
    out.mkdir(exist_ok=False)
    (out / "scene.py").write_bytes(Path(__file__).read_bytes())
    with Renderer() as r:
        save_png(out / "scene.png", r.render(*build(0)))
        info = dict(mode="scene", device=r.device, enamel=ENAMEL, reeds=REEDS)
        if film:
            paths = render_sequence(r, build, out / "motion", 96, fps=24)
            hashes = set()
            for path in paths:
                with Image.open(path) as image:
                    hashes.add(sha256(image.tobytes()).digest())
            if len(hashes) != 96:
                raise RuntimeError("Check for repeated frames.")
            info.update(distinct_frames=96, fps=24, start=0)
    (out / "checks.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info["device"]["GL_RENDERER"], out)
    subprocess.run([sys.executable, "-I", "-B", str(HERE / "gallery.py")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--film", action="store_true", help="Four seconds at 24 fps")
    args = parser.parse_args()
    try:
        take(args.folder, args.film)
    except FileExistsError:
        parser.exit(1, "Keep that take. Choose a new name.\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, str(exc) + "\n")
