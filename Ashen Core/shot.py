"""Meridian House. Edit this working copy. Give every take a new name."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
from ashen_core import Camera, Material, Renderer, Sun, render_sequence, ring, save_png
from ashen_core.examples import meridian

# Your controls. Only the lower view uses DROP and LENS.
DROP = 1.65                  # metres down
LENS = 1.0                   # try 0.74 to see less of the surroundings
# The portrait and the five-second film use these controls.
HOUR = "sunset"              # or "morning"
RIM = "#df6a3a"              # copper. Try "#214acb" for lapis
EYE = (0, -11.3, 3.5)
AIM = (0, 1, 5.2)
ANGLE = 38

HERE = Path(__file__).resolve().parent
TIME = 2.5


def portrait(time, hour, rim, glide=0):
    scene, _ = meridian(time)
    if hour == "sunset":
        scene.sun = Sun((.76, -.5, .24), 3.8, (1., .56, .25))
        scene.horizon, scene.zenith, scene.ambient = (.93, .57, .33), (.085, .17, .32), .21
    elif hour == "morning":
        scene.sun = Sun((-.86, -.32, .32), 3.4, (1., .86, .66))
        scene.horizon, scene.zenith, scene.ambient = (.90, .83, .79), (.08, .39, .71), .45
    else:
        raise ValueError('Choose "sunset" or "morning".')
    if rim:
        scene.add(ring(2.73, .070, segments=144, sides=16),
                  Material(rim, roughness=.22, metallic=.68),
                  position=(0, 1, 5.85), rotation=(90, 0, 0))
    x, y, z = EYE
    a, b, c = AIM
    return scene, Camera.look_at((x + 11.7*glide, y - 9.1*glide, z - .65*glide),
                                 (a, b + 2.35*glide, c - .3*glide), ANGLE + 7*glide)


def moving(time):
    # Ease to a stop on the last frame. Water keeps moving.
    u = min(1., max(0., time*24/119))
    return portrait(time, HOUR, RIM, (1-u)**2 * (1+.7*u))


def studies():
    world, camera = meridian(TIME)
    for name, height in [("arch-high", 5.2), ("arch-low", 2.72)]:
        yield name, (world, Camera.look_at((9.3, .54, height), (5.54, .72, 4.75), 49))
    yield "sun-west", (world, camera)
    x, y, z = world.sun.direction
    world.sun = Sun((-x, y, z), world.sun.power, world.sun.color)
    yield "sun-east", (world, camera)
    yield "bare", portrait(TIME, "sunset", None)
    yield "copper", portrait(TIME, "sunset", "#df6a3a")
    yield "lapis", portrait(TIME, "sunset", "#214acb")
    yield "morning", portrait(TIME, "morning", "#214acb")


def first():
    world, camera = meridian(TIME)
    yield "original", (world, camera)
    x, y, z = camera.eye
    lower = Camera.look_at((x, y, z-DROP), camera.target, camera.fov*LENS,
                           camera.near, camera.far)
    yield "lower", (world, lower)
    yield "portrait", portrait(TIME, HOUR, RIM)


def render(folder, mode):
    out = (HERE / folder).resolve()
    if (HERE / "SOURCE.sha256").exists() or out.parent != HERE or out.suffix:
        raise ValueError("Use the working copy and a new simple folder name, e.g. Take 2")
    out.mkdir(exist_ok=False)
    (out / "shot.py").write_bytes(Path(__file__).read_bytes())
    info = dict(mode=mode, time=TIME, lower_by=DROP, fov_scale=LENS, hour=HOUR, rim=RIM)
    with Renderer(1280, 720) as r:
        info["device"] = r.device
        if mode != "film":
            originals = {}
            for name, pair in studies() if mode == "studies" else first():
                rgb = r.render(*pair)
                if np.ptp(rgb) < 32:
                    raise RuntimeError("Low contrast. Check your framing and light.")
                path = out / (name + ".png")
                save_png(path, rgb)
                with Image.open(path) as saved:
                    if not np.array_equal(saved, rgb):
                        raise RuntimeError("Saved pixels differ.")
                if name in ("original", "lower"):
                    originals[name] = rgb
            if originals:
                changed = int(np.any(originals["original"] != originals["lower"], axis=2).sum())
                if changed < 100:
                    raise RuntimeError("No clear camera change. Check DROP and LENS.")
                info["changed_pixels"] = changed
    if mode != "studies":
        film = mode == "film"
        count, fps, start = (120, 24, 0) if film else (6, 12, 30)
        with Renderer(1280 if film else 640, 720 if film else 360) as r:
            if r.device != info["device"]:
                raise RuntimeError("Motion used a different device.")
            paths = render_sequence(r, moving if film else meridian, out / "motion",
                                    count=count, fps=fps, start=start)
        hashes = []
        for path in paths:
            with Image.open(path) as frame:
                hashes.append(sha256(frame.tobytes()).hexdigest())
        if len(set(hashes)) != count:
            raise RuntimeError("Repeated frames. Check the move and time.")
        info.update(distinct_frames=count, fps=fps, start=start)
    (out / "checks.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info["device"]["GL_RENDERER"], out)
    subprocess.run([sys.executable, "-I", "-B", str(HERE / "gallery.py")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--studies", action="store_true", help="Four pairs for the picture guide")
    group.add_argument("--film", action="store_true", help="120 portrait frames at 24 fps")
    args = parser.parse_args()
    try:
        render(args.folder, "film" if args.film else "studies" if args.studies else "take")
    except FileExistsError:
        parser.exit(1, "Keep that take. Give the next one an unused name.\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, str(exc) + "\n")
