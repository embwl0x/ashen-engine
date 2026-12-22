"""Apple Metal CLI adapted from Ashen Core, copyright 2026 Nick, Apache-2.0."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from . import Camera, Renderer, Sun, render_sequence, save_png
from .examples import SCENES


def main(argv=None, *, renderer_type=Renderer):
    parser = argparse.ArgumentParser(prog="ashen")
    sub = parser.add_subparsers(dest="command",required=True)
    sub.add_parser("doctor",help="compile shaders, render a lit scene and verify shadow readback")
    for name in ("render","sequence"):
        cmd=sub.add_parser(name)
        cmd.add_argument("scene",choices=sorted(SCENES))
        cmd.add_argument("--width",type=int,default=1280)
        cmd.add_argument("--height",type=int,default=720)
        cmd.add_argument("--output",type=Path,required=True)
        cmd.add_argument("--view",choices=("main","alternate"),default="main")
        cmd.add_argument("--light",choices=("original","east"),default="original")
        if name=="render":
            cmd.add_argument("--time",type=float,default=0)
        else:
            cmd.add_argument("--frames",type=int,required=True)
            cmd.add_argument("--fps",type=float,default=24)
            cmd.add_argument("--start",type=int,default=0)
    args=parser.parse_args(argv)
    try:
        if args.command=="doctor":
            with renderer_type(144,96,512) as r:
                world,cam=SCENES["colonnade"]()
                rgb=r.render(world,cam)
                control=r.render(world,cam,shadows=False)
                changed=int(np.any(rgb!=control,axis=2).sum())
                passed=bool(np.ptp(rgb)>32 and changed>8)
                print(json.dumps(dict(device=r.device,width=144,height=96,shadow_changed_pixels=changed,passed=passed)))
                return 0 if passed else 1
        def frame(t):
            if not math.isfinite(t):
                raise ValueError("time must be finite")
            scene,camera=SCENES[args.scene](t)
            if args.light=="east":
                d=scene.sun.direction
                scene.sun=Sun((-d[0],d[1],d[2]),scene.sun.power,scene.sun.color)
            if args.view=="alternate":
                delta=np.asarray(camera.eye)-camera.target
                camera=Camera.orbit(camera.target,float(np.linalg.norm(delta)),26,24,camera.fov)
            return scene,camera
        with renderer_type(args.width,args.height) as renderer:
            if args.command=="render":
                scene,camera=frame(args.time)
                save_png(args.output,renderer.render(scene,camera))
            else:
                render_sequence(renderer,frame,args.output,args.frames,args.fps,args.start)
        return 0
    except (OSError,ValueError,RuntimeError) as exc:
        print(f"ashen {args.command}: {exc}",file=sys.stderr)
        return 1
