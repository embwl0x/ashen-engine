"""Small, trusted Python shot interface. Only the local CLI loads scripts."""
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from ashen_core import Camera, Mesh, Scene, Sun, triangles
from .scene import Surface
from .world import geometry, Sparks

CORE = Path(__file__).resolve().parents[1] / "metal/Core.metal"


@lru_cache(maxsize=24)
def primitive(shape, seed, count, tube):
    item = dict(shape=shape, seed=seed, tube=tube)
    if count is not None:
        item["count"] = count
    return geometry(item)


class Stage:
    def __init__(self, t, duration):
        self.t = t
        self.duration = duration
        self.u = t / duration
        self.scene = Scene(surface_time=t)
        self.meshes = {}
        self.camera((0, -6, 2))

    def camera(self, eye, target=(0, 0, 0), fov=45, near=.08, far=250):
        self.view = Camera.look_at(eye, target, fov, near, far)

    def orbit(self, radius, azimuth, elevation=15, target=(0, 0, 0), fov=45):
        self.view = Camera.orbit(target, radius, azimuth, elevation, fov)

    def light(self, direction=Sun.direction, power=2, color=Sun.color,
              ambient=.39, fog=.009, horizon=Scene.horizon, zenith=Scene.zenith,
              clouds=0, stars=0):
        s = self.scene
        s.sun = Sun(direction, power, color)
        s.ambient, s.fog, s.horizon, s.zenith = ambient, fog, horizon, zenith
        s.clouds, s.stars = clouds, stars

    def add(self, shape, color="#ffffff", pos=(0, 0, 0), scale=1, rot=(0, 0, 0),
            *, name=None, tag=0, emission=0, roughness=.55, metallic=0, grain=0,
            reflection=0, shadow=True, seed=0, count=None, tube=.035):
        key = name or f"item{len(self.meshes)}"
        if key in self.meshes:
            raise ValueError(f"Duplicate object name {key}")
        mesh = shape if isinstance(shape, Mesh) else primitive(shape, seed, count, tube)
        if isinstance(mesh, Sparks):
            mesh = mesh.at(self.t)
        mat = Surface(color, roughness, metallic, grain, reflection, emission, tag)
        self.meshes[key] = mesh
        instance = self.scene.add(mesh, mat, pos, rot, scale, shadow)
        if isinstance(shape, str):
            instance.studio_primitive = (shape, tube)
        return instance

    def mesh(self, vertices, faces, *args, **kwargs):
        return self.add(triangles(vertices, faces), *args, **kwargs)

    def person(self, pos=(0,0,0), *, color="#286776", heading=0, name=None,
               seed=0, shadow=True, tag=0, **settings):
        """Generate one articulated adult. Local forward is -Y, heading is degrees."""
        from .person import Person, rig
        from .schema import PERSON, SEED, validate
        settings = {k: v.item() if isinstance(v, np.generic) else v for k,v in settings.items()}
        for key in ("gaze", "left_wrist", "right_wrist", "left_fingers", "right_fingers",
                    "left_palm", "right_palm"):
            if isinstance(settings.get(key), (tuple, np.ndarray)):
                settings[key] = np.asarray(settings[key], float).tolist()
        validate(settings, PERSON, "person")
        validate(seed, SEED, "seed")
        holds = {}
        if settings.get("grasp"):
            from .schema import check_grasps
            from .grasp import targets
            from .sculpt import rotate
            props = {k:v for k,v in zip(self.meshes,self.scene.objects)
                     if not hasattr(v,"joints") and getattr(v,"studio_primitive",(None,))[0]!="sparks"}
            check_grasps(settings["grasp"],props,self.duration,"person")
            holds = targets(settings["grasp"],self.t,lambda k:(props[k].position,props[k].transform),
                            pos,rotate(z=heading),1)
        model = Person({"seed":seed}, color).build(self.t, settings, holds)
        return rig(self.add(model, color, pos, rot=(0,0,heading), name=name, shadow=shadow, tag=tag))

    def water(self, z=0, size=120, color="#072439", **kwargs):
        self.scene.reflection_z = z
        return self.add("box", color, (0, 0, z-.05), (size, size, .05),
                        reflection=1, shadow=False, **kwargs)


class Script:
    def __init__(self, path):
        if path == "-":
            filename = "<shot.py>"
            self.text = sys.stdin.buffer.read()
        else:
            file = Path(path).resolve(strict=True)
            if file.suffix != ".py":
                raise ValueError("Pass a trusted .py shot")
            filename = str(file)
            self.text = file.read_bytes()
        module = {"__file__": filename, "__name__": "__shot__"}
        with redirect_stdout(sys.stderr):
            exec(compile(self.text, filename, "exec"), module)
        self.build = module.get("build")
        self.score = module.get("score")
        self.soundtrack = module.get("SOUNDTRACK")
        if not callable(self.build):
            raise ValueError("Define build(s, t) in your shot")
        self.data = dict(duration=module.get("DURATION", 4), aspect=module.get("ASPECT", "wide"))
        if not 0 < self.data["duration"] <= 3600 or self.data["aspect"] not in ("wide", "square", "portrait"):
            raise ValueError("Use 0 < DURATION <= 3600 and wide, square or portrait ASPECT")
        shader = CORE.read_text()
        for name in ("COMMON", "SKY", "SURFACE", "POST"):
            body = module.get(name, "")
            if not body:
                continue
            if name != "COMMON":
                extra = "float tag = in.tag;" if name == "SURFACE" else ""
                if name == "POST":
                    extra = "float2 uv = (float2(xy)+.5f)/view.viewportAndFlags.xy;"
                body = "{ float t=view.zenithAndTime.w; " + extra + "\n" + body + "\n}"
            shader = shader.replace("// ASHEN_" + name, f'\n#line 1 "{name}"\n{body}\n#line 1 "Core.metal"')
        self.source = shader.encode()

    def frame(self, time):
        stage = Stage(time, self.data["duration"])
        with redirect_stdout(sys.stderr):
            self.build(stage, time)
        self.meshes = stage.meshes
        self.triangles = sum(len(m.positions)//3 for m in self.meshes.values())
        return stage.scene, stage.view
