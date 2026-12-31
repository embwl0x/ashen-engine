"""The edge of shade on an imported figure follows its rounded normals, not its triangles."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def ball(folder, splits, radius=.5):
    """An OBJ of a ball made of 80 * 4**(splits - 1) triangles, with smooth normals."""
    t = (1 + 5 ** .5) / 2
    points = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
              (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    points = [np.array(p, float) / np.linalg.norm(p) for p in points]
    faces = [(0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),(1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
             (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),(4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1)]
    for _ in range(splits):
        made, out = {}, []
        def between(a, b):
            key = min(a, b), max(a, b)
            if key not in made:
                middle = points[a] + points[b]
                points.append(middle / np.linalg.norm(middle))
                made[key] = len(points) - 1
            return made[key]
        for a, b, c in faces:
            x, y, z = between(a, b), between(b, c), between(c, a)
            out += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        faces = out
    lines = ["v %f %f %f" % tuple(radius * p) for p in points] + ["vn %f %f %f" % tuple(p) for p in points]
    lines += ["f " + " ".join(f"{i + 1}//{i + 1}" for i in face) for face in faces]
    (folder / f"ball{splits}.obj").write_text("mtllib matte.mtl\nusemtl matte\n" + "\n".join(lines) + "\n")
    matte(folder)
    return folder / f"ball{splits}.obj"


def block(folder, name, half, welded):
    """An OBJ of a box, its corners with one averaged normal each, as some exporters leave them, or with those
    of its faces."""
    points = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    quads = [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    normals, faces = ([p / np.sqrt(3) for p in points] if welded else []), []
    for quad in quads:
        if not welded:
            normals.append(points[list(quad)].mean(0))
        for three in (quad[:3], (quad[0], *quad[2:])):
            faces.append(" ".join(f"{i + 1}//{i + 1 if welded else len(normals)}" for i in three))
    lines = ["v %f %f %f" % tuple(p * half) for p in points] + ["vn %f %f %f" % tuple(n) for n in normals]
    (folder / f"{name}.obj").write_text("mtllib matte.mtl\nusemtl matte\n" + "\n".join(lines + ["f " + f for f in faces]) + "\n")
    matte(folder)
    return folder / f"{name}.obj"


def matte(folder):
    (folder / "matte.mtl").write_text("newmtl matte\nKd .6 .45 .35\nPr .8\nPm 0\n")


class SmoothShade(unittest.TestCase):
    def setUp(self):
        from studio import models
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name, value in (("HOME", self.folder / "models"), ("_open", {})):
            stub = patch.object(models, name, value)
            stub.start()
            self.addCleanup(stub.stop)

    def picture(self, splits, sun):
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((0, -4, .5), (0, 0, .5), 16)                   # it stands on the floor
        stage.light(sun, power=2.4, color=(1, 1, 1), ambient=.2, fog=0)
        stage.model(str(ball(self.folder, splits)), (0, 0, 0))
        with Renderer(360, 360, 2048, 1, lighting="raster") as renderer:
            return renderer.render(stage.scene, stage.view).astype(float)

    def test_a_coarse_ball_is_shaded_as_a_fine_one(self):
        # Both have the same normals where they share a corner, and nothing stands between them and the sun.
        y, x = np.mgrid[:360, :360] - 179.5
        inside = x * x + y * y < (.8 * .5 / (4 * np.tan(np.radians(8))) * 360 / 2) ** 2
        for sun in ((1, -.4, .5), (1, .3, .2)):
            with self.subTest(sun=sun):
                off = np.abs(self.picture(1, sun) - self.picture(4, sun)).max(-1)[inside]
                self.assertLess((off > 24).mean(), .01)

    def test_a_box_with_averaged_normals_still_takes_a_shadow(self):
        # A thin floor whose eight corners have one normal each describes no rounded surface. Looked up from one,
        # the shadow of what stands above the floor would be lost. OBJ files stand with +Y up.
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((0, -.001, 4), (0, 0, 0), 40)
        stage.light((1, 0, 1), power=2.4, color=(1, 1, 1), ambient=.2, fog=0)
        stage.model(str(block(self.folder, "floor", np.array((1.2, .03, .8)), True)), (0, 0, 0))
        stage.model(str(block(self.folder, "box", .2, False)), (0, 0, .46))
        with Renderer(360, 360, 2048, 1, lighting="raster") as renderer:
            picture = renderer.render(stage.scene, stage.view).astype(float).mean(-1)
        dots = 360 / (2 * 4 * np.tan(np.radians(20)))                        # in a metre of the floor
        shaded, lit = (picture[170:190, int(180 + x * dots) - 8: int(180 + x * dots) + 8].mean() for x in (-.6, .6))
        self.assertLess(shaded, .5 * lit)                                  # the floor itself fades to .7 there


if __name__ == "__main__":
    unittest.main()
