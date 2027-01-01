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


QUADS = [(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]


def block(folder, name, half, normals):
    """An OBJ of a box. Its corners have the normals of its faces ("flat"), or one each, as some exporters leave
    them: the mean of the three faces ("by face"), of the triangles that meet there ("by triangle"), or of those
    triangles weighted by their size ("by area")."""
    points = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    triangles = [three for quad in QUADS for three in (quad[:3], (quad[0], *quad[2:]))]
    sides = [points[list(quad)].mean(0) for quad in QUADS]
    if normals == "flat":
        shared, faces = sides, [" ".join(f"{i + 1}//{k // 2 + 1}" for i in three) for k, three in enumerate(triangles)]
    else:
        sizes = [np.linalg.norm(np.cross(*(half * (points[[b, c]] - points[a])))) if normals == "by area" else 1
                 for a, b, c in triangles]
        meet = ([[side for side, quad in zip(sides, QUADS) if i in quad] for i in range(8)] if normals == "by face" else
                [[sides[k // 2] * sizes[k] for k, three in enumerate(triangles) if i in three] for i in range(8)])
        shared = [np.sum(m, 0) / np.linalg.norm(np.sum(m, 0)) for m in meet]
        faces = [" ".join(f"{i + 1}//{i + 1}" for i in three) for three in triangles]
    lines = ["v %f %f %f" % tuple(p * half) for p in points] + ["vn %f %f %f" % tuple(n) for n in shared]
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

    def shade_on_a_floor(self, normals, thick=.03, sun=(1, -.15, .9)):
        """The dots of a floor that two boxes above its middle keep the sun from. OBJ files stand with +Y up."""
        from ashen_core import Renderer
        from studio.direct import Stage
        pictures = []
        for cast in (True, False):
            stage = Stage(0, 1)
            stage.camera((0, -.001, 4), (0, 0, 0), 40)
            stage.light(sun, power=2.4, color=(1, 1, 1), ambient=.2, fog=0)
            stage.model(str(block(self.folder, "floor", np.array((1.2, thick, .8)), normals)), (0, 0, 0))
            for k, (x, y, gap) in enumerate(((.42, .2, .05), (.48, -.24, .4))):
                stage.model(str(block(self.folder, "box", .16, "flat")), (x, y, 2 * thick + gap), name=f"box{k}", shadow=cast)
            with Renderer(360, 360, 2048, 1, lighting="raster") as renderer:
                pictures.append(renderer.render(stage.scene, stage.view).astype(float).mean(-1))
        return pictures[0] < .8 * pictures[1]

    def test_a_box_with_averaged_normals_takes_the_same_shadows(self):
        # Its corners describe no rounded surface. Looked up from one, the shadows on it were lost or bent.
        flat = self.shade_on_a_floor("flat")
        if not flat.any():
            self.skipTest("this driver draws no shadow on an imported floor with hard edges either")
        self.assertGreater(flat.sum(), 2000)
        for normals in ("by face", "by triangle"):
            with self.subTest(normals=normals):
                self.assertLess((self.shade_on_a_floor(normals) != flat).sum(), .03 * flat.sum())

    def test_a_slab_with_normals_averaged_by_area_keeps_its_shadows(self):
        # Such normals say that a flat top bulges. It faces the sun, so its shadows are looked up where it lies.
        # Under a low sun those normals also shade part of the top, and a thrown shadow shows less there.
        for sun, may_lose in (((1, -.15, .9), .03), ((1, -.15, .3), .25)):
            flat = self.shade_on_a_floor("flat", .3, sun)
            if not flat.any():
                self.skipTest("this driver draws no shadow on an imported floor with hard edges either")
            with self.subTest(sun=sun):
                lost = flat & ~self.shade_on_a_floor("by area", .3, sun)
                self.assertLess(lost.sum(), may_lose * flat.sum())


if __name__ == "__main__":
    unittest.main()
