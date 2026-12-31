"""Depth, things and lines written beside a film."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

LINUX = Path(__file__).resolve().parents[1]

# A wall 4.5 m in front of the first view and 7.5 m in front of the second, a pane of clear glass before it,
# a ball, two copies of a block and a puff of smoke.
SCENE = {
    "version": "1", "duration": .5,
    "camera": {"eye": [0, -3, 1], "target": [0, 0, 1], "fov": 40},
    "views": {"back": {"eye": [0, -6, 1], "target": [0, 0, 1], "fov": 40, "roll": 10}},
    "cuts": [{"at": .25, "view": "back"}],
    "materials": {"paint": {"color": "#887766"}, "pane": {"color": "#aaccff", "transmission": 1}},
    "objects": {
        "wall": {"shape": "box", "material": "paint", "position": [0, 2, -10], "scale": [40, 1, 30]},
        "pane": {"shape": "box", "material": "pane", "position": [-.5, 0, .5], "scale": [.6, .02, .8]},
        "ball": {"shape": "sphere", "material": "paint", "position": [.6, 0, 1], "scale": [.3, .3, .3]},
        "block": {"shape": "box", "material": "paint", "position": [-.2, .5, .2], "scale": [.2, .2, .2],
                  "copies": {"count": 2, "step": [.5, 0, 0]}},
        "puff": {"shape": "smoke", "material": "paint", "position": [0, -1, 1]},
    },
}

FILM = """
import json, sys
from pathlib import Path
import gl
gl.install()
import test_passes
test_passes.film(json.loads(sys.argv[1]), Path(sys.argv[2]), fps=60, passes=["depth", "things"])
"""


def film(data, folder, **args):
    """Render into folder. Gives the pixels handed to the movie writer and the take's report."""
    from ashen_core.renderer import Renderer
    from studio import render
    from studio.opengl import OpenGLStudio
    from studio.scene import Shot
    kept = []

    def writer(path, draw, frames, fps, width, height, **_):
        kept.extend(np.array(draw(i/fps)()) for i in range(frames))
        Path(path).write_bytes(b"film")

    Path(folder).mkdir(parents=True, exist_ok=True)
    with patch.object(render, "TAKES", Path(folder)):
        result = render.take(Shot(data), "render", {"size": "160x90", "fps": 12, **args}, "test",
                             renderer_type=Renderer, writer=writer, resolve_settings=OpenGLStudio.resolve)
    return np.stack(kept), result


def files(result):
    folder = Path(result["passes"])
    return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def read(result):
    folder = Path(result["passes"])
    told = json.loads((folder/"passes.json").read_text())
    frames = {name: [np.array(Image.open(folder/name/f"{i:06}.png")) for i in range(told["frames"])] for name in told["passes"]}
    return told, frames


def wears(picture, colour):
    return (picture == [int(colour[i:i+2], 16) for i in (1, 3, 5)]).all(-1)


class Files(unittest.TestCase):
    def test_a_film_with_passes(self):
        from studio import passes
        with tempfile.TemporaryDirectory() as folder:
            plain, without = film(SCENE, Path(folder)/"plain")
            drawn, result = film(SCENE, Path(folder)/"passes", passes=["things", "lines", "depth"])
            np.testing.assert_array_equal(plain, drawn)                        # the movie is the same to the bit
            self.assertNotIn("passes", without)
            self.assertEqual(Path(result["passes"]).name, "film.passes")
            told, frames = read(result)
        self.assertEqual((told["size"], told["fps"], told["frames"]), ([160, 90], 12, 6))
        self.assertEqual([frame["view"] for frame in told["each"]], ["camera"]*3+["back"]*3)
        self.assertEqual([frame["roll"] for frame in told["each"]], [0]*3+[10]*3)
        self.assertEqual(told["each"][3]["eye"], [0, -6, 1])
        # one colour for the copies, none for smoke and the pane, the same from the name alone in any shot
        self.assertEqual(told["things"], {name: "#%02x%02x%02x" % passes.colour(name) for name in ("ball", "block", "wall")})
        self.assertEqual((told["clear"], told["moved"]), (["pane"], {}))
        self.assertEqual((told["depth_step_percent"], told["crease_degrees"]), (1, 40))
        for i, away in ((0, 4.5), (5, 7.5)):
            depth, things = frames["depth"][i], frames["things"][i]
            self.assertEqual(depth.dtype, np.uint16)
            wall = wears(things, told["things"]["wall"])
            metres = .1*(10000/.1)**((65535-depth[wall].astype(float))/65534)
            np.testing.assert_allclose(metres, away, rtol=1e-4)               # to the camera plane, so flat all over
            self.assertEqual(sum(wears(things, c).sum() for c in told["things"].values()), 160*90)
            self.assertTrue((depth > 0).all())
        self.assertTrue(wears(frames["things"][0], told["things"]["wall"])[45, 55])     # seen through the pane
        lines, things = frames["lines"][0], frames["things"][0]
        self.assertEqual((lines.dtype, set(np.unique(lines))), (np.uint8, {0, 255}))
        ball = wears(things, told["things"]["ball"])
        self.assertTrue(lines[ball & ~np.roll(ball, 1, 1)].all())              # outlined, on the nearer side
        self.assertFalse(lines[:20].any())                                     # none across the flat wall or at the pane

    def test_helpers_write_the_same_files(self):
        with tempfile.TemporaryDirectory() as folder:
            _, here = film(SCENE, Path(folder)/"here", fps=60, passes=["depth", "things"])
            subprocess.run([sys.executable, "-B", "-c", FILM, json.dumps(SCENE), str(Path(folder)/"crew")], check=True,
                           env={**os.environ, "ASHEN_CREW": "8,32",
                                "PYTHONPATH": os.pathsep.join([str(LINUX/"tests"), *filter(None, sys.path)])})
            (take,) = (Path(folder)/"crew").glob("*/receipt.json")
            self.assertGreater(json.loads(take.read_text())["machine"]["frame_helpers"], 0)
            self.assertEqual(files(here), files(dict(passes=take.parent/"film.passes")))

    def test_a_crowd_and_a_shot_with_its_own_hooks(self):
        data = {"version": "1", "duration": .1, "camera": {"eye": [0, -9, 2], "target": [0, 0, 1], "fov": 45},
                "materials": {"plain": {"color": "#888888"}}, "objects": {"crowd": {"shape": "crowd", "places": [[-1.5, 0, 0, 0], [0, 0, 0, 0], [1.5, 0, 0, 0]]}}}
        with tempfile.TemporaryDirectory() as folder:
            told, frames = read(film(data, folder, passes=["things"])[1])
        self.assertEqual(sorted(told["things"]), ["crowd.0", "crowd.1", "crowd.2"])
        for colour in told["things"].values():                                # each a person, hair and clothes in one colour
            self.assertGreater(wears(frames["things"][0], colour).sum(), 50)
        from studio import passes
        from studio.direct import Stage, shader
        from ashen_core.renderer import Renderer
        s = Stage(0, 1)
        s.add("box", "#888888", (0, 0, 0), (1, 1, 1), name="block")
        s.camera((0, -4, .5), (0, 0, .5), 40)
        with Renderer.passes(160, 90, source=shader({"GLSL_MATERIAL": "if (fragIn.position.x < 80.0) discard;"})) as guide:
            metres, things, names, *_ = guide.look(s.scene, s.view, lambda one: ("block", False), passes.HAIR)
        self.assertEqual(names, ["block"])
        self.assertFalse(things[:, :80].any() or metres[:, :80].any())
        self.assertTrue(things[45, 85] == 1 and abs(metres[45, 85]-3.5) < 1e-4)


class Words(unittest.TestCase):
    def test_depth_grey(self):
        from studio import passes
        grey = passes.grey(np.array([0, .01, .1, 1, 10000, 1e9]), .1, 10000)
        self.assertEqual(grey.tolist(), [0, 65535, 65535, round(65535-65534/5), 1, 1])

    def test_where_lines_are_drawn(self):
        from studio import passes
        row = lambda a: np.tile(np.asarray(a), (3, 1))
        flat = np.tile((0., -1, 0), (3, 8, 1))
        # a slope that goes on evenly, then a step, then another thing before nothing
        metres = row([1/(1/(4+k)) for k in (0, 0, 0, 0)]+[6, 6, 2, 0])
        things, hair = row([1, 1, 1, 1, 1, 1, 2, 0]), np.zeros((3, 8), bool)
        self.assertEqual(passes.lines(metres, things, flat, hair)[0].tolist(), [0, 0, 0, 255, 0, 0, 255, 0])
        hair[:, 4:6] = True                                                    # no line between hair and head
        self.assertEqual(passes.lines(metres, things, flat, hair)[0].tolist(), [0, 0, 0, 0, 0, 0, 255, 0])
        corner = flat.copy()
        corner[:, 2:] = (1, 0, 0)
        self.assertEqual(passes.lines(row([3.]*8), row([1]*8), corner, np.zeros((3, 8), bool))[0].tolist(), [0, 255, 0, 0, 0, 0, 0, 0])

    def test_names(self):
        from types import SimpleNamespace as Some
        from studio import passes
        shot = Some(data={"objects": {"pond": {"shape": "pool"}, "hero": {"shape": "sculpture"}}})
        of = lambda **one: passes.thing(Some(mesh=Some(), **one), shot, {"town": None})
        self.assertEqual(of(owner="hero", part="body"), ("hero", False))
        self.assertEqual(of(thing="dragon", called="dragon.body"), ("dragon", False))
        self.assertEqual(of(owner="floor", part="layer0", known_as="floor.layer0.1"), ("floor.layer0", False))
        self.assertEqual(of(owner="land", part="river"), ("land.river", True))
        self.assertEqual(of(owner="pond"), ("pond", True))
        self.assertEqual(of(owner="crowd", who=[4, 12], part="hair"), (["crowd.4", "crowd.12"], False))
        self.assertEqual(of(owner="town", who=[1]), ("town.person", False))
        self.assertEqual(of(owner="town", light=True), (None, False))

    def test_a_colour_taken_twice_moves_and_is_told(self):
        from studio import passes
        real = passes.colour
        with tempfile.TemporaryDirectory() as folder, patch.object(passes, "colour", lambda name, turn=0: (9, 9, 9) if not turn else real(name, turn)):
            out = passes.Folder(Path(folder)/"film.passes", dict(list=["things"]), (2, 1), 30)
            self.assertEqual(out.give(["b", "a"]), [real("b", 1), (9, 9, 9)])
            self.assertEqual(out.give(["b"]), [real("b", 1)])
            out.close()
            told = json.loads((out.path/"passes.json").read_text())
        self.assertEqual(told["moved"], {"b": {"same_as": "a", "would_be": "#090909"}})

    def test_asking(self):
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        from studio.scene import Shot
        backend = OpenGLStudio()
        args = {"size": "160x90", "fps": 12, "passes": ["depth", "things"], "dry_run": True}
        with tempfile.TemporaryDirectory() as folder, patch.object(render, "TAKES", Path(folder)):
            plan = backend.render(Shot(SCENE), "render", args, "test")["plan"]
            self.assertEqual(plan["passes"], dict(list=["depth", "things"], near=.1, far=10000, frames=6,
                                                  megabytes_at_most=round(160*90*5*6/1e6, 1)))
            for wrong in ({"passes": ["things"], "depth_range": [1, 2]}, {"depth_range": [1, 2], "passes": []}, {"depth_range": [2, 2]}):
                with self.assertRaisesRegex(Exception, "depth|passes|near and the far"):
                    backend.render(Shot(SCENE), "render", {**args, **wrong}, "test")
            with self.assertRaisesRegex(Exception, "OpenGL renderer on Linux"):  # without them, as on a Mac or with CUDA
                render.take(Shot(SCENE), "render", args, "test", renderer_type=object, writer=None,
                            resolve_settings=OpenGLStudio.resolve)
            self.assertEqual(list(Path(folder).iterdir()), [])
        argv = ["render", "start", "--passes", "depth,things", "--depth-range", ".5", "50"]
        said = agent.arguments(argv, backend=backend).parse_args(argv)
        self.assertEqual((said.passes, said.depth_range), (["depth", "things"], [.5, 50]))


if __name__ == "__main__":
    unittest.main()
