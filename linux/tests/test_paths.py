"""Ray tracing: what it adds to the picture, and what it must leave as it is.

The classes on Traced need SlangPy, a Vulkan loader and ray queries, and are skipped without them. No test
fetches anything: draw one shot with --lighting paths first. A software Vulkan such as lavapipe will do."""
import copy
import io
import json
import os
import subprocess
import tempfile
import unittest
import warnings
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

SIZE = 192, 128


def setUpModule():
    """Sculptures made for these tests stay out of what the user keeps."""
    from studio import clay
    kept = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(kept.cleanup)
    change = mock.patch.object(clay, "KEPT", Path(kept.name))
    change.start()
    unittest.addModuleCleanup(change.stop)


def stage(camera=((0, -3, 1.4), (0, 0, .3), 40), **light):
    from studio.direct import Stage
    made = Stage(0, 1)
    made.camera(*camera)
    way = light.pop("way", (-.5, -.4, .75))
    made.light(way, **dict(dict(power=1, ambient=.5, fog=0, horizon=(.55, .6, .7), zenith=(.2, .33, .6)), **light))
    return made


def ball_on_floor(glass=False, **light):
    made = stage(**light)
    made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
    made.add("sphere", "#808080", (0, 0, .5), .5, roughness=.6)
    if glass:
        made.add("sphere", "#ffffff", (.8, -.5, .3), .3, roughness=.05, transmission=1)
    return made


def limb(a, b, r):
    return {"add": "limb", "path": [[*a, r], [*b, r]]}


# A small sculpture that has what paths light: skin, cloth and eyes. Its places are in centimetres.
SCULPTED = {"parts": {
    "skin": {"look": "skin", "color": "#c98f72", "neck": limb((0, 0, 128), (0, 0, 146), 5), "head": limb((0, 0, 150), (0, 0, 160), 9)},
    "shirt": {"look": "cloth", "color": "#a34a3c", "body": limb((0, 0, 70), (0, 0, 124), 17)},
    "eyes": {"eye": [3.2, -8.4, 156], "size": 1.4, "mirror": True}}}
SKIN, EYE, CLOTH, MOUTH = 2, 3, 4, 5        # kinds of a surface as paths.slang is given them


def person_on_floor(person=True, glass=False, sculpted=True, camera=((0, -1.9, 1.5), (0, 0, 1.3), 35), **pose):
    """Somebody close to the camera, with the sun from the front: a sculpture, or one that Stage.person dresses."""
    made = stage(camera)
    made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
    if person:
        if sculpted:
            made.sculpt(SCULPTED, (0, 0, 0))
        else:
            made.person((0, 0, 0), **pose)
    if glass:
        made.add("sphere", "#ffffff", (.6, -.3, 1.2), .2, roughness=.05, transmission=1)
    return made


CLOSE = dict(size=(320, 180))


def bust(**light):
    """The engine's own sculpted person from close by, with lips of a wide smile that show the teeth."""
    from studio import sculpture
    person = sculpture.PERSON
    made = stage(((-.1, -.75, 1.55), (-.1, 0, 1.52), 22))
    made.light(**dict(dict(horizon=(.55, .6, .7), zenith=(.2, .33, .6), fog=0), **light))
    made.sculpt({"measures": {**person["measures"], "smile": 1.0, "open": .7},
                 "parts": {name: person["parts"][name] for name in ("skin", "eyes")}}, (0, 0, 0))
    return made


def panel(toward, size, colour, power):
    return {"toward": [round(float(v), 4) for v in np.divide(toward, np.linalg.norm(toward))], "size": size,
            "color": colour, "power": power}


# The soft boxes of a portrait: a dim room, two lamps' worth by the camera and a strip on either side.
STUDIO = dict(direction=(-.18, -.62, .76), power=.9, color=(1, .98, .95), ambient=1.2, softness=20,
              horizon=(.74, .74, .76), zenith=(.8, .8, .82), panels=[
                  panel((0, -1, 0), [360, 180], "#8a8a8e", .6), panel((-.12, -1, .17), [18, 13], "#fffaf2", 70),
                  panel((-.06, -1, .13), [7, 8], "#ffffff", 105), panel((-.95, -.3, 0), [14, 80], "#f4f8ff", 4),
                  panel((.95, -.3, 0), [14, 80], "#f4f8ff", 4)])


def beside_high(made, size=(480, 270)):
    """How light every dot is, as High draws it and with paths, and the kind of surface paths were given there."""
    from ashen_core import Renderer
    shown = []
    for lighting, paths in (("reflections", 0), ("raster", 64)):
        with Renderer(*size, 1024, 1, lighting=lighting, paths=paths, subframes=4, bloom=0, detail=0,
                      exposure=0) as renderer:
            picture = renderer.render(made.scene, made.view)[..., :3] / 255
            if paths:
                kinds = renderer._along.figures.textures[1].read()
        shown.append(picture ** 2.2 @ (.2126, .7152, .0722))
    return *shown, np.rint(np.frombuffer(kinds, "f4").reshape(*size[::-1], 4)[::-1, :, 3])


# A low sun from the side, which leaves the eye beyond the nose in its shade.
SIDE = dict(direction=(-.75, -.6, .28), power=2.4, color=(1, .88, .7), ambient=.45, softness=.6)
SOFT = dict(direction=(-.2, -.75, .62), power=1.6, color=(1, .96, .92), ambient=.7, softness=4)
EYES = dict(left=(-.1185, -.106, 1.5452), right=(-.0565, -.10, 1.548))


def eye_close_up(light, side="right"):
    """One eye of the engine's own sculpture from close by, over a floor."""
    from studio import sculpture
    from studio.later import finish
    person, eye = sculpture.PERSON, EYES[side]
    made = stage(((eye[0], eye[1] - .46, eye[2]), eye, 4.5))
    made.light(**dict(dict(horizon=(.55, .6, .7), zenith=(.2, .33, .6), fog=0), **light))
    made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
    made.sculpt({"measures": person["measures"],
                 "parts": {name: person["parts"][name] for name in ("skin", "eyes", "lashes", "brows")}}, (0, 0, 0))
    finish(made.scene.objects, made.meshes)                       # as a shot does: the lids are measured on the mesh
    return made


def grown(mask, by):
    for axis in (0, 1):
        mask = np.any([np.roll(mask, step, axis) for step in range(-by, by + 1)], axis=0)
    return mask


# A shot that a ball which rays pass by comes into half way through, and one that rays can follow to its end.
BALL = """DURATION = 1
def build(s, t):
    s.light((-.5, -.4, .75), 2.5, horizon=(.55, .6, .7), zenith=(.2, .33, .6))
    s.camera((0, -3, 1.4), (0, 0, .5), 45)
    s.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
    s.add("sphere", "#808080", (-.3, 0, .5), .4, roughness=.6)
"""
CROWD = BALL + """    if t > .5:
        s.add("sphere", "#808080", (.9, 0, .3), .3, traced=False)
"""


def scripted(folder, name, text):
    from studio.reel import Home
    (folder/f"{name}.py").write_text(text)
    home = Home()
    with home:
        return home.run(str(folder/f"{name}.py"))


def rendered(made, paths=0, size=SIZE, **look):
    """The picture, what the device says, and the share of the sun each dot saw, top row first, if rays found it."""
    from ashen_core import Renderer
    look = dict(dict(lighting="raster", subframes=4, bloom=0, detail=0, exposure=0), **look)
    with Renderer(*size, 1024, 1, paths=paths, **look) as renderer:
        image = renderer.render(made.scene, made.view).astype(int)[..., :3]
        seen = None
        if renderer._along and renderer._along.picture:
            seen = np.frombuffer(renderer._along.picture.read(), "f4").reshape(size[::-1])[::-1].copy()
        return image, dict(renderer.device), seen


def surfaces(made):
    """Which kind of surface every dot of the last subframe was given to paths.slang as, and the light it found."""
    from ashen_core import Renderer
    with Renderer(*CLOSE["size"], 1024, 1, lighting="raster", subframes=4, bloom=0, paths=16) as renderer:
        renderer.render(made.scene, made.view)
        figures = renderer._along.figures
        kinds = np.rint(np.frombuffer(figures.textures[1].read(), "f4").reshape(-1, 4)[:, 3])
        light = np.frombuffer(figures.image.read(), "f4").reshape(-1, 4)[:, :3].copy()
    return kinds, light


class WithoutRays(unittest.TestCase):
    """What must hold on any machine, with or without ray tracing."""

    def test_the_count_of_paths_is_checked(self):
        from ashen_core import Renderer
        for paths in (1, 16385, 2.5, -4):
            with self.subTest(paths=paths), self.assertRaisesRegex(ValueError, "paths"):
                Renderer(16, 16, paths=paths)

    def test_the_shutter_stands_in_the_middle_of_each_share_of_paths(self):
        from ashen_core.renderer import _path_range, shutter_moment
        shares = [_path_range(10, 4, i) for i in range(4)]
        self.assertEqual(shares, [(3, 0), (3, 3), (2, 6), (2, 8)])
        self.assertAlmostEqual(shutter_moment(10, 4, 0), .15)
        self.assertAlmostEqual(shutter_moment(10, 4, 3), .9)
        self.assertAlmostEqual(shutter_moment(0, 4, 1), .375)

    def test_lighting_paths_keeps_the_quality_to_fall_back_on(self):
        from studio.quality import resolve
        from studio.schema import Problem
        plan, settings = resolve(dict(quality="high", lighting="paths"), "preview", "draft", 320, 180, 1, 24)
        self.assertEqual((plan["lighting"], settings["lighting"], settings["paths"], settings["samples"]),
                         ("paths", "gi", 128, 1))
        self.assertEqual(settings["subframes"], 12)
        plan, settings = resolve(dict(lighting="paths", paths=3), "preview", "draft", 320, 180, 1, 24)
        self.assertEqual((settings["lighting"], settings["subframes"]), ("raster", 3))
        for wrong in (dict(paths=64), dict(lighting="paths", paths=1), dict(lighting="paths", samples=4)):
            with self.subTest(wrong=wrong), self.assertRaises(Problem):
                resolve(wrong, "preview", "draft", 320, 180, 1, 24)

    def test_without_slangpy_the_renderer_says_why_and_draws_as_before(self):
        import ashen_core.paths
        before, _, _ = rendered(ball_on_floor())
        with mock.patch.object(ashen_core.paths, "_device", None), \
             mock.patch.object(ashen_core.paths, "_slangpy", side_effect=RuntimeError("SlangPy is not installed")), \
             self.assertWarnsRegex(UserWarning, "SlangPy is not installed"):
            after, device, _ = rendered(ball_on_floor(), 16)
        self.assertIn("SlangPy", device["paths"])
        np.testing.assert_array_equal(before, after)

    def test_without_rays_nothing_of_them_is_loaded(self):
        import ashen_core.paths
        with mock.patch.object(ashen_core.paths, "_slangpy", side_effect=AssertionError("loaded unasked")):
            _, device, _ = rendered(ball_on_floor())
        self.assertNotIn("paths", device)

    def test_a_shot_is_asked_about_all_of_its_moments(self):
        from ashen_core import Renderer
        there = ball_on_floor()
        there.add("sphere", "#808080", (.9, 0, .3), .3, traced=False)
        plain = ball_on_floor().scene
        self.assertIsNone(Renderer.shot_reason([(0, plain), (1, plain)]))
        time, why = Renderer.shot_reason([(0, plain), (.5, there.scene), (1, there.scene)])
        self.assertEqual(time, .5)
        self.assertIn("crowds", why)

    def test_a_shot_that_rays_cannot_finish_is_planned_as_without_them(self):
        from ashen_core import Renderer
        from studio import render
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(Renderer, "no_rays", return_value=None):
            folder = Path(folder).resolve()
            def planned(name, text, **args):
                shot = scripted(folder, name, text)
                return render.planned(shot, "preview", dict(size="draft", **args), "draft", (640, 360), 1, 60)
            plain = planned("plain", CROWD)
            with redirect_stderr(io.StringIO()) as said:
                walk = planned("walk", CROWD, lighting="paths", paths=16, at=.1)
            self.assertEqual(said.getvalue().count("Ray tracing is not used"), 1)
            self.assertIn("first at 0.517 s", said.getvalue())
            self.assertTrue(walk[0].pop("rays").startswith("not used: crowds"))
            self.assertEqual(walk, plain)                       # the settings of its quality, subframes included
            self.assertEqual(planned("ball", BALL, lighting="paths")[0]["lighting"], "paths")
            with mock.patch.object(Renderer, "no_rays", return_value="no Vulkan here"), redirect_stderr(io.StringIO()):
                without = planned("ball", BALL, lighting="paths")
            self.assertEqual(without[1], planned("ball", BALL)[1])

    def test_a_film_decides_for_each_shot(self):
        from ashen_core import Renderer
        from studio import film
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(Renderer, "no_rays", return_value=None):
            folder = Path(folder).resolve()
            (folder/"walk.py").write_text(CROWD)
            (folder/"ball.py").write_text(BALL)
            doc = {"shots": [{"name": name, "scene": f"{name}.py"} for name in ("walk", "ball")], "sound": False,
                   "look": {"lighting": "paths", "paths": 16}, "size": "draft"}
            (folder/"film.json").write_text(json.dumps(doc))
            made = film.Film(folder, True, True, doc)
            looks = {one["name"]: made.draw(one, True)["look"] for one in made.shots}
            self.assertEqual(looks["walk"], {"quality": "film", "subframes": 24})
            self.assertEqual(looks["ball"], {"quality": "film", "lighting": "paths", "paths": 16})
            self.assertEqual(list(made.rays_off), ["walk"])

    def test_a_shadow_with_holes_is_left_to_the_maps(self):
        from ashen_core.paths.engine import holes
        solid = np.array([True, False])
        self.assertFalse(holes(SimpleNamespace(caster_paint=None, solid=solid)))
        self.assertFalse(holes(SimpleNamespace(caster_paint=np.array([-1, 0]), solid=solid)))
        self.assertTrue(holes(SimpleNamespace(caster_paint=np.array([0, -1]), solid=solid)))


class Fetching(unittest.TestCase):
    """The download, without downloading."""

    def test_the_lock_pins_every_package_by_hash(self):
        from ashen_core.paths import LOCK
        text = LOCK.read_text().replace("\\\n", " ")
        pins = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
        self.assertEqual([pin.split()[0] for pin in pins], ["slangpy==0.43.1", "typing-extensions==4.16.0"])
        for pin in pins:
            self.assertIn("--hash=sha256:", pin)

    def test_it_is_asked_of_uv_by_hash_and_put_in_place_whole(self):
        import tempfile
        from pathlib import Path
        import ashen_core.paths as paths
        with tempfile.TemporaryDirectory() as temporary:
            there, asked = Path(temporary, "build", "paths-test"), []
            def uv(words, **how):
                asked.append(words)
                if "--offline" in words:
                    return subprocess.CompletedProcess(words, 1, "", "not in the cache")
                Path(words[words.index("--target") + 1], "slangpy").mkdir(parents=True)
                return subprocess.CompletedProcess(words, 0, "", "")
            with mock.patch.object(paths, "folder", lambda: there), mock.patch.object(paths, "possible", lambda: True), \
                 mock.patch.object(paths.platform, "libc_ver", lambda: ("glibc", "2.39")), \
                 mock.patch.object(paths.platform, "machine", lambda: "x86_64"), \
                 mock.patch.object(paths.subprocess, "run", uv):
                self.assertEqual(paths.fetch(), there)
                self.assertEqual(paths.fetch(), there)       # here now, so nothing more is asked
            self.assertEqual(len(asked), 2)
            for word in ("--require-hashes", "--no-deps", "--only-binary", str(paths.LOCK)):
                self.assertIn(word, asked[-1])
            self.assertEqual(sorted(p.name for p in there.parent.iterdir()), ["paths-test", "paths.wanted"])

    def test_a_download_that_fails_says_why_and_leaves_nothing(self):
        import tempfile
        from pathlib import Path
        import ashen_core.paths as paths
        with tempfile.TemporaryDirectory() as temporary:
            there = Path(temporary, "build", "paths-test")
            def uv(words, **how):
                return subprocess.CompletedProcess(words, 1, "", "Hash mismatch for slangpy")
            with mock.patch.object(paths, "folder", lambda: there), mock.patch.object(paths, "possible", lambda: True), \
                 mock.patch.object(paths.platform, "libc_ver", lambda: ("glibc", "2.39")), \
                 mock.patch.object(paths.platform, "machine", lambda: "x86_64"), \
                 mock.patch.object(paths.subprocess, "run", uv), self.assertRaisesRegex(RuntimeError, "Hash mismatch"):
                paths.fetch()
            self.assertEqual([p.name for p in there.parent.iterdir()], ["paths.wanted"])
            with mock.patch.object(paths, "folder", lambda: there), mock.patch.object(paths, "possible", lambda: True), \
                 mock.patch.object(paths.platform, "libc_ver", lambda: ("glibc", "2.28")), \
                 self.assertRaisesRegex(RuntimeError, "2.34"):
                paths.fetch()


class Traced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ashen_core.paths import availability, installed, possible
        if not (installed() and possible()):
            raise unittest.SkipTest("SlangPy or the Vulkan loader is not here")
        usable, why = availability()
        if not usable:
            raise unittest.SkipTest(f"Ray tracing cannot run here: {why}")


class Structures(Traced):
    def test_a_scene_the_card_could_not_walk_is_refused(self):
        from ashen_core.paths.tracer import Tracer
        points = np.array(((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)), "f4")
        colours, triangles = np.ones((3, 4), "f4"), np.array(((0, 1, 2),))
        tracer = Tracer()
        for wrong in ((points, colours, triangles + 1), (points * np.nan, colours, triangles),
                      (points, colours, triangles[:0]), (points, colours, triangles, 2)):
            with self.subTest(wrong=len(wrong)), self.assertRaises(ValueError):
                tracer.scene(*wrong)
        tracer.scene(points, colours, triangles, 0)        # nothing of it casts
        tracer.close()


class InTheEngine(Traced):
    def test_the_sky_stays_and_the_surfaces_change(self):
        made = ball_on_floor()
        before, _, _ = rendered(made, lighting="gi", gi_samples=2)
        after, device, _ = rendered(made, 32, lighting="gi", gi_samples=2)
        self.assertEqual((device["paths"], device["lighting_method"]), (32, "paths"))
        sky = np.zeros(before.shape[:2], bool)
        sky[:before.shape[0] // 16] = True
        self.assertLess(float(np.abs(after - before)[sky].mean()), 1)
        self.assertGreater(float(np.abs(after - before).mean()), .5)

    def test_an_open_floor_is_as_bright_as_without_rays(self):
        made = stage(((0, -3, 1.4), (0, 0, 0), 30), horizon=(.5, .5, .5), zenith=(.5, .5, .5))
        made.add("box", "#8c8478", (0, 0, -.05), (20, 20, .1), roughness=.8)
        before, _, _ = rendered(made)
        after, _, _ = rendered(made, 32)
        self.assertLess(abs(float(np.median(after)) - float(np.median(before))), 4)

    def test_a_mirror_shows_what_stands_behind_the_camera(self):
        made = stage(((0, -3, .8), (0, 0, .6), 40))
        made.add("box", "#8c8478", (0, 0, -.05), (20, 20, .1), roughness=.8)
        made.add("sphere", "#f2f2f2", (0, 0, .6), .6, metallic=1, roughness=.04)
        made.add("box", "#ff1000", (0, -5, 1.2), (4, .2, 2.4), roughness=.9)
        red = lambda image: int(((image[..., 0] > 60) & (image[..., 0] > 2 * image[..., 2])).sum())
        before, _, _ = rendered(made, lighting="gi", gi_samples=2)
        after, _, _ = rendered(made, 32, lighting="gi", gi_samples=2)
        print(f"\n  red dots of the box in the ball, without {red(before)}, with rays {red(after)}", flush=True)
        self.assertGreater(red(after), red(before) + 60)

    def test_a_mirror_shows_the_ground_by_night_no_lighter_than_it_is(self):
        # A ray that finds the floor off the picture lights it as the natural sky lights the floor that is drawn.
        from studio.direct import Stage
        def night(camera, ball):
            made = Stage(0, 1)
            made.camera(*camera)
            made.light(time=23)
            made.add("box", "#c8c4bc", (0, 0, -.05), (30, 30, .1), roughness=.9)
            if ball:
                made.add("sphere", "#ffffff", (0, 0, .7), .7, metallic=1, roughness=.02)
            return made
        look = dict(size=(96, 96), subframes=2)
        floor = rendered(night(((0, -2.5, 2.5), (0, -2.4, 0), 30), False), **look)[0][40:56, 40:56].mean()
        ball = rendered(night(((0, -1.2, 1.2), (0, 0, .7), 30), True), 32, **look)[0][78:90, 40:56].mean()
        self.assertLess(float(ball), 1.6 * float(floor))

    def test_a_mirror_shows_what_stands_behind_the_camera_in_the_sun_it_gets(self):
        """A cloud shades what the picture does not show too, and water above takes the red of its sun."""
        from studio.direct import Stage
        red = []
        for clouds, water in ((0, None), (.6, None), (0, 3)):
            made = Stage(0, 1)
            made.light(time=12, clouds=clouds, water=water)
            x = 900                                             # where this sky keeps a cloud before the sun
            made.camera((x, -1.6, 1), (x, 0, .7), 40)
            made.add("box", "#8a8278", (x, -3, -.05), (14, 14, .1), roughness=.9)
            made.add("box", "#d02018", (x, -5, .02), (8, 4, .04), roughness=.9)
            made.add("sphere", "#f4f4f4", (x, .2, .7), .7, metallic=1, roughness=.03)
            picture = rendered(made, 16, size=(160, 90), lighting="gi", gi_samples=2, exposure=.3)[0]
            mirrored = (picture[..., 0] > 30) & (picture[..., 0] > 1.35 * picture[..., 1])
            self.assertGreater(int(mirrored.sum()), 20)
            red.append(float(((picture[mirrored, 0] / 255) ** 2.2).mean()))
        print(f"\n  a red rug in the ball: under a cloud {red[1] / red[0]:.2f} of its red in the sun, "
              f"under water {red[2] / red[0]:.2f}", flush=True)
        self.assertLess(red[1], .85 * red[0])
        self.assertLess(red[2], .93 * red[0])

    def clouded(self):
        """A place under a sky with clouds that stands still, its rows loaded once, and what is read of its shade."""
        from studio.direct import Stage
        made = Stage(0, 1)
        made.light(time=12, clouds=.6)
        made.camera((0, -1.6, 1), (0, 0, .7), 40)
        made.add("box", "#8a8278", (450, 0, -.05), (960, 60, .1), roughness=.9)
        made.add("sphere", "#808080", (0, 0, .5), .4)
        made.scene._static_token = object()
        return made

    def test_a_camera_that_moves_over_a_still_scene_gets_the_clouds_where_it_looks(self):
        from ashen_core import Renderer
        from ashen_core.paths import engine
        made, read, loaded = self.clouded(), [], []
        ask, gather = engine.Along._shade_at, engine.Along.gather

        def told(along, main, place):
            read.append(ask(along, main, place))
            return read[-1]
        def counted(along, geometry):
            loaded.append(1)
            gather(along, geometry)
        with mock.patch.object(engine.Along, "_shade_at", told), mock.patch.object(engine.Along, "gather", counted), \
             Renderer(96, 54, 512, 1, lighting="gi", gi_samples=2, subframes=4, paths=8) as renderer:
            renderer.render(made.scene, made.view)
            made.camera((900, -1.6, 1), (900, 0, .7), 40)      # where this sky keeps a cloud before the sun
            renderer.render(made.scene, made.view)
            self.assertEqual(len(read), 2)                      # once a picture while the camera stands
            self.assertGreater(read[0], 2 * read[1], read)
            views = []
            for k in range(4):                                  # and in every subframe while it moves
                made.camera((900 - 300 * k, -1.6, 1), (900 - 300 * k, 0, .7), 40)
                views.append((made.scene, made.view))
            renderer.expose(views, 0)
            self.assertEqual(len(read), 6, read)
        self.assertEqual(len(loaded), 1)

    def test_clouds_that_change_over_a_still_scene_are_read_again(self):
        from ashen_core import Renderer
        from ashen_core.paths import engine
        made, read, loaded = self.clouded(), [], []
        made.camera((900, -1.6, 1), (900, 0, .7), 40)
        ask, gather = engine.Along._shade_at, engine.Along.gather

        def told(along, main, place):
            read.append(ask(along, main, place))
            return read[-1]
        def counted(along, geometry):
            loaded.append(1)
            gather(along, geometry)
        with mock.patch.object(engine.Along, "_shade_at", told), mock.patch.object(engine.Along, "gather", counted), \
             Renderer(96, 54, 512, 1, lighting="gi", gi_samples=2, subframes=4, paths=8) as renderer:
            renderer.render(made.scene, made.view)
            made.light(time=12, clouds=.2)
            renderer.render(made.scene, made.view)
        self.assertEqual((len(read), len(loaded)), (2, 1), read)
        self.assertGreater(read[1], 2 * read[0], read)

    def test_the_clouds_are_read_once_a_pose_where_the_camera_looks(self):
        from ashen_core import Renderer
        from ashen_core.paths import engine
        from studio.direct import Stage
        made = Stage(0, 1)
        made.light(time=12, clouds=.6)
        x = 900                                             # where this sky keeps a cloud before the sun
        made.camera((x, -1.6, 1), (x, 0, .7), 40)
        made.add("box", "#8a8278", (x / 2, 0, -.05), (x + 60, 60, .1), roughness=.9)
        # Most of the points stand far from what is looked at, about the origin, where the sun is out.
        for k in range(6):
            made.add("sphere", "#808080", (k - 3, 0, .5), .4, name=f"far{k}")
        read, ask = [], engine.Along._shade_at

        def told(along, main, place):
            read.append((np.round(place, 2).tolist(), ask(along, main, place), ask(along, main, np.zeros(3))))
            return read[-1][1]
        with mock.patch.object(engine.Along, "_shade_at", told), \
             Renderer(96, 54, 512, 1, lighting="gi", gi_samples=2, subframes=4, paths=8) as renderer:
            renderer.render(made.scene, made.view)
            self.assertEqual(len(read), 1)
            renderer.render(made.scene, made.view)
            self.assertEqual(len(read), 2)
        place, there, far = read[0]
        print(f"\n  the sun left by clouds where the camera looks {there:.2f}, about the origin {far:.2f}", flush=True)
        self.assertEqual(place, [x, 0, .7])
        self.assertLess(there, .5 * far)

    def test_nothing_more_is_kept_on_the_card_from_one_pose_to_the_next(self):
        from ashen_core import Renderer
        made = ball_on_floor()
        with Renderer(96, 54, 256, 1, lighting="gi", gi_samples=1, subframes=2, paths=4) as renderer:
            renderer.render(made.scene, made.view)
            kept, keep = [], renderer._keep
            renderer._keep = lambda resource: kept.append(type(resource).__name__) or keep(resource)
            for _ in range(3):
                renderer.render(made.scene, made.view)
            self.assertEqual((kept, renderer.device["lighting_method"]), ([], "paths"))

    def test_a_wide_sun_throws_a_soft_shadow(self):
        shares = []
        for softness in (.01, 8):
            _, _, seen = rendered(ball_on_floor(softness=softness), 64)
            shares.append(float(((seen > .15) & (seen < .85)).mean()))
        self.assertGreater(shares[1], max(.005, 4 * shares[0]), f"half lit dots {shares}")

    def test_the_first_look_of_a_renderer_has_its_shadows(self):
        # The pictures that rays start from have no mipmaps yet then, and the shadows were all missing.
        _, _, seen = rendered(ball_on_floor(), 16, subframes=1)
        self.assertGreater(int((seen < .5).sum()), 20)

    def test_a_lamp_is_not_shaded_by_its_bulb_and_what_throws_no_shadow_throws_none(self):
        made = stage(((0, -3, 1.6), (0, 0, 0), 40), power=0)
        made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
        made.add("sphere", "#ffd9a0", (0, 0, 1.5), .15, emission=4, shadow=False)
        made.add("sphere", "#808080", (.6, 0, .9), .2, shadow=False)
        made.lamp((0, 0, 1.5), "#ffd9a0", 4, radius=.1)
        _, _, seen = rendered(made, 32)
        self.assertGreater(float((seen > .99).mean()), .999)

    def test_the_colour_that_glass_lets_through_stays(self):
        def made(tint):
            one = stage(((0, -3, 2.2), (0, 0, 0), 40), way=(0, -.6, .8), ambient=.1)
            one.add("box", "#c8c8c8", (0, 0, -.05), (8, 8, .1), roughness=.9)
            one.add("box", tint, (0, .2, .9), (.9, .9, .04), roughness=.05, transmission=1)
            return one
        under = []
        for paths in (0, 32):
            image, _, _ = rendered(made("#ff4040"), paths, size=(96, 64))
            floor_ = image[19:24, 42:54].mean((0, 1))        # the shadow of the pane, beside the pane itself
            self.assertGreater(floor_[0], 1.25 * floor_[2], f"paths={paths}")
            under.append(floor_)
        self.assertLess(float(np.abs(under[1] - under[0]).max()), 6, f"without and with rays {under}")

    def test_glass_is_drawn_and_no_longer_falls_back(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _, device, _ = rendered(ball_on_floor(glass=True), 16)
        self.assertEqual(device["paths"], 16)

    def test_shared_memory_and_copies_give_the_same_picture(self):
        first, device, _ = rendered(ball_on_floor(), 16)
        with mock.patch.dict(os.environ, {"ASHEN_PATHS_SHARE": "0"}):
            second, copied, _ = rendered(ball_on_floor(), 16)
        self.assertTrue(copied["paths_handover"].startswith("copied"))
        np.testing.assert_array_equal(first, second)
        print(f"\n  handed over by {device['paths_handover']}", flush=True)

    def test_paths_light_a_sculpted_person(self):
        """What a red wall sends on colours the white shirt beside it. Only paths carry light to a sculpted person."""
        white = copy.deepcopy(SCULPTED)
        white["parts"]["shirt"]["color"] = "#d8d8d8"
        redness = []
        for wall in ("#e01010", "#d8d8d8"):
            made = stage(((0, -1.9, 1.5), (0, 0, 1.3), 35), way=(.6, -.5, .6), power=2)
            made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
            made.add("box", wall, (-.45, 0, .5), (.06, 1.2, 1.2), roughness=.9)
            made.sculpt(white, (0, 0, 0))
            kinds, light = surfaces(made)
            for name, kind, least in (("skin", SKIN, 200), ("cloth", CLOTH, 500), ("eyes", EYE, 4)):
                self.assertGreater(int((kinds == kind).sum()), least, name)
            red, _, blue = light[kinds == CLOTH].mean(0)
            redness.append(float(red / blue))
        print(f"\n  red over blue on a white shirt beside a red and a white wall {redness[0]:.2f} and {redness[1]:.2f}",
              flush=True)
        self.assertGreater(redness[0], 1.1 * redness[1])

    def test_oiled_skin_keeps_its_shine_beside_soft_boxes(self):
        """core.glsl mirrors the soft boxes in the oil on skin as well, a sharper mirror than skin itself."""
        high, paths, kinds = beside_high(bust(**STUDIO))
        skin = kinds == SKIN
        shine = [float(np.percentile(picture[skin], 99.5) / np.median(picture[skin])) for picture in (high, paths)]
        print(f"\n  the brightest skin over its middle, High and paths {shine[0]:.2f} and {shine[1]:.2f}", flush=True)
        self.assertGreater(shine[1], .93 * shine[0])

    def test_the_white_of_an_eye_stands_to_the_skin_round_it_as_in_high(self):
        """Rays cut the shade of the lids and of the nose across the eyeball with an edge of their own, over the shade
        the maps draw softly: a hard bright patch on the white of a shaded eye, or an eye far lighter than its face."""
        for name, light in (("studio", STUDIO), ("side", SIDE), ("soft", SOFT)):
            high, paths, kinds = beside_high(eye_close_up(light), size=(480, 320))
            core = ~grown(kinds != EYE, 4)
            white = core & (high > np.percentile(high[core], 60))
            skin = grown(kinds == EYE, 30) & ~grown(kinds == EYE, 8) & (kinds == SKIN)
            stands = [float(picture[white].mean() / np.median(picture[skin])) for picture in (high, paths)]
            steps = [float(np.percentile((np.abs(np.diff(picture, axis=0))[:, :-1]
                                          + np.abs(np.diff(picture, axis=1))[:-1])[core[:-1, :-1]], 99))
                     for picture in (high, paths)]
            print(f"\n  {name}: the white of the eye over the skin, High and paths {stands[0]:.2f} and {stands[1]:.2f};"
                  f" the sharpest steps on it {steps[0]:.3f} and {steps[1]:.3f}", flush=True)
            with self.subTest(name):
                self.assertLess(abs(stands[1] / stands[0] - 1), .22)
                self.assertLess(steps[1], 1.15 * steps[0])

    def test_the_floor_draws_no_line_across_a_pupil(self):
        """The clear front of an eye mirrored the floor sharply, and its edge crossed the pupil."""
        high, paths, kinds = beside_high(eye_close_up(STUDIO, "left"), size=(480, 320))
        core = ~grown(kinds != EYE, 4)
        ys, xs = np.nonzero(core & (high < np.percentile(high[core], 12)))
        y, x = int(np.median(ys)), int(np.median(xs))
        rows = np.median((paths[y - 4:y + 13, x - 8:x - 1] ** (1 / 2.2)) * 255, axis=1)
        step = float(np.abs(np.diff(rows)).max())
        print(f"\n  the sharpest step between rows of a pupil {step:.1f} of 255", flush=True)
        self.assertLess(step, 4)

    def test_the_turning_of_an_eye_from_the_sun_draws_no_shapes(self):
        """The sun reaches a little past where the ball turns from it. Paths cut it off along the flat triangles of
        the mesh, in pale shapes with straight edges."""
        high, paths, kinds = beside_high(eye_close_up(SIDE, "left"), size=(480, 320))
        core = ~grown(kinds != EYE, 4)
        core[:, :int(np.nonzero(core)[1].mean()) + 30] = False         # the white on the side away from the sun
        sharpest = [float((np.abs(np.diff(picture, axis=0))[:, :-1]
                           + np.abs(np.diff(picture, axis=1))[:-1])[core[:-1, :-1]].max()) for picture in (high, paths)]
        print(f"\n  the sharpest step on the white turned from the sun, High and paths {sharpest[0]:.3f} and"
              f" {sharpest[1]:.3f}", flush=True)
        self.assertLess(sharpest[1], 1.3 * sharpest[0])

    def test_teeth_mirror_no_bright_lines(self):
        """The narrow grooves between teeth mirrored what lies around them and drew bright stripes."""
        # Percentiles and not the largest dot: the wet rim of a lip lies among them.
        high, paths, kinds = beside_high(bust(**STUDIO))
        mouth = kinds == MOUTH
        self.assertGreater(int(mouth.sum()), 100)
        brightest = [float(np.percentile(picture[mouth], 99)) for picture in (high, paths)]
        print(f"\n  the brightest of the mouth, High and paths {brightest[0]:.3f} and {brightest[1]:.3f}", flush=True)
        self.assertLess(brightest[1], 1.75 * brightest[0])

    def test_light_spreads_under_path_lit_skin_once(self):
        """Paths scatter the light of a sculpture's skin themselves, so ASHEN_SKIN_LIGHT must not add to theirs."""
        from ashen_core import Renderer
        made = person_on_floor(camera=((0, -.8, 1.05), (0, 0, 1.0), 26))     # its lowest point stands on the floor
        pictures = {}
        for paths in (0, 16):
            for asked in ("", "1"):
                with mock.patch.dict(os.environ, {"ASHEN_SKIN_LIGHT": asked}), \
                     Renderer(*CLOSE["size"], 1024, 1, lighting="gi", gi_samples=4, subframes=4, bloom=0, paths=paths,
                              lifelike=True) as renderer:
                    pictures[paths, asked] = renderer.render(made.scene, made.view).astype(int)[..., :3]
                    self.assertEqual("ASHEN_SKIN_LIGHT" in renderer.device.get("looks", {}), bool(asked))
                    if paths:
                        kinds = renderer._along.figures.textures[1].read()
        # The dots of skin with skin all round them, top row first.
        skin = np.rint(np.frombuffer(kinds, "f4").reshape(*CLOSE["size"][::-1], 4)[::-1, :, 3]) == SKIN
        for step in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            skin &= np.roll(skin, *step)
        self.assertGreater(int(skin.sum()), 500)
        spread = [float(np.abs(pictures[paths, "1"] - pictures[paths, ""])[skin].mean()) for paths in (0, 16)]
        print(f"\n  what ASHEN_SKIN_LIGHT changes on skin, without and with paths {spread[0]:.2f} and {spread[1]:.2f}",
              flush=True)
        self.assertGreater(spread[0], 1)
        self.assertLess(spread[1], .05)

    def test_a_dressed_person_is_lit_by_rays_as_other_things(self):
        made = person_on_floor(sculpted=False)
        kinds, _ = surfaces(made)
        self.assertFalse(np.isin(kinds, (SKIN, EYE, CLOTH)).any())
        before, _, _ = rendered(made, **CLOSE)
        after, device, _ = rendered(made, 16, **CLOSE)
        self.assertEqual(device["paths"], 16)
        self.assertGreater(float(np.abs(after - before)[60:150, 140:180].mean()), 1)
        # An open mouth too: it is open behind, so a path from it would find the sky.
        kinds, _ = surfaces(person_on_floor(sculpted=False, camera=((0, -.7, 1.6), (0, 0, 1.58), 24), mouth=[1, 0, 1, .3]))
        self.assertFalse(np.isin(kinds, (SKIN, EYE, CLOTH, MOUTH)).any())

    def test_the_face_of_a_person_keeps_the_shadows_of_the_maps(self):
        """Rays from flat triangles would cut jagged shadows into the lids and the nose."""
        from ashen_core.paths import engine
        made = person_on_floor(sculpted=False, camera=((0, -.7, 1.6), (0, 0, 1.58), 24))
        lit, _, _ = rendered(made, 16, **CLOSE)
        with mock.patch.object(engine, "holes", return_value=True):     # the whole pose keeps the maps
            maps, _, _ = rendered(made, 16, **CLOSE)
        face = slice(40, 160), slice(100, 220)
        self.assertLess(float(np.abs(lit - maps)[face].mean()), 1)

    def test_a_sculpted_person_is_neither_left_out_nor_added_twice(self):
        made = person_on_floor()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            before, _, _ = rendered(made, **CLOSE)
            after, device, _ = rendered(made, 64, **CLOSE)
        self.assertEqual((device["paths"], device["lighting_method"]), (64, "paths"))
        self.assertIn("paths_figures_handover", device)
        chest, sky = (slice(75, 140), slice(145, 175)), (slice(0, 20), slice(0, 60))
        lit = [float(picture[chest].mean()) for picture in (before, after)]
        off = np.abs(after - before).mean(2)
        print(f"\n  the chest of a sculpture, without and with paths {lit[0]:.1f} and {lit[1]:.1f}", flush=True)
        self.assertLess(abs(lit[1] - lit[0]), .35 * lit[0])
        self.assertLess(float(off[sky].mean()), 1)

    def test_a_still_and_an_exposure_of_one_pose_light_a_person_alike(self):
        from ashen_core import Renderer
        made = person_on_floor()
        with Renderer(*CLOSE["size"], 1024, 1, lighting="raster", subframes=4, bloom=0, paths=64) as renderer:
            still = renderer.render(made.scene, made.view).astype(int)[..., :3]
            moving = renderer.expose([(made.scene, made.view)] * 4, 1 / 30).astype(int)[..., :3]
        self.assertLess(float(np.abs(still - moving).mean()), 1)

    def test_a_person_who_comes_or_goes_within_an_exposure_is_drawn(self):
        from ashen_core import Renderer
        there, gone = person_on_floor(), person_on_floor(person=False)
        with Renderer(*CLOSE["size"], 1024, 1, lighting="raster", subframes=4, bloom=0, paths=16) as renderer:
            for order in ((there, gone, gone, gone), (gone, there, there, there), (there, gone, there, gone)):
                image = renderer.expose([(made.scene, made.view) for made in order], 1 / 30)
                self.assertGreater(float(image[..., :3].mean()), 20)

    def test_a_person_under_a_natural_sky_is_followed_only_when_it_is_clear(self):
        from ashen_core import Renderer
        for clouds, said in ((0, None), (.6, "clouded")):
            made = person_on_floor()
            made.light(time=16.5, clouds=clouds)
            found = Renderer.shot_reason([(0, made.scene)])
            with self.subTest(clouds=clouds), warnings.catch_warnings(record=True) as heard:
                warnings.simplefilter("always")
                before, _, _ = rendered(made, **CLOSE)
                after, device, _ = rendered(made, 16, **CLOSE)
                if said:
                    self.assertIn(said, found[1])
                    self.assertIn(found[1], device["paths"])
                    np.testing.assert_array_equal(before, after)
                else:
                    self.assertIsNone(found)
                    self.assertEqual(device["paths"], 16)

    def test_a_person_that_paths_cannot_follow_is_drawn_as_without_rays(self):
        from ashen_core import Renderer
        for look, said in ((dict(glass=True), "beside glass"), (dict(subframes=1), "more than one subframe")):
            made = person_on_floor(glass=look.pop("glass", False))
            look = dict(CLOSE, **look)
            with self.subTest(said):
                before, _, _ = rendered(made, **look)
                with self.assertWarnsRegex(UserWarning, said):
                    after, device, _ = rendered(made, 16, **look)
                self.assertTrue(device["paths"].startswith("not used"))
                np.testing.assert_array_equal(before, after)

    def test_scenes_that_rays_pass_by_are_said(self):
        for shadow, said in ((True, "crowds"), (False, "no surface")):
            made = stage()
            made.add("sphere", "#808080", (0, 0, .5), .5, shadow=shadow, traced=False)
            with self.subTest(said), self.assertWarnsRegex(UserWarning, said):
                _, device, _ = rendered(made, 16)
            self.assertTrue(device["paths"].startswith("not used"))

    def test_what_a_shot_is_asked_says_what_its_pose_would(self):
        from ashen_core import Renderer
        def add(**how):
            made = stage()
            made.add("sphere", "#808080", (0, 0, .5), .5, **how)
            return made
        for made in (ball_on_floor(glass=True), person_on_floor(), person_on_floor(glass=True), person_on_floor(sculpted=False),
                     person_on_floor(sculpted=False, glass=True), add(transmission=1), add(traced=False),
                     add(traced=False, shadow=False)):
            found = Renderer.shot_reason([(0, made.scene)])
            with self.subTest(found), warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                _, device, _ = rendered(made, 16)
                if found:
                    self.assertIn(found[1], device["paths"])
                else:
                    self.assertEqual(device["paths"], 16)

    def test_light_goes_on_from_surface_to_surface(self):
        """In a closed white room a lamp's light bounces many times; one bounce gives less than half of it."""
        made = stage(power=0, ambient=0, horizon=(0, 0, 0), zenith=(0, 0, 0), camera=((1.5, -1.8, 1.5), (-.6, .9, .8), 55))
        for at, size in (((0, 0, -.1), (4.4, 4.4, .1)), ((0, 0, 2.6), (4.4, 4.4, .1)), ((0, 2.1, 0), (4.4, .2, 2.6)),
                         ((0, -2.1, 0), (4.4, .2, 2.6)), ((2.1, 0, 0), (.2, 4.4, 2.6)), ((-2.1, 0, 0), (.2, 4.4, 2.6))):
            made.add("box", "#dcdcdc", at, size, roughness=.95)
        made.lamp((.6, -.6, 2.1), "#ffffff", 2, .06)
        plain, _, _ = rendered(made)
        traced, _, _ = rendered(made, 256)
        linear = lambda picture: float((picture.astype(float)/255).__pow__(2.2).mean())
        print(f"\n  closed room {linear(plain):.3f} without rays, {linear(traced):.3f} with", flush=True)
        self.assertGreater(linear(traced), 2.5*linear(plain))

    def test_a_move_hook_leaves_the_whole_shot_without_rays(self):
        from studio.direct import shader
        source = shader({"MOVE": "at += float3(0, 0, .1f);"})
        before, _, _ = rendered(ball_on_floor(), source=source)
        with self.assertWarnsRegex(UserWarning, "MOVE"):
            after, _, _ = rendered(ball_on_floor(), 16, source=source)
        np.testing.assert_array_equal(before, after)

    def test_a_moving_thing_is_followed_at_every_moment(self):
        """The structures are built anew for each pose of a shutter while earlier work may still be running."""
        from ashen_core import Renderer
        def pose(x):
            made = ball_on_floor()
            made.add("sphere", "#c04040", (x, -.4, .3), .2)
            return made.scene, made.view
        with Renderer(96, 64, 512, 1, lighting="raster", subframes=4, bloom=0, paths=8) as renderer:
            image = renderer.submit((pose(x) for x in (-.6, -.3, 0, .3)), 0)()
            self.assertEqual(renderer.device["paths"], 8)
        self.assertGreater(float(image[..., :3].mean()), 20)

    def test_a_wet_floor_still_mirrors_what_stands_on_it(self):
        def made(reflection):
            one = stage(((0, -3, 1.0), (0, 0, .3), 40), way=(0, -.3, .95), horizon=(.5, .5, .5), zenith=(.5, .5, .5))
            one.scene.reflection_z = 0.
            one.add("box", "#101010", (0, 0, -.1), (8, 8, .1), roughness=.3, reflection=reflection)
            one.add("sphere", "#ff2000", (0, 0, .4), .4, roughness=.6)
            return one
        red = lambda image: float(np.quantile((image[..., 0] - image[..., 2])[image.shape[0] * 3 // 4:], .98))
        for paths in (0, 32):
            dry, _, _ = rendered(made(0), paths)
            wet, _, _ = rendered(made(1), paths)
            self.assertGreater(red(wet), 1.5 * red(dry) + 10, f"paths={paths}")


if __name__ == "__main__":
    unittest.main()
