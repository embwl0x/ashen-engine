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


def ball_on_floor(glass=False, traced=True, **light):
    made = stage(**light)
    made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
    made.add("sphere", "#808080", (0, 0, .5), .5, roughness=.6, traced=traced)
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


# A shot that a person in a storm comes into half way through, and one that rays can follow to its end.
BALL = """DURATION = 1
def build(s, t):
    s.light((-.5, -.4, .75), 2.5, horizon=(.55, .6, .7), zenith=(.2, .33, .6))
    s.camera((0, -3, 1.4), (0, 0, .5), 45)
    s.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
    s.add("sphere", "#808080", (-.3, 0, .5), .4, roughness=.6)
"""
LATER = BALL + """    if t > .5:
        s.person((1.2, 0, 0))
        s.weather("storm")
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


def in_the_sun(way, power=.7):
    """The small sculpture from close by, under a sun that gives nearly all of its light and none past the shoulder
    of the curve the picture ends in."""
    made = stage(((0, -1.9, 1.5), (0, 0, 1.3), 35), way=way, power=power, ambient=.1)
    made.sculpt(SCULPTED, (0, 0, 0))
    return made


def glass_overhead(made, way, tint, height=2.1, aside=0.0, transmission=.9, size=3.0):
    """A level pane above the head, where the way from the face to the sun crosses that height."""
    far = (height - 1.55) / way[2]
    made.add("box", tint, (way[0] * far + aside, way[1] * far, height), (size, size, .02), roughness=.02,
             transmission=transmission)


def sunlit_skin(way, picture):
    """The dots of `picture`, of the sculpture of `in_the_sun`, that are skin which the sun reaches."""
    skin = surfaces(in_the_sun(way))[0].reshape(CLOSE["size"][::-1])[::-1] == SKIN
    for step in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        skin &= np.roll(skin, *step)
    return skin & (picture[..., 0] > .6 * np.quantile(picture[..., 0][skin], .95))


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

    def test_only_the_face_round_an_eye_is_passed_by(self):
        """Light round an eye passes the lids and the brow by. A hand held before it is skin too, and stays."""
        from ashen_core.paths.figures import _face

        def patch(y, first, size=.01):                        # a small square facing the front, at y
            corners = [(x, y, z) for z in (-size, 0, size) for x in (-size, 0, size)]
            rows = [(first + 3 * j + i, first + 3 * j + i + 1, first + 3 * j + i + 4) for j in (0, 1) for i in (0, 1)]
            rows += [(first + 3 * j + i, first + 3 * j + i + 4, first + 3 * j + i + 3) for j in (0, 1) for i in (0, 1)]
            return corners, rows

        eye = [(-.012, 0, 0), (.012, 0, 0), (0, -.012, 0), (0, .012, 0), (0, 0, -.012), (0, 0, .012)]
        faces = [(a, b, c) for a in (0, 1) for b in (2, 3) for c in (4, 5)]
        lids, lid_rows = patch(-.0135, len(eye))
        hand, hand_rows = patch(-.045, len(eye) + len(lids))
        lash, lash_rows = patch(-.018, len(eye) + len(lids) + len(hand), .003)
        points = np.array(eye + lids + hand + lash, float) + (.3, -2, 1.5)
        of_skin, of_hair = _face(points, np.array(faces), np.array(lid_rows + hand_rows), np.array(lash_rows))
        self.assertEqual(of_skin.tolist(), [True] * len(lid_rows) + [False] * len(hand_rows))
        self.assertTrue(of_hair.all())

    def test_without_rays_nothing_of_them_is_loaded(self):
        import ashen_core.paths
        with mock.patch.object(ashen_core.paths, "_slangpy", side_effect=AssertionError("loaded unasked")):
            _, device, _ = rendered(ball_on_floor())
        self.assertNotIn("paths", device)

    def test_a_shot_is_asked_about_all_of_its_moments(self):
        from ashen_core import Renderer
        there = ball_on_floor()
        there.person((1.2, 0, 0))
        there.weather("storm")
        plain = ball_on_floor().scene
        self.assertIsNone(Renderer.shot_reason([(0, plain), (1, plain)]))
        time, why = Renderer.shot_reason([(0, plain), (.5, there.scene), (1, there.scene)])
        self.assertEqual(time, .5)
        self.assertIn("rain", why)

    def test_weather_and_volumes_do_not_keep_a_shot_from_rays(self):
        from ashen_core import Renderer
        for name, add in (("waves", lambda s: s.water("lake", 0.0)), ("rain", lambda s: s.weather("storm")),
                          ("fire", lambda s: s.volume("campfire", (0, 0, 0))),
                          ("snow", lambda s: s.world(time=9, snow=.5, temperature=-4))):
            with self.subTest(name):
                made = ball_on_floor()
                add(made)
                self.assertIsNone(Renderer.shot_reason([(0, made.scene)]))

    def test_a_shot_that_rays_cannot_finish_is_planned_as_without_them(self):
        from ashen_core import Renderer
        from studio import render
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(Renderer, "no_rays", return_value=None):
            folder = Path(folder).resolve()
            def planned(name, text, **args):
                shot = scripted(folder, name, text)
                return render.planned(shot, "preview", dict(size="draft", **args), "draft", (640, 360), 1, 60)
            plain = planned("plain", LATER)
            with redirect_stderr(io.StringIO()) as said:
                walk = planned("walk", LATER, lighting="paths", paths=16, at=.1)
            self.assertEqual(said.getvalue().count("Ray tracing is not used"), 1)
            self.assertIn("first at 0.517 s", said.getvalue())
            self.assertTrue(walk[0].pop("rays").startswith("not used: "))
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
            (folder/"walk.py").write_text(LATER)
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
        from studio.direct import Stage
        made = Stage(0, 1)
        made.camera((0, -3, 1.4), (0, 0, 0), 30)
        made.light(time=12)             # under a sky of a place rays leave the sky light of an open floor as it is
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

    def test_a_town_is_followed_and_shows_in_a_mirror(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        made = Stage(0, 1)
        made.light(time=12)
        made.city(size=80, seed=8, people=0, traffic=0)
        made.camera((0, -6, 2), (0, 0, 2), 40)
        ball = made.add("sphere", "#ffffff", (0, 0, 2), 1, metallic=1, roughness=.02)
        self.assertIsNone(Renderer.shot_reason([(0, made.scene)]))
        look = dict(size=(192, 108), lighting="gi", gi_samples=2, subframes=4)
        before, _, _ = rendered(made, **look)
        after, device, _ = rendered(made, 32, **look)
        self.assertEqual((device["paths"], device["lighting_method"]), (32, "paths"))
        change = float(np.abs(after - before)[36:72, 78:114].mean())
        print(f"\n  a ball in a town, rays change it by {change:.1f} levels", flush=True)
        self.assertGreater(change, 3)
        # Wet streets are followed too.
        made = Stage(0, 1)
        made.city(size=80, seed=8, people=0, traffic=0, wet=1)
        self.assertIsNone(Renderer.shot_reason([(0, made.scene)]))
        # A person in a town keeps the whole shot without rays.
        made = Stage(0, 1)
        made.city(size=80, seed=8, people=0, traffic=0)
        made.person((0, 0, 0), seed=3)
        self.assertIn("people in a town", Renderer.shot_reason([(0, made.scene)])[1])
        # So does water, weather or what hangs in the air about a person: paths show nothing of it on them yet.
        for about in (lambda s: s.water('lake', 0.0), lambda s: s.weather('storm'), lambda s: s.world(time=13, snow=.9),
                      lambda s: s.volume('campfire', (2, 0, 0)), lambda s: s.volume('fog', (0, 0, 0))):
            made = Stage(0, 1)
            made.person((0, 0, 0), seed=3)
            about(made)
            self.assertIn("wet streets, fire, smoke or fog", Renderer.shot_reason([(0, made.scene)])[1])

    def test_waves_and_rain_are_drawn_with_rays(self):
        from ashen_core.paths import engine
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((0, -4, .9), (0, 0, .8), 18)\n"
                "    s.light((1, -.4, .8), 3, ambient=.4)\n"
                "    s.add('box', '#c01808', (0, 0, -1.5), (30, 30, 1), roughness=.9)\n"       # a red bed a metre down
                "    s.add('sphere', '#ffffff', (0, 0, .8), .5, metallic=1, roughness=.02)\n"
                "    s.water('lake', 0.0)\n")
        kept, rows = [], engine.rows

        def drawn(text, sheet=True, **more):
            def taken(geometry):
                if not sheet:
                    geometry = SimpleNamespace(**{**vars(geometry), "sheets": []})
                kept.append(rows(geometry))
                return kept[-1]
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(engine, "rows", taken):
                path = Path(folder) / "lake.py"
                path.write_text(text)
                plan, settings = resolve(dict(quality="high", subframes=4, **more), "render", "full", 192, 108, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (192, 108), "full") as drawing:
                    picture, = drawing.pictures([0])
                    return np.asarray(picture, float)[..., :3], drawing.renderer.device

        # The mirror ball looks down past the picture: without the water at rest it would show the red bed there.
        ball = (slice(72, 88), slice(86, 106))
        red = lambda image: float((image[ball][..., 0] - image[ball][..., 2]).mean())
        for name, weather in (("water", ""), ("rain on water", "    s.weather('storm')\n")):
            with self.subTest(name):
                del kept[:]
                (high, _), (rays, device) = drawn(shot + weather), drawn(shot + weather, lighting="paths", paths=32)
                self.assertEqual((device["paths"], device["lighting_method"]), (32, "paths"))
                positions, _, triangles, casting, origin = kept[-1]
                sheet = positions[triangles[casting:]]
                level = (np.abs(sheet[..., 2] + origin[2]) < 1e-4).all(1) & (sheet[..., 3] == -2).all(1)
                self.assertEqual(int(level.sum()), 2, "the water at rest is met and throws no shadow")
                self.assertGreater(float(np.ptp(sheet[level][..., 0])), 1000)
                without, _ = drawn(shot + weather, sheet=False, lighting="paths", paths=32)
                print(f"\n  {name}: a ball over water is redder by {red(rays) - red(high):.1f} levels under rays, "
                      f"by {red(without) - red(high):.1f} if they did not meet the water", flush=True)
                self.assertLess(abs(red(rays) - red(high)), 12)
                self.assertGreater(red(without) - red(high), 60)

    def test_rays_from_the_trough_of_a_wave_do_not_see_under_the_water(self):
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing

        def drawn(bed):
            shot = ("DURATION = 1\ndef build(s, t):\n"
                    "    s.camera((0, -4, .9), (0, 0, .8), 30)\n"
                    "    s.light((1, -.4, .8), 3, ambient=.4)\n"
                    f"    s.add('box', '{bed}', (0, 0, -1.5), (30, 30, 1), roughness=.9)\n"
                    "    s.add('sphere', '#ffffff', (0, 0, .8), .7, metallic=1, roughness=.02)\n"
                    "    s.water('storm', 0.0)\n")
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "trough.py"
                path.write_text(shot)
                plan, settings = resolve(dict(quality="high", subframes=4, lighting="paths", paths=32),
                                         "render", "full", 384, 216, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (384, 216), "full") as drawing:
                    picture, = drawing.pictures([.5])
                    return np.asarray(picture, int)[..., 0]

        # Without rays the bed cannot be seen through the water at all.
        self.assertLess(int((drawn("#c01808") - drawn("#000000") > 6).sum()), 20)

    def test_rays_beside_a_river_start_where_they_are(self):
        from ashen_core.paths import engine
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        # A river on a bank above the floor, and a red box and a mirror ball on the floor beside its channel.
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((0, -10, 6.5), (0, -4.8, .3), 36)\n"
                "    s.light((1, -.4, .8), 2, ambient=.6)\n"
                "    s.add('box', '#b0aca4', (0, 0, -.05), (40, 40, .1), roughness=.9)\n"
                "    s.add('box', '#c01808', (-1, -4.8, .6), (1.2, 1.2, 1.2), roughness=.9)\n"
                "    s.add('sphere', '#ffffff', (.7, -4.8, .7), .7, metallic=1, roughness=.02)\n"
                "    s.water('river', {z}, width=6)\n")
        kept, rows = [], engine.rows

        def taken(geometry):
            kept.append(rows(geometry))
            return kept[-1]

        def drawn(z):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(engine, "rows", taken):
                path = Path(folder) / "bank.py"
                path.write_text(shot.format(z=z))
                plan, settings = resolve(dict(quality="high", subframes=4, lighting="paths", paths=48),
                                         "render", "full", 480, 270, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (480, 270), "full") as drawing:
                    picture, = drawing.pictures([0])
                    return np.asarray(picture, float)[..., :3]

        above = drawn(3)
        positions, _, triangles, casting, origin = kept[-1]
        sheet = positions[triangles[casting:]][..., :3] + origin
        self.assertAlmostEqual(float(np.ptp(sheet[..., 1])), 6, 3, "rays meet water in the channel alone")
        below = drawn(-5)       # under the floor, where it lifts nothing
        for name, part in (("the mirror ball", (slice(84, 158), slice(240, 316))),
                           ("the floor under the box", (slice(149, 160), slice(150, 215)))):
            away = float(np.abs(above - below)[part].mean())
            print(f"\n  {name} beside a river above it: {away:.2f} levels from the same with the river below",
                  flush=True)
            self.assertLess(away, 2)

    def test_a_mirror_shows_the_waves_of_a_storm_under_rays_too(self):
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        # Waves stand well above and below the water at rest, which is what rays meet.
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((0, -9, 2.2), (0, 2, .6), 45)\n"
                "    s.light((1, -.4, .8), 3, ambient=.4)\n"
                "    s.add('sphere', '#d0d0d0', (.3, 3, 1.0), .6, metallic=1, roughness=.05)\n"
                "    s.add('box', '#b09060', (0, 0, -1.6), (30, 30, 1), roughness=.9)\n"
                "    s.water('storm', 0.0)\n")

        def foam(**more):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "storm.py"
                path.write_text(shot)
                plan, settings = resolve(dict(quality="high", subframes=4, **more), "render", "full", 640, 360, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (640, 360), "full") as drawing:
                    picture, = drawing.pictures([0])
                    return float(np.asarray(picture, float)[164:178, 320:342, :3].mean(2).std())     # low in the sphere

        high, rays = foam(), foam(lighting="paths", paths=64)
        print(f"\n  waves in a mirror: contrast {high:.1f} without rays, {rays:.1f} with them", flush=True)
        self.assertGreater(rays, .8 * high)

    def test_snow_lies_in_what_rays_find(self):
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        snow = "DURATION = 1\ndef build(s, t):\n    s.world(time=13, snow=.9, temperature=-6)\n"
        ball = ("    s.floor('#6a6a6e', roughness=.8)\n"
                "    s.add('sphere', '#e0e0e0', (.6, .4, .7), .7, metallic=1, roughness=.04)\n"
                "    s.camera((0, -6, 1.8), (0, .5, .8), 40)\n")
        town = "    s.city(size=80, seed=8, people=0, traffic=0)\n    s.camera((14, -26, 7), (0, 0, 3), 50)\n"

        def drawn(body, **more):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "snow.py"
                path.write_text(snow + body)
                plan, settings = resolve(dict(quality="high", subframes=4, **more), "render", "full", 640, 360, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (640, 360), "full") as drawing:
                    picture, = drawing.pictures([.5])
                    return np.asarray(picture, float)[..., :3].mean(2)

        with self.subTest("a mirror shows the snow on a floor it does not see"):
            high, rays = drawn(ball), drawn(ball, lighting="paths", paths=32)
            low = (slice(200, 228), slice(342, 390))                     # low in the sphere
            print(f"\n  snow in a mirror: {high[low].mean():.0f} without rays, {rays[low].mean():.0f} with them", flush=True)
            self.assertLess(abs(rays[low].mean() - high[low].mean()), 25)
        with self.subTest("paint of a town under snow does not blaze"):
            # Its colour goes above one there, which the light from all around must not be multiplied by.
            high, rays = (np.percentile(drawn(town, exposure=-3, **more), 99.9)
                          for more in ({}, dict(lighting="paths", paths=32)))
            print(f"\n  the brightest thousandth of a town under snow: {high:.0f} without rays, {rays:.0f} with them", flush=True)
            self.assertLess(rays, 1.17 * high)

    def test_the_trees_of_a_town_keep_their_shadows(self):
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        # A floor and an oak of its own far from the town, whose streets are not ours to aim at.
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((500, -.01, 14), (500, 0, 0), 40)\n"
                "    s.light((1, 0, 1), 3, ambient=.4)\n"
                "    s.city(size=80, seed=8, people=0, traffic=0)\n"
                "    s.add('box', '#8c8478', (500, 0, -.05), (30, 30, .1), roughness=.9)\n")
        tree = "    s.plant('oak', (507, 0, 0), height=8)\n"

        def drawn(text, **more):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "town.py"
                path.write_text(text)
                plan, settings = resolve(dict(quality="high", subframes=4, **more), "render", "full", 192, 108, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (192, 108), "full") as drawing:
                    picture, = drawing.pictures([0])
                    return np.asarray(picture, float)[..., :3].mean(2), drawing.renderer.device

        looks = {}
        for name, more in (("high", {}), ("rays", dict(lighting="paths", paths=32))):
            (bare, _), (planted, device) = drawn(shot, **more), drawn(shot + tree, **more)
            looks[name] = (bare - planted)[:, :110]      # left of the crown, where only its shadow falls
        self.assertEqual((device["paths"], device["lighting_method"]), (32, "paths"))
        shade = looks["high"] > 25
        self.assertGreater(int(shade.sum()), 200, "the oak throws its shadow into the picture")
        kept = float(looks["rays"][shade].mean() / looks["high"][shade].mean())
        print(f"\n  the shadow of a town's tree under rays is {kept:.2f} of that without", flush=True)
        self.assertGreater(kept, .5)

    def test_the_plants_of_a_town_leave_the_soft_shadows_of_walls_as_they_are(self):
        # A wall under a wide sun on a floor of its own, far from the town, whose own few plants are out of reach.
        # An oak beside the picture must leave the wall's soft shadow as it is: the maps also hold the wall.
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((500, -.01, 14), (500, 0, 0), 40)\n"
                "    s.light((1, 0, 1), 3, ambient=.4, softness=4)\n"
                "    s.add('box', '#8c8478', (500, 0, -.05), (30, 30, .1), roughness=.9)\n"
                "    s.add('box', '#8c8478', (501.5, 0, 1.5), (.3, 5, 3), roughness=.9)\n")
        town = "    s.city(size=80, seed=8, people=0, traffic=0)\n"
        oak = "    s.plant('oak', (489, 0, 0), height=8)\n"             # its shadow falls away from the picture

        def drawn(text):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "wall.py"
                path.write_text(text)
                plan, settings = resolve(dict(quality="high", subframes=4, lighting="paths", paths=64),
                                         "render", "full", 192, 108, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (192, 108), "full") as drawing:
                    picture, = drawing.pictures([0])
                    return np.asarray(picture, float)[..., :3].mean(2), drawing.renderer

        (alone, without), (beside, renderer) = drawn(shot + town), drawn(shot + town + oak)
        self.assertEqual((renderer.device["paths"], renderer.device["lighting_method"]), (64, "paths"))
        lit, shade = np.percentile(alone, 90), np.percentile(alone, 2)
        half = (alone < lit - .2 * (lit - shade)) & (alone > shade + .2 * (lit - shade))
        self.assertGreater(int(half.sum()), 50, "the wall throws a soft edge into the picture")
        off = float(np.abs(beside - alone)[half].mean())
        print(f"\n  an oak beside the picture moves the soft edge of a wall by {off:.1f} levels", flush=True)
        self.assertLess(off, 1.0)
        self.assertEqual((without._planted is None, renderer._planted is None), (True, False), "the oak is drawn")

    def test_a_face_turned_from_the_sun_sees_none_of_it_through_a_roof(self):
        # A box under a wide roof. Where a face looks away from the sun rays still ask: what lights a thin leaf
        # from behind, and a dot on an edge, would otherwise have the sun through walls and roofs.
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((-3, -2, 6), (0, 0, 0), 40)\n"
                "    s.light((1, 0, 1), 3, ambient=.4)\n"
                "    s.add('box', '#8c8478', (0, 0, -.5), (30, 30, 1), roughness=.9)\n"
                "    s.add('box', '#8c8478', (0, 0, 9), (50, 50, .3), roughness=.9)\n"
                "    s.add('box', '#c8c0b4', (0, 0, 0), 1.5, roughness=.9)\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "roof.py"
            path.write_text(shot)
            plan, settings = resolve(dict(quality="high", subframes=2, lighting="paths", paths=32),
                                     "render", "full", 192, 108, 24, 24)
            with Drawing(Script(str(path)), plan, settings, (192, 108), "full") as drawing:
                picture, = drawing.pictures([0])
                seen = np.frombuffer(drawing.renderer._along.picture.read(), "f4")
        print(f"\n  under a roof {float((seen > .01).mean()):.1%} of the dots see the sun", flush=True)
        self.assertEqual(float((seen > .01).mean()), 0.0)

    def test_the_part_of_a_light_below_a_surface_does_not_darken_it_again(self):
        # Where part of a round lamp or of a wide sun is below a surface, the angle of the light leaves that part
        # out, so rays say what share of the part above is seen. It is counted here on the processor as well.
        lamp, radius, ball, size = np.array((0., 0., .2)), .6, np.array((.75, .1, .25)), .18

        def expected(p, n, blocked):
            way = (lamp - p) / np.linalg.norm(lamp - p)
            x = np.cross((0, 0, 1) if abs(way[2]) < .98 else (0, 1, 0), way)
            x /= np.linalg.norm(x)
            y = np.cross(way, x)
            r, a = radius * np.sqrt(np.random.default_rng(1).random(200000)), np.random.default_rng(2).random(200000) * 2 * np.pi
            d = lamp + np.outer(r * np.cos(a), x) + np.outer(r * np.sin(a), y) - p
            d /= np.linalg.norm(d, axis=1)[:, None]
            d = d[d @ n > 0]
            if not blocked:
                return 1.0
            along = d @ (ball - p)
            return float((((ball - p) @ (ball - p) - along**2 > size**2) | (along < 0)).mean())

        def seen(p, n, paths, floor=True, **light):
            made = stage((tuple(p + 1.2 * n + (0, -.01, 0)), tuple(p), 8), **light)
            if floor:
                made.add("box", "#8c8478", (0, 0, -1), (12, 12, 1), roughness=.9)      # a box stands on its place
                made.add("sphere", "#808080", tuple(ball), size, roughness=.9)
            else:
                made.add("sphere", "#808080", (-2, 0, .5), .5, roughness=.9)
            _, _, shade = rendered(made, paths, subframes=4)
            return float(shade[49:80, 81:112].mean())     # with one ray a dot is all or nothing, so many are read

        round_lamp = dict(area_position=tuple(lamp), area_radius=radius)
        up = np.array((0., 0., 1.))
        sun = (np.cos(np.radians(3)), 0, np.sin(np.radians(3)))
        # A ball alone, at a dot where the middle of the lamp is level with the surface: half of it is below.
        centre = np.array((-2., 0., .5))
        to = lamp - centre
        side = np.array((0., 0., 1.)) - to * to[2] / (to @ to)
        n = (.5 * to / np.linalg.norm(to) ** 2) + side / np.linalg.norm(side) * np.sqrt(1 - .25 / (to @ to))
        n /= np.linalg.norm(n)
        # Many rays a subframe, and then two and one: none of them may be spent below the surface.
        for paths in (256, 8, 4):
            # Floor dots with the lamp low over them, one in the open and one with a ball in the way of part of it.
            for p, blocked in ((np.array((0., 2., 0.)), False), (np.array((1.5, 0., 0.)), True)):
                want, got = expected(p, up, blocked), seen(p, up, paths, **round_lamp)
                with self.subTest(paths=paths, blocked=blocked):
                    print(f"\n  {paths} paths: a floor under a round lamp sees {got:.3f} of the part above it, counted {want:.3f}", flush=True)
                    self.assertAlmostEqual(got, want, delta=.06)
            with self.subTest(paths=paths, at="edge of shade"):
                got = seen(centre + .5 * n, n, paths, floor=False, **round_lamp)
                print(f"\n  {paths} paths: the edge of shade on a ball sees {got:.3f} of the lamp above it", flush=True)
                self.assertGreater(got, .95)
            with self.subTest(paths=paths, at="low sun"):
                got = seen(np.array((0., 2., 0.)), up, paths, way=sun, softness=8)
                print(f"\n  {paths} paths: a floor under a low wide sun sees {got:.3f} of the part above it", flush=True)
                self.assertGreater(got, .95)

    def test_the_plants_of_a_garden_show_in_a_mirror_and_keep_their_shadows(self):
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((0, -5, 2), (0, 0, 1), 45)\n"
                "    s.light((1, -.3, 1), 3, ambient=.4)\n"
                "    s.floor('#b8b0a0', roughness=.8)\n"
                "    s.add('sphere', '#ffffff', (-1, 0, 1), .9, metallic=1, roughness=.02)\n")
        fern = "    s.plant('fern', (1.2, -.5, 0))\n"

        def drawn(text, **more):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "garden.py"
                path.write_text(text)
                plan, settings = resolve(dict(quality="high", subframes=4, **more), "render", "full", 192, 108, 24, 24)
                with Drawing(Script(str(path)), plan, settings, (192, 108), "full") as drawing:
                    picture, = drawing.pictures([0])
                    return np.asarray(picture, float)[..., :3], drawing.renderer.device

        looks = {}
        for name, more in (("high", {}), ("rays", dict(lighting="paths", paths=64))):
            (bare, _), (planted, device) = drawn(shot, **more), drawn(shot + fern, **more)
            looks[name] = bare, planted
        self.assertEqual((device["paths"], device["lighting_method"]), (64, "paths"))
        bare, planted = looks["rays"]
        mirrored = (planted[..., 1] - planted[..., 0] > 15) & (bare[..., 1] - bare[..., 0] < 5)
        self.assertGreater(int(mirrored[:, :96].sum()), 5, "the sphere shows the green of the fern")
        shade = [(bare - planted).mean(2)[:, 96:] for bare, planted in (looks["high"], looks["rays"])]
        under = shade[0] > 25
        self.assertGreater(int(under.sum()), 50, "the fern throws its shadow")
        self.assertGreater(float(shade[1][under].mean() / shade[0][under].mean()), .5)

    def test_rows_of_a_pose_are_the_same_in_pieces_of_any_size(self):
        from ashen_core.paths import engine
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((0, -5, 2), (0, 0, 1), 45)\n"
                "    s.light((1, -.3, 1), 3, ambient=.4)\n"
                "    s.floor('#b8b0a0', roughness=.8)\n"
                "    s.plant('fern', (1.2, -.5, 0))\n"
                "    s.plant('oak', (-1.5, 1, 0))\n")
        real, same = engine.rows, []

        def both(geometry):
            made = []
            for size in (10**9, 997):
                pieces = lambda n: [slice(i, min(i + size, n)) for i in range(0, n, size)]
                with mock.patch.object(engine, "batches", pieces):
                    made.append(real(geometry))
            same.append(all(a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in zip(*map(
                lambda one: [np.asarray(q) for q in one], made))))
            return made[0]

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(engine, "rows", both):
            path = Path(folder) / "plants.py"
            path.write_text(shot)
            plan, settings = resolve(dict(quality="high", subframes=2, lighting="paths", paths=2), "render", "full", 96, 54, 24, 24)
            with Drawing(Script(str(path)), plan, settings, (96, 54), "full") as drawing:
                list(drawing.pictures([0]))
        self.assertTrue(same)
        self.assertTrue(all(same))

    def test_rays_take_the_bark_and_leaves_of_a_plant_for_no_metal(self):
        """Where others keep metal, a plant keeps where a point lies along a leaf or its bark, and its bark is
        coloured by the shader. Read as they stand, trunks came out as white mirrors and leaves gave back little."""
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        from ashen_core.paths import engine
        shot = ("DURATION = 1\ndef build(s, t):\n"
                "    s.camera((0, -5, 2), (0, 0, 1), 45)\n"
                "    s.light((1, -.3, 1), 3, ambient=.4)\n"
                "    s.floor('#b8b0a0', roughness=.8)\n"
                "    s.plant('birch', (1.5, -1, 0))\n")
        taken, real = [], engine.rows

        def watched(geometry):
            made = real(geometry)
            plant = np.repeat(engine._plants(geometry), geometry.sizes)
            index = geometry.index if geometry.index is not None else np.arange(len(geometry.vertices))
            own = np.unique(index[:len(plant)][plant[:len(index)]])
            taken.append((made[0][own, 3].copy(), made[1][own, :3].copy(), geometry.vertices[own, 11].copy()))
            return made

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(engine, "rows", watched):
            path = Path(folder) / "birch.py"
            path.write_text(shot)
            plan, settings = resolve(dict(quality="high", subframes=4, lighting="paths", paths=4), "render", "full",
                                     192, 108, 24, 24)
            with Drawing(Script(str(path)), plan, settings, (192, 108), "full") as drawing:
                list(drawing.pictures([0]))
                self.assertEqual(drawing.renderer.device["paths"], 4)
        metal, colour, code = taken[-1]
        self.assertEqual(float(metal.max()), 0)
        bark = code >= 32
        self.assertGreater(int(bark.sum()), 100)
        self.assertLess(float(np.median(colour[bark].mean(1))), .8, "bark has the colour of its recipe, not white")

    def test_a_towns_lamps_and_signs_shine_for_rays(self):
        from ashen_core.paths.engine import _town
        # Points of a road, a lamp, a sign with a strength of its own, the tail light of a car and a car that drives.
        positions, colours, points = np.ones((5, 4), "f4"), np.full((5, 4), .5, "f4"), np.zeros((5, 20), "f4")
        colours[:, 3] = 0
        points[:, 11] = 0, 8 / 128, 9 / 128, (13 + (6 << 7)) / 128, -20
        points[2, 9] = -2.5
        _town(positions, colours, points, np.arange(5))
        self.assertEqual(positions[:, 3].tolist(), [0] * 5)
        np.testing.assert_allclose(colours[:, 3], (0, -7, -2.5, -3.2, 0), rtol=1e-6)
        np.testing.assert_allclose(colours[3, :3], (1, .018, .006), rtol=1e-6)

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
            one = stage(((0, -3, 2.2), (0, 0, 0), 40), way=(0, -.6, .8), ambient=0)      # the sun alone: rays add their own sky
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
        self.redden(lambda made: made.sculpt(white, (0, 0, 0)), (("skin", SKIN, 200), ("cloth", CLOTH, 500), ("eyes", EYE, 4)))

    def redden(self, person, parts):
        redness = []
        for wall in ("#e01010", "#d8d8d8"):
            made = stage(((0, -1.9, 1.5), (0, 0, 1.3), 35), way=(.6, -.5, .6), power=2)
            made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
            made.add("box", wall, (-.45, 0, .5), (.06, 1.2, 1.2), roughness=.9)
            person(made)
            kinds, light = surfaces(made)
            for name, kind, least in parts:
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

    def test_the_white_of_an_eye_stands_to_the_skin_under_it_as_in_high(self):
        """Rays cut the shade of the lids and of the nose across the eyeball with an edge of their own, over the shade
        the maps draw softly: a hard bright patch on the white of a shaded eye, or an eye far lighter than its face."""
        for name, light in (("studio", STUDIO), ("side", SIDE), ("soft", SOFT)):
            high, paths, kinds = beside_high(eye_close_up(light), size=(480, 320))
            core = ~grown(kinds != EYE, 4)
            white = core & (high > np.percentile(high[core], 60))
            ys, xs = np.nonzero(kinds == EYE)
            skin = (kinds == SKIN) & ~grown(kinds == EYE, 10)                   # the cheek right under the eye
            skin[:ys.max() + 10] = False
            skin[:, :xs.min()] = False
            skin[:, xs.max():] = False
            stands = [float(picture[white].mean() / np.median(picture[skin])) for picture in (high, paths)]
            steps = [float(np.percentile((np.abs(np.diff(picture, axis=0))[:, :-1]
                                          + np.abs(np.diff(picture, axis=1))[:-1])[core[:-1, :-1]], 99))
                     for picture in (high, paths)]
            print(f"\n  {name}: the white of the eye over the skin under it, High and paths {stands[0]:.2f} and {stands[1]:.2f};"
                  f" the sharpest steps on it {steps[0]:.3f} and {steps[1]:.3f}", flush=True)
            with self.subTest(name):
                self.assertLess(abs(stands[1] / stands[0] - 1), .17)
                self.assertLess(steps[1], 1.15 * steps[0])

    def test_what_is_held_before_an_eye_shades_it(self):
        """The peak of a cap a few centimetres before an eye shades it as it shades the skin: light round an eye passes
        the face about it by, and nothing else."""
        shown = []
        for peak in (False, True):
            made = eye_close_up(SOFT)
            if peak:
                x, _, z = EYES["right"]
                made.add("box", "#26262c", (x + .01, -.122, z + .023), (.11, .07, .004), roughness=.8)
            _, paths, kinds = beside_high(made, size=(480, 320))
            shown.append((paths, kinds))
        (open_, kinds), (shaded_, _) = shown
        core = ~grown(kinds != EYE, 4)
        white = core & (open_ > np.percentile(open_[core], 60))
        ys, xs = np.nonzero(kinds == EYE)
        skin = (kinds == SKIN) & ~grown(kinds == EYE, 10)
        skin[:ys.max() + 10] = False
        skin[:, :xs.min()] = False
        skin[:, xs.max():] = False
        eye = float(shaded_[white].mean() / open_[white].mean())
        face = float(np.median(shaded_[skin]) / np.median(open_[skin]))
        print(f"\n  under the peak of a cap the white of an eye keeps {eye:.2f} of its light and the skin under it {face:.2f}",
              flush=True)
        self.assertLess(eye, 1.7 * face)

    def test_a_lamp_reaches_the_teeth_as_in_high(self):
        """A lamp reaches paths as a lamp and not as the sun. Its way onto the teeth led through the lips."""
        made = bust(direction=(-.2, -.75, .62), power=0, ambient=.5)
        made.lamp((-.55, -.75, 1.9), "#fff4e8", 1.5, radius=.12)
        high, paths, kinds = beside_high(made)
        mouth = kinds == MOUTH
        self.assertGreater(int(mouth.sum()), 100)
        bright = [float(np.percentile(picture[mouth], 75)) for picture in (high, paths)]
        print(f"\n  the teeth under a lamp, High and paths {bright[0]:.3f} and {bright[1]:.3f}", flush=True)
        self.assertGreater(bright[1], .5 * bright[0])
        self.assertLess(bright[1], 2 * bright[0])

    def test_the_area_light_of_a_shot_reaches_the_teeth(self):
        """An area light takes the place of the sun and is not one of the lamps of a shot. Paths take it for a lamp,
        which their way leaves to core.glsl on the teeth."""
        made = bust(direction=(-.2, -.75, .62), power=2.5, color=(1, .96, .92), ambient=.5,
                    area_position=(-.55, -.75, 1.9), area_radius=.12)
        high, paths, kinds = beside_high(made)
        mouth = kinds == MOUTH
        self.assertGreater(int(mouth.sum()), 100)
        bright = [float(np.percentile(picture[mouth], 75)) for picture in (high, paths)]
        print(f"\n  the teeth under an area light, High and paths {bright[0]:.3f} and {bright[1]:.3f}", flush=True)
        self.assertGreater(bright[1], .85 * bright[0])         # without the area light they had .6 of it
        self.assertLess(bright[1], 1.6 * bright[0])

    def test_a_person_without_a_sun_is_lit_by_the_ambient_of_the_shot(self):
        """A shot without a sun is lit by its ambient alone. Paths took the sky as bright as it shows, whatever the
        ambient said, and a person in it stood out dark."""
        made = stage(((.5, -3.0, 1.6), (0, 0, 1.0), 38), power=0, ambient=1.4)
        made.add("box", "#8a847a", (0, 0, -.05), (8, 8, .1), roughness=.8)
        made.person((0, 0, 0), color="#7a2c2c", seed=3)
        _, paths, kinds = beside_high(made)
        # High as a shot is drawn with it, with the shade of the screen passes, which the light from all around needs.
        image, _, _ = rendered(made, size=(480, 270), lighting="gi")
        high = (image / 255) ** 2.2 @ (.2126, .7152, .0722)
        for name, kind in (("clothes", CLOTH), ("skin", SKIN)):
            bright = [float(np.median(picture[kinds == kind])) for picture in (high, paths)]
            print(f"\n  {name} without a sun, High and paths {bright[0]:.3f} and {bright[1]:.3f}", flush=True)
            with self.subTest(name):
                self.assertGreater(bright[1], .6 * bright[0])          # without the ambient they had a third of it
                self.assertLess(bright[1], 1.35 * bright[0])

    def test_a_floor_without_a_sun_takes_the_sky_of_the_shot(self):
        """Rays left such a floor the fill it was drawn with, a neutral grey several times as light. The Mac lights
        it by the sky of the shot, which turns it as blue as the zenith."""
        horizon, zenith = np.array((.6, .7, .7)), np.array((.1, .23, .36))
        # What pathSky of the Mac sends onto a flat open floor, each way weighed by how steeply it comes down.
        height = np.sqrt((np.arange(2000) + .5) / 2000)[:, None]
        sky = ((horizon + (zenith - horizon) * height ** .58) ** 2.2).mean(0)
        for ambient in (1.4, .5):
            made = stage(((0, -3, 1.6), (0, 0, 0), 38), power=0, ambient=ambient, horizon=tuple(horizon),
                         zenith=tuple(zenith))
            made.add("box", "#8a847a", (0, 0, -.05), (8, 8, .1), roughness=.8)
            image, _, _ = rendered(made, 64)
            floor = np.median(image[80:120, 60:130].reshape(-1, 3), 0)
            mac = (np.array((0x8a, 0x84, 0x7a)) / 255) ** 2.2 * sky * ambient / .39
            print(f"\n  a floor without a sun at ambient {ambient}: {floor}, by the Mac's sky {(255 * mac ** (1 / 2.2)).round()}",
                  flush=True)
            with self.subTest(ambient=ambient):
                self.assertLess(float(np.abs(floor - 255 * mac ** (1 / 2.2)).max()), 6)

    def test_a_mirror_shows_a_floor_without_a_sun_as_it_is_beside_it(self):
        """What the picture showed of the floor still had the grey fill it was drawn with, and a mirror showed that
        while the floor stayed in the picture."""
        def floor_in_the_ball(fov):
            made = stage(((0, -4, 1.9), (0, 0, .5), fov), power=0, ambient=1.4)
            made.add("box", "#8a847a", (0, 0, -.05), (8, 8, .1), roughness=.8)
            made.add("sphere", "#d8d8d8", (0, 0, .5), .5, metallic=1, roughness=.02)
            image, _, _ = rendered(made, 64, size=(480, 360))
            # The same part of the ball, low in it, however wide the lens is.
            scale = np.tan(np.radians(19)) / np.tan(np.radians(fov / 2))
            ys = [round(180 + (y - 180) * scale) for y in (196, 214)]
            xs = [round(240 + (x - 240) * scale) for x in (226, 254)]
            return np.median(image[ys[0]:ys[1], xs[0]:xs[1]].reshape(-1, 3), 0)
        # The narrow lens sees the ball and none of the floor that stands in this part of it.
        shown, unseen = floor_in_the_ball(38), floor_in_the_ball(14)
        print(f"\n  a floor without a sun in a mirror ball, in the picture {shown} and out of it {unseen}", flush=True)
        self.assertLess(float(np.abs(shown - unseen).max()), 6)

    def test_a_floor_under_a_sun_takes_the_sky_of_the_shot(self):
        """With a sun the floor kept the grey fill it was drawn with wherever a ray met nothing, paler and greyer
        than the Mac, which adds the sky of the shot to what the sun gives."""
        horizon, zenith = np.array((.55, .6, .7)), np.array((.2, .33, .6))
        height = np.sqrt((np.arange(2000) + .5) / 2000)[:, None]
        sky = ((horizon + (zenith - horizon) * height ** .58) ** 2.2).mean(0)
        albedo = (np.array((0x8a, 0x84, 0x7a)) / 255) ** 2.2
        def floor(power, ambient):
            made = stage(((0, -3, 1.6), (0, 0, 0), 38), power=power, ambient=ambient, horizon=tuple(horizon),
                         zenith=tuple(zenith))
            made.add("box", "#8a847a", (0, 0, -.05), (8, 8, .1), roughness=.8)
            image, _, _ = rendered(made, 64)
            return np.median(image[80:120, 60:130].reshape(-1, 3), 0)
        for power in (.5, 1):
            sun = (floor(power, 0) / 255) ** 2.2         # what the sun alone gives: at no ambient the sky lights nothing
            mac = 255 * (sun + albedo * sky * 1.4 / .39) ** (1 / 2.2)
            shown = floor(power, 1.4)
            print(f"\n  a floor under a sun of {power}: {shown}, the sun and the Mac's sky {mac.round()}", flush=True)
            with self.subTest(power=power):
                self.assertLess(float(np.abs(shown - mac).max()), 6)

    def test_a_floor_under_a_roof_takes_the_sky_only_by_way_of_the_paths(self):
        # What a ray met was lit as if it stood in the open, so a floor under a roof took the sky from all it saw: in a
        # room open at one side 157/153/146 where many paths over the same boxes give 84/85/87, and under a table
        # 138/128/130 where they give 111/117/127.
        bright = dict(ambient=1.4, horizon=(.9, .9, .9), zenith=(.5, .65, .9))
        room = (((0, 0, 2.6), (4.4, 4.4, .2), "#c8c4bc"), ((2.1, 0, 0), (.2, 4.4, 2.6), "#c8c4bc"),
                ((-2.1, 0, 0), (.2, 4.4, 2.6), "#c8c4bc"), ((0, 2.1, 0), (4, .2, 2.6), "#c8c4bc"))
        table = (((0, 0, .72), (1.8, 1.4, .06), "#8a6238"),
                 *(((x, y, 0), (.08, .08, .72), "#8a6238") for x in (-.8, .8) for y in (-.6, .6)))
        for name, boxes, eye, spot, paths_give in (("roof", room, (0, -6.5, 1.7), (0, .3, 0), (84, 85, 87)),
                                                   ("table", table, (0, -3.6, 1.1), (0, 0, 0), (111, 117, 127))):
            with self.subTest(name):
                made = stage((eye, spot, 40), **bright)
                for at, size, colour in (((0, 0, -.2), (12, 12, .2), "#8a847a"), *boxes):
                    made.add("box", colour, at, size, roughness=.9)
                image, _, _ = rendered(made, 96, size=(240, 136))
                floor_ = np.median(image[65:72, 117:124].reshape(-1, 3), 0)       # the spot, in the middle of the picture
                print(f"\n  the floor under the {name} {floor_.astype(int).tolist()}, "
                      f"by many paths {list(paths_give)}", flush=True)
                self.assertLess(float(np.abs(floor_ - paths_give).max()), 6)

    def test_a_closed_room_takes_no_light_of_the_sky(self):
        """What a ray hit took the sky of the shot as if it stood in the open, and a room with no way in was lit
        by it, as were the walls a mirror showed. The Mac follows the path on, and it never gets out."""
        def closed(ball):
            made = stage(((0, -1.6, 1.4), (0, 1, 1.0), 60), power=1, ambient=1.4)
            # A box stands on the point it is put at.
            for at, size in (((0, 0, -.2), (4.4, 4.4, .2)), ((0, 0, 2.6), (4.4, 4.4, .2)), ((-2.1, 0, -.05), (.2, 4.4, 2.7)),
                             ((2.1, 0, -.05), (.2, 4.4, 2.7)), ((0, 2.1, -.05), (4.4, .2, 2.7)),
                             ((0, -2.1, -.05), (4.4, .2, 2.7))):
                made.add("box", "#c8c4bc", at, size, roughness=.9)
            if ball:
                made.add("sphere", "#d8d8d8", (.5, .4, .9), .35, metallic=1, roughness=.03)
            image, _, _ = rendered(made, 64, size=(160, 120))
            return image
        lit = float(np.percentile(closed(False), 95))
        shown = float(np.percentile(closed(True)[62:78, 98:114], 95))       # the middle of the ball
        print(f"\n  a closed room without a lamp {lit:.0f} of 255, a mirror ball in it {shown:.0f}", flush=True)
        self.assertLess(lit, 12)
        self.assertLess(shown, 12)

    def test_a_sun_that_fades_out_draws_no_step(self):
        """The sky of the shot lit only where the sun had no power at all, and the floor jumped on the last step of a
        sun that faded out."""
        floors = {}
        for power in (.1, .03, .01, 0):
            made = stage(((0, -3, 1.6), (0, 0, 0), 38), power=power, ambient=1.4)
            made.add("box", "#8a847a", (0, 0, -.05), (8, 8, .1), roughness=.8)
            image, _, _ = rendered(made, 64)
            floors[power] = np.median(image[80:120, 60:130].reshape(-1, 3), 0)
        print("\n  a floor by the power of a fading sun " + ", ".join(f"{p}: {v}" for p, v in floors.items()), flush=True)
        self.assertLess(float(np.abs(floors[.01] - floors[0]).max()), 3)
        self.assertLess(float(np.abs(floors[.03] - floors[.01]).max()), 6)
        self.assertLess(float(np.abs(floors[.1] - floors[.03]).max()), 25)

    def test_a_person_on_nothing_is_lit_from_below_by_the_horizon(self):
        """Without a sky of a place the Mac's sky goes on below, in the colour of its horizon, whatever the sun
        gives. Paths met a dim ground there."""
        for power, least in ((0, .25), (.5, .28)):       # with a ground below it had .20 and .24
            made = stage(((.5, -3.0, 1.6), (0, 0, 1.0), 38), power=power, ambient=1.4, horizon=(.6, .6, .6),
                         zenith=(.6, .6, .6))
            made.person((0, 0, 0), color="#d8d8d8", seed=3)
            _, paths, kinds = beside_high(made)
            skin = float(np.median(paths[kinds == SKIN]))
            print(f"\n  skin on nothing under a sky of one colour and a sun of {power}: {skin:.3f}", flush=True)
            with self.subTest(power=power):
                self.assertGreater(skin, least)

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

    def test_the_sun_draws_no_bright_lines_between_teeth(self):
        """Paths from a groove between teeth met sunlit places inside the mouth and drew the groove as a golden line."""
        from studio import sculpture
        from studio.later import finish
        person, at = sculpture.PERSON, (-.0875, -.1, 1.48)
        made = stage(((at[0], at[1] - .5, at[2] + .03), at, 7.5))
        made.light(**dict(SIDE, horizon=(.55, .6, .7), zenith=(.2, .33, .6), fog=0))
        made.sculpt({"measures": {**person["measures"], "smile": 1.0, "open": .7}, "parts": person["parts"]}, (0, 0, 0))
        finish(made.scene.objects, made.meshes)
        high, paths, kinds = beside_high(made, size=(720, 450))
        core = ~grown(kinds != 5, 2)
        lines = [float(np.percentile(np.clip(picture - np.maximum(np.roll(picture, 3, 1), np.roll(picture, -3, 1)), 0, None)[core],
                                     99.8)) for picture in (high, paths)]
        print(f"\n  the brightest thin lines on the teeth, High and paths {lines[0]:.3f} and {lines[1]:.3f}", flush=True)
        self.assertLess(lines[1], .03)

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

    def test_paths_light_the_skin_and_clothes_of_a_dressed_person(self):
        self.redden(lambda made: made.person((0, 0, 0), color="#d8d8d8"), (("skin", SKIN, 200), ("cloth", CLOTH, 500)))
        # The eyes keep the light they are drawn with, and so does an open mouth: it is open behind, so a path from it
        # would find the sky.
        kinds, _ = surfaces(person_on_floor(sculpted=False, camera=((0, -.7, 1.6), (0, 0, 1.58), 24), mouth=[1, 0, 1, .3]))
        self.assertGreater(int((kinds == SKIN).sum()), 5000)
        self.assertFalse(np.isin(kinds, (EYE, MOUTH)).any())

    def test_an_animal_of_the_kit_is_lit_by_rays_as_other_things(self):
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        text = """DURATION = 1
def build(s, t):
    s.light(time=14)
    s.person((0, 0, 0), rig="dog", heading=60)
    s.camera((.4, -2, .8), (0, 0, .35), 40)
"""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/"dog.py").write_text(text)
            plan, settings = resolve(dict(quality="high", subframes=2, lighting="paths", paths=16), "render", "full",
                                     *CLOSE["size"], 24, 24)
            with Drawing(Script(str(Path(folder)/"dog.py")), plan, settings, CLOSE["size"], "full") as drawing:
                picture, = drawing.pictures([.5])
                self.assertEqual(drawing.renderer.device["paths"], 16)
                kinds = np.rint(np.frombuffer(drawing.renderer._along.figures.textures[1].read(), "f4").reshape(-1, 4)[:, 3])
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

    def test_a_dressed_face_close_up_has_no_dots_under_a_wide_sun(self):
        # The same on a person of Stage.person, whose skin paths follow as well: a few paths that ran into a
        # second sun left bright and orange dots by the nose, the lips and the eyes.
        def face(paths):
            made = person_on_floor(sculpted=False, camera=((-.22, -.72, 1.66), (0, 0, 1.6), 24), seed=11, skin="#5a3a2a", cut="none")
            made.light(time=16, softness=4)
            from studio.later import finish
            finish(made.scene.objects, made.meshes)      # as a shot does: the lips are measured on the made mesh
            return rendered(made, paths, size=(240, 240), subframes=8)[0].astype(float)
        noisy, settled = face(64), face(1024)
        off = float(np.sqrt(((noisy - settled)[50:190, 60:180] ** 2).mean()))
        print(f"\n  a dressed face, 64 paths against 1024: {off:.2f} of 255", flush=True)
        self.assertLess(off, 4)

    def test_the_sun_stands_once_in_the_sky_that_paths_bounce_into(self):
        # Paths ask the sun themselves. With a second one in the sky around, its light counted twice, and the
        # few paths that ran into it stood out on a face as bright dots.
        from ashen_core.paths.pathtracer import PathTracer
        handed, real = [], PathTracer.sky
        def kept(tracer, picture, shiny=None):
            handed.append(picture[..., :3] @ (0.2126, 0.7152, 0.0722))
            return real(tracer, picture, shiny)
        def face(paths):
            made = person_on_floor(camera=((0, -.9, 1.1), (0, 0, 1.04), 25))      # the head stands about a metre up
            made.light(time=16, softness=4)
            with mock.patch.object(PathTracer, "sky", kept):
                return rendered(made, paths, size=(240, 240), subframes=8)[0].astype(float)
        noisy, settled = face(64), face(1024)
        off = float(np.sqrt(((noisy - settled)[40:200, 60:180] ** 2).mean()))
        lit = [sky for sky in handed if sky.max() > 0]          # a tracer starts with an empty one
        self.assertTrue(lit)
        brightest = max(float(sky.max() / np.median(sky)) for sky in lit)
        print(f"\n  the sky around, brightest over middle: {brightest:.0f}; a face, 64 paths against 1024: {off:.2f} of 255", flush=True)
        self.assertLess(brightest, 30)
        self.assertLess(off, 2.5)

    def test_clouds_and_water_take_the_sun_from_a_path_lit_person(self):
        """Paths light a figure by the sun that reaches its place, which the sky says for every place."""
        light = {}
        for x, clouds, water in ((0, 0, 0), (0, .6, 0), (900, .6, 0), (0, 0, 3)):
            made = stage(((x, -1.9, 1.5), (x, 0, 1.3), 35))
            made.light(time=12, clouds=clouds, water=water or None)
            made.add("box", "#8c8478", (x, 0, -.05), (8, 8, .1), roughness=.8)
            made.sculpt(SCULPTED, (x, 0, 0))
            kinds, lit = surfaces(made)
            light[x, clouds, water] = lit[kinds == CLOTH].mean(0)
            from ashen_core import Renderer
            self.assertIsNone(Renderer.shot_reason([(0, made.scene)]))
        shaded = float(light[900, .6, 0].sum() / light[0, .6, 0].sum())
        blue = [float(light[0, 0, water][2] / light[0, 0, water][0]) for water in (0, 3)]
        print(f"\n  the shirt under a cloud {shaded:.2f} of that in the sun, blue over red {blue[0]:.2f} dry "
              f"and {blue[1]:.2f} under water", flush=True)
        self.assertLess(shaded, .85)
        self.assertGreater(blue[1], 1.15 * blue[0])

    def test_glass_smoke_and_light_stay_over_a_person_that_paths_light(self):
        from ashen_core import Renderer
        # A pane before the left half of the figure, and what hangs in the air before it.
        pane = lambda made: made.add("box", "#ff9060", (-.35, -.5, 1.0), (.7, .03, 2.0), transmission=.9, roughness=.02)
        def smoke(made):
            from studio.environment import Weather
            made.add(Weather(dict(shape="smoke", seed=3)).at(1.5, (0, 0), 1.0), "#f0f0f0", (.05, -.45, .6), 1.2)
        glow = lambda made: made.add("sphere", "#806020", (-.05, -.5, 1.25), .3, light=True)
        for name, add in (("glass", pane), ("smoke", smoke), ("light", glow)):
            made, bare = person_on_floor(), person_on_floor()
            add(made)
            with self.subTest(name):
                self.assertIsNone(Renderer.shot_reason([(0, made.scene)]))
                before, _, _ = rendered(made, **CLOSE)
                after, device, _ = rendered(made, 16, **CLOSE)
                self.assertEqual(device["paths"], 16)
                plain, _, _ = rendered(bare, **CLOSE)
                lit, _, _ = rendered(bare, 16, **CLOSE)
                # Where it changes the picture without rays, it changes the one with them about as much.
                covered = np.abs(before - plain).sum(2) > 30
                self.assertGreater(int(covered.sum()), 100)
                shown = np.abs(after - lit).sum(2)[covered].mean()
                self.assertGreater(shown, .6 * np.abs(before - plain).sum(2)[covered].mean())

    def test_smoke_over_a_person_that_paths_light_hides_them_as_it_hides_all_else(self):
        """What smoke changed in the picture was added to the figure of the paths. Where paths light a figure otherwise
        than the picture under the smoke has it, the figure showed through smoke that hides it."""
        from ashen_core import Renderer
        from ashen_core.paths.figures import Figures
        from studio.environment import Weather
        # Paths are made to find a fifth of the light on the figure, so that they light it far otherwise than anything
        # else does, as they may in a dark room.
        found = Figures.picture
        def dimmed(self, main, paths):
            image = found(self, main, paths)
            dots = np.frombuffer(image.read(), "f4").reshape(-1, 4) * (.2, .2, .2, 1)
            image.write(dots.astype("f4").tobytes())
            return image
        def smoke(puffs):
            return lambda made: [made.add(Weather(dict(shape="smoke", seed=3 + k)).at(1.5, (0, 0), 1.0), "#f0f0f0",
                                          (.05 + .03 * (k % 3 - 1), -.45 - .02 * k, .6), 1.2) for k in range(puffs)]
        def glow(y):
            return lambda made: (smoke(2)(made), made.add("sphere", "#604018", (-.07, y, 1.3), .09, light=True))
        def scene(add, shade, air):
            made = stage(((0, -1.9, 1.5), (0, 0, 1.3), 35), power=0, ambient=.8, air=air)
            made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
            made.lamp((1.4, -1.2, 2.2), power=.25)
            parts = {name: dict(part, color=shade) if "color" in part else part
                     for name, part in SCULPTED["parts"].items()}
            made.sculpt({"parts": parts}, (0, 0, 0))
            add(made)
            return made
        plain = lambda made: None
        # A shot's own air, which takes of the picture and puts light of its own over it.
        source = (Path(__file__).resolve().parents[1] / "core.glsl").read_text()
        start, end = (source.index(mark, source.index("//// air.frag")) for mark in ("void main() {", "\n//// integrate.frag"))
        own = source[:start] + """void main() {
            vec4 c = texelFetch(litMap, ivec2(gl_FragCoord.xy), 0);
            fragColor = vec4(c.rgb * .7 + .01, c.a);
        }
""" + source[end:]
        cases = (("thin smoke", smoke(1), 0, None), ("thick smoke", smoke(8), 0, None),
                 ("smoke before a glow", glow(-.2), 0, None), ("a glow before smoke", glow(-1.0), 0, None),
                 ("thick smoke in air", smoke(8), 1, None), ("smoke and a glow in air", glow(-1.0), 1, None),
                 ("thick smoke in a shot's own air", smoke(8), 1, own),
                 ("smoke and a glow in a shot's own air", glow(-.2), 1, own))
        for name, add, air, code in cases:
            with self.subTest(name):
                look = dict(CLOSE, source=code) if code else CLOSE
                linear = lambda what, shade, paths=0: (rendered(scene(what, shade, air), paths, **look)[0] / 255.) ** 2.2
                bright, dark, hung, unlit = (linear(plain, "#e0e0e0"), linear(plain, "#101010"),
                                             linear(add, "#e0e0e0"), linear(add, "#101010"))
                with mock.patch.object(Figures, "picture", dimmed):
                    traced, hung_traced = linear(plain, "#e0e0e0", 48), linear(add, "#e0e0e0", 48)
                # Of what stands behind, the smoke lets so much through; all else it adds is its own.
                told = (bright - dark).sum(2) > .06
                through = np.clip((hung - unlit).sum(2) / np.maximum((bright - dark).sum(2), 1e-6), 0, 1)[..., None]
                right = through * traced + np.maximum(hung - through * bright, 0)
                with Renderer(*CLOSE["size"], 1024, 1, lighting="raster", subframes=4, bloom=0, paths=16) as renderer:
                    renderer.render(scene(plain, "#e0e0e0", air).scene, scene(plain, "#e0e0e0", air).view)
                    kinds = np.frombuffer(renderer._along.figures.textures[1].read(), "f4")
                figure = np.rint(kinds.reshape(*CLOSE["size"][::-1], 4)[::-1, :, 3]) >= 2
                inner = figure & told
                for axis in (0, 1):
                    for step in (-2, 2):
                        inner &= np.roll(figure, step, axis)
                shown = lambda image: image ** (1 / 2.2) * 255
                off = np.abs(shown(hung_traced) - shown(right))[inner].max(1)
                print(f"\n  {name}: {int(inner.sum())} dots of the figure, smoke lets {through[inner].mean():.2f} "
                      f"through; off from the right mix by {off.mean():.1f} on average, {np.percentile(off, 99):.0f} "
                      f"at the worst hundredth", flush=True)
                self.assertGreater(int(inner.sum()), 400)
                self.assertGreater(float(np.abs(shown(traced) - shown(bright))[inner].mean()), 15)   # paths differ
                self.assertLess(float(off.mean()), 2.5)
                self.assertLess(float(np.percentile(off, 99)), 9)

    def test_glass_in_the_way_of_the_sun_colours_a_person_as_without_rays(self):
        # Rays pass glass by, and the sun came to skin as if none stood in its way.
        def skin(way, paths, *panes, power=.7):
            made = in_the_sun(way, power)
            for of in panes:
                glass_overhead(made, way, **of)
            return rendered(made, paths, **CLOSE)[0]
        def sun_alone(way, paths, lit, panes):
            # What the sun gives of skin's linear light: the picture with it, less the one without.
            on, off = (np.median((skin(way, paths, *panes, power=power)[lit] / 255.) ** 2.2, 0) for power in (.7, 0))
            return on - off
        coloured, clear = dict(tint="#ff8060"), dict(tint="#ffffff", transmission=1)
        cases = (("one coloured", [coloured]), ("two coloured", [coloured, dict(coloured, height=2.4)]),
                 ("one white", [dict(tint="#ffffff")]), ("one black", [dict(tint="#000000")]))
        for name, way in (("high", (0, -.4, .92)), ("slanting", (-.6, -.5, .62))):
            bare = skin(way, 24)
            lit = sunlit_skin(way, skin(way, 0))
            self.assertGreater(int(lit.sum()), 300)
            for case, panes in cases:
                with self.subTest(sun=name, panes=case):
                    # Against panes that let all the light through, which stand where these do.
                    through = [dict(clear, height=2.1 + .3 * k) for k in range(len(panes))]
                    drawn, traced = (sun_alone(way, paths, lit, panes) / sun_alone(way, paths, lit, through)
                                     for paths in (0, 24))
                    print(f"\n  sun {name}, {case}: skin keeps of the sun without rays {drawn.round(2)}, "
                          f"with them {traced.round(2)}", flush=True)
                    self.assertLess(float(drawn.min()), .9)       # the glass is in the way
                    self.assertLess(float(np.abs(traced - drawn).max()), .08)
            with self.subTest(sun=name, glass="lets all through"):
                self.assertLessEqual(int(np.abs(skin(way, 24, clear) - bare)[lit].max()), 1)
            with self.subTest(sun=name, glass="beside the way to the sun"):
                aside = skin(way, 24, dict(coloured, size=.6, aside=1.8 if way[0] >= 0 else -1.8))
                self.assertLessEqual(int(np.abs(aside - bare)[lit].max()), 1)

    def test_the_edge_of_a_glass_shadow_crosses_a_face_as_without_rays(self):
        way = (0, -.4, .92)
        def face(paths, tint, transmission, power):
            made = in_the_sun(way, power)      # the edge of the pane stands over the middle of the face
            made.add("box", tint, (-.6, way[1] * .6, 2.1), (1.2, 1.2, .02), roughness=.02, transmission=transmission)
            return (rendered(made, paths, **CLOSE)[0][..., 1] / 255.) ** 2.2
        lit = sunlit_skin(way, rendered(in_the_sun(way), **CLOSE)[0])
        columns = np.flatnonzero(lit.sum(0) > 8)
        shares = {}
        for paths in (0, 32):
            under, free = (face(paths, tint, through, .7) - face(paths, tint, through, 0)
                           for tint, through in (("#ff8060", .9), ("#ffffff", 1)))
            kept = under / np.maximum(free, 1e-3)
            shares[paths] = np.array([np.median(kept[lit[:, x], x]) for x in columns])
        print(f"\n  the green of the sun kept across the face, without rays {shares[0].min():.2f} to "
              f"{shares[0].max():.2f}, with them {shares[32].min():.2f} to {shares[32].max():.2f}, furthest apart "
              f"{np.abs(shares[32] - shares[0]).max():.2f}", flush=True)
        self.assertGreater(float(shares[0].max() - shares[0].min()), .3)     # the edge is in the face
        self.assertLess(float(np.abs(shares[32] - shares[0]).max()), .1)

    def test_a_person_behind_glass_in_a_roofed_room_goes_with_the_room(self):
        # The sun comes in through a coloured pane in the side wall, and a pane may stand before the camera. There the
        # figure is lit by rays as a thing, and must not stand out light in a room that is darker with them.
        way = (-.85, -.4, .34)
        def room(side=("#ff8060", .9), front=False, power=.7):
            made = stage(((0, -1.9, 1.5), (0, 0, 1.3), 35), way=way, power=power)
            made.add("box", "#8c8478", (0, 0, -.05), (8, 8, .1), roughness=.8)
            for at, size in (((0, .6, 2.4), (3.2, 3.0, .1)), ((0, 2.05, 0), (3.2, .1, 2.4)), ((1.55, .6, 0), (.1, 3.0, 2.4))):
                made.add("box", "#c8c4bc", at, size, roughness=.9)
            if side:
                made.add("box", side[0], (-1.55, .6, 0), (.02, 3.0, 2.4), roughness=.02, transmission=side[1])
            if front:
                made.add("box", "#e8f0f0", (0, -.75, 0), (1.6, .02, 2.2), roughness=.02, transmission=.95)
            made.sculpt(SCULPTED, (0, 0, 0))
            return made
        skin = surfaces(room(side=None))[0].reshape(CLOSE["size"][::-1])[::-1] == SKIN
        for step in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            skin &= np.roll(skin, *step)
        shares = {}
        for paths in (0, 32):
            sun = {}
            for name, side in (("coloured", ("#ff8060", .9)), ("clear", ("#ffffff", 1))):
                on, off = (rendered(room(side, power=power), paths, **CLOSE)[0].astype(float) for power in (.7, 0))
                if name == "clear" and not paths:
                    lit = skin & (on[..., 0] - off[..., 0] > 20)
                sun[name] = on, off
            part = [np.median((on[lit] / 255) ** 2.2, 0) - np.median((off[lit] / 255) ** 2.2, 0)
                    for on, off in (sun["coloured"], sun["clear"])]
            shares[paths] = part[0] / part[1]
        self.assertGreater(int(lit.sum()), 300)
        drawn, followed, behind = (np.median(rendered(room(front=front, power=0), paths, **CLOSE)[0][skin], 0)
                                   for front, paths in ((True, 0), (False, 32), (True, 32)))
        print(f"\n  in a roofed room skin keeps {shares[0].round(2).tolist()} of the sun through the pane without rays "
              f"and {shares[32].round(2).tolist()} with them; behind glass {drawn.astype(int).tolist()} without rays, "
              f"{behind.astype(int).tolist()} with them, {followed.astype(int).tolist()} with no glass before it",
              flush=True)
        self.assertLess(float(np.abs(shares[32] - shares[0]).max()), .1)
        self.assertLess(float(np.abs(behind - followed).max()), 12)
        self.assertLess(float((behind - drawn).max()), 0)

    def test_a_person_that_paths_cannot_follow_is_drawn_as_without_rays(self):
        from ashen_core import Renderer
        for look, said in ((dict(subframes=1), "more than one subframe"),):
            made = person_on_floor()
            look = dict(CLOSE, **look)
            with self.subTest(said):
                before, _, _ = rendered(made, **look)
                with self.assertWarnsRegex(UserWarning, said):
                    after, device, _ = rendered(made, 16, **look)
                self.assertTrue(device["paths"].startswith("not used"))
                np.testing.assert_array_equal(before, after)

    def test_a_person_among_plants_outside_a_town_is_said_to_be_one(self):
        from ashen_core import Renderer
        for sculpted in (True, False):
            made = person_on_floor(sculpted=sculpted)
            made.plant("fern", (1.2, -.5, 0))
            with self.subTest(sculpted=sculpted):
                self.assertIn("people among plants", Renderer.shot_reason([(0, made.scene)])[1])

    def test_scenes_that_rays_pass_by_are_said(self):
        made = stage()
        made.add("sphere", "#808080", (0, 0, .5), .5, shadow=False, traced=False)
        with self.assertWarnsRegex(UserWarning, "no surface"):
            _, device, _ = rendered(made, 16)
        self.assertTrue(device["paths"].startswith("not used"))

    def test_what_throws_a_shadow_is_met_by_rays(self):
        # A crowd is placed traced=False. Passed by, its shadows on all that rays light would be gone.
        from ashen_core import Renderer
        made = ball_on_floor(traced=False)
        self.assertIsNone(Renderer.shot_reason([(0, made.scene)]))
        _, device, seen = rendered(made, 16)
        _, _, plain = rendered(ball_on_floor(), 16)
        self.assertEqual((device["paths"], device["lighting_method"]), (16, "paths"))
        self.assertGreater(int((seen < .5).sum()), 20)
        np.testing.assert_allclose(seen, plain, atol=1e-3)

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
