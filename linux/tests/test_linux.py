"""Checks for the headless Linux backend. Run with ./run.sh test."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

LINUX = Path(__file__).resolve().parents[1]
ROOT = LINUX.parent
ORIGINAL = ROOT / "Ashen Core" / "src" / "ashen_core"


REFERENCE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import gl
gl.install()
import numpy as np
from ashen_core import Renderer
from ashen_core.examples import SCENES
with Renderer(320, 180) as r:
    np.save(sys.argv[3], r.render(*SCENES["meridian"](2.5)))
"""


def original_render(path):
    """Render with the untouched rc6 Core package in a separate interpreter."""
    import subprocess
    subprocess.run([sys.executable, "-I", "-B", "-c", REFERENCE, str(LINUX), str(ORIGINAL.parent), str(path)],
                   check=True)
    return np.load(path)


class Translation(unittest.TestCase):
    def test_metal_snippets(self):
        from studio.direct import metal_to_glsl
        text = metal_to_glsl("float3 bloom = 0; float2 q = in.position.xy; "
                             "float3 c = image.read(uint2(1,2)).rgb; half h = .5h; float4x4 m;")
        self.assertIn("vec3 bloom = vec3(0);", text)
        self.assertIn("vec2 q = fragIn.position.xy;", text)
        self.assertIn("imageRead(uvec2(1,2))", text)
        self.assertIn("float h = .5;", text)
        self.assertIn("mat4 m;", text)

    def test_glsl_hooks_win(self):
        from studio.direct import shader
        source = shader({"SKY": "sky = float3(1);", "GLSL_SKY": "sky = vec3(0.5);"})
        self.assertIn("sky = vec3(0.5);", source)
        self.assertNotIn("float3(1)", source)


class CoreRenderer(unittest.TestCase):
    def test_doctor(self):
        from ashen_core.cli import main
        self.assertEqual(main(["doctor"]), 0)

    def test_matches_original_renderer(self):
        """Meridian House looks as it did in rc6, but for what the Mac has since gained: softer shadow edges and metal that mirrors."""
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        with Renderer(320, 180) as linux:
            ours = linux.render(*SCENES["meridian"](2.5)).astype(float)
        with tempfile.TemporaryDirectory() as folder:
            theirs = original_render(Path(folder) / "rc6.npy").astype(float)
        self.assertEqual(ours.shape, (180, 320, 3))
        self.assertLess(np.abs(ours - theirs).mean(), 3)

    def test_reflection_and_samples(self):
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        scene, camera = SCENES["meridian"](1.0)
        with Renderer(64, 36, 256, samples=1) as r:
            single = r.render(scene, camera)
        with Renderer(64, 36, 256, samples=4) as r:
            multi = r.render(scene, camera)
            self.assertEqual(r.device["backend"], "OpenGL")
        self.assertGreater(np.ptp(single), 32)
        self.assertLess(np.abs(single.astype(float) - multi).mean(), 12)


class ShadowBatches(unittest.TestCase):
    def test_only_culled_casters_can_fill_gaps(self):
        from ashen_core.renderer import _runs
        sizes = np.array([3, 3, 3, 9, 3, 6, 3])
        starts = sizes.cumsum() - sizes
        visible = np.array([True, False, True, False, True, False, True])
        eligible = np.ones(7, bool)
        eligible[1] = False
        # The smallest gap is forbidden. Merge across the next smallest.
        self.assertEqual(_runs(visible, starts, sizes, 3, eligible), [(0, 3), (6, 3), (18, 12)])
        self.assertEqual(_runs(visible, starts, sizes, 1, eligible), [(0, 3), (6, 24)])
        self.assertEqual(_runs(visible, starts, sizes, 1, visible), _runs(visible, starts, sizes))

    def test_gap_boundaries_with_hidden_first_and_last_parts(self):
        from ashen_core.renderer import _runs
        sizes = np.full(15, 3)
        starts = sizes.cumsum() - sizes
        chosen = np.zeros(len(sizes), bool)
        chosen[[1, 2, 6, 9, 13]] = True
        eligible = np.ones_like(chosen)
        # The first and third gaps contain excluded parts. The middle
        # gap can be bridged, even with exclusions outside the draw.
        eligible[[0, 4, 12, 14]] = False
        self.assertEqual(_runs(chosen, starts, sizes, 1, eligible),
                         [(3, 6), (18, 12), (39, 3)])
        eligible[[4, 12]] = True
        self.assertEqual(_runs(chosen, starts, sizes, 1, eligible), [(3, 39)])

    def test_sun_maps_follow_emitter_and_shadow_settings(self):
        from ashen_core import Renderer
        token = object()

        def pose(power=2, radius=0):
            s = lighting_stage()
            s.light(power=power, area_radius=radius, area_position=(-2,-1,3), air=.75)
            s.lamp((.9,-.6,1.4), "#fb8533", 4)
            s.scene._static_token = token
            return s.scene, s.view

        lamp, area, sun = pose(0), pose(radius=.2), pose()
        sequence = [(lamp,lamp), (area,area), (lamp,sun), (sun,area), (sun,sun), (area,lamp)]
        source = (LINUX / "core.glsl").read_bytes()
        for mode in ("raster", "gi"):
            options = dict(lighting=mode, gi_samples=1, subframes=2)
            with self.subTest(mode=mode):
                with Renderer(97,55,128,1,source=source,**options) as full:
                    self.assertEqual(full.shadow.size, (256,256))
                    full._work = 1
                    reference = [full.expose(poses, 0.) for poses in sequence]
                with Renderer(97,55,128,1,**options) as r:
                    r._work = 1
                    r.render(*sun, shadows=False)
                    self.assertIsNone(r.shadow_target)
                    self.assertIsNone(r.lamp_maps)
                    atlas = None
                    for i, (poses, expected) in enumerate(zip(sequence, reference)):
                        np.testing.assert_array_equal(r.expose(poses, 0.), expected)
                        self.assertIsNotNone(r.lamp_maps)
                        if i < 2:
                            self.assertIsNone(r.shadow_target)
                        elif i == 2:
                            atlas = r.shadow_target
                            self.assertEqual(atlas.size, (384,128))
                        else:
                            self.assertIs(r.shadow_target, atlas)
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_sun_tiles_follow_camera_and_reuse_larger_layout(self):
        from ashen_core import Renderer
        s = lighting_stage()
        s.scene._static_token = object()
        s.light(air=.75, softness=0)
        poses = []
        for distance in (8, 4, 3, 2, 8, 1.5, 1, 4):
            s.camera((0,-distance,1.2), (0,.6,.4), 50)
            poses.append(s.view)
        source = (LINUX / "core.glsl").read_bytes()
        for mode in ("raster", "gi"):
            options = dict(lighting=mode, gi_samples=1, subframes=2)
            with self.subTest(mode=mode):
                with Renderer(160,90,128,1,source=source,**options) as full:
                    expected = [full.render(s.scene, camera) for camera in poses]
                with Renderer(160,90,128,1,**options) as r:
                    for i, camera in enumerate(poses):
                        actual = r.render(s.scene, camera)
                        shape = ((1,1),(2,1),(3,1),(3,1),(3,1),(3,1),(2,2),(2,2))[i]
                        self.assertEqual(r.shadow.size, tuple(128*n for n in shape))
                        self.assertEqual(r.slopes.size, r.shadow.size)
                        np.testing.assert_array_equal(actual, expected[i])
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_frozen_geometry_follows_moving_sun(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        token = object()
        poses = []
        for sign in (-1, 1):
            s = Stage(0, 1)
            s.camera((0, -7, 4), (0, 0, .5), 45)
            s.add("box", "#cccccc", (0, 0, -.1), (5, 5, .1))
            s.add("box", "#dd7111", (0, 0, .7), (.22, .22, .7))
            s.light(direction=(sign*1.5, -.8, 1), power=3, softness=0, ambient=.14)
            s.scene._static_token = token
            poses.append((s.scene, s.view))
        with Renderer(160, 90, 256, 1, subframes=2) as r:
            r._work = 1  # Force both subframes into one shadow budget interval.
            actual = r.expose(poses, 0)
            for scene, _ in poses:
                scene._static_token = None
            np.testing.assert_array_equal(actual, r.expose(poses, 0))

    def test_camera_changes_within_one_sun_sample(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        s = lighting_stage()
        s.add("box", "#555555", (60, 60, 0), 1)
        s.light(direction=(1.5, -.8, 1), power=3, softness=0, ambient=.14, air=.25)

        def pose(distance=3, fov=50):
            s.camera((0, -distance, 1.2), (0, .6, .4), fov)
            return s.scene, s.view

        with Renderer(320, 180, 128, 4, subframes=4) as r:
            r._work = 1  # One sun sample spans both views.
            for first, second in [(pose(9), pose()), (pose(fov=95), pose(fov=24))]:
                poses = [first, first, second, second]
                s.scene._static_token = object()
                with patch.object(r, "_cast", wraps=r._cast) as cast:
                    actual = r.expose(poses, 0)
                    cached = cast.call_count
                    cast.reset_mock()
                    s.scene._static_token = None
                    np.testing.assert_array_equal(actual, r.expose(poses, 0))
                    self.assertLess(cached, cast.call_count)

    def test_camera_move_reuses_only_unchanged_sun_maps(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        s = lighting_stage()
        s.add("box", "#555555", (80, 80, 0), 1)
        s.scene._static_token = object()
        with Renderer(160, 90, 256, 1) as r, patch.object(r, "_cast", wraps=r._cast) as cast:
            r.render(s.scene, s.view)
            count = cast.call_count
            self.assertGreater(count, 1)
            s.camera((2, -3, 1.2), (0, .6, .4), 50)
            moved = r.render(s.scene, s.view)
            self.assertGreater(cast.call_count, count)
            self.assertLess(cast.call_count, 2*count)
            s.scene._static_token = None
            np.testing.assert_array_equal(moved, r.render(s.scene, s.view))

    def test_lamp_maps_follow_the_pose(self):
        from ashen_core import Renderer
        from ashen_core.renderer import ROW, ROWS

        def pose(count, spot, area=False):
            s = lighting_stage()
            s.light(power=1, area_position=(0, -1, 3), area_radius=.2 if area else 0)
            for j in range(count):
                s.lamp((j*.2-1, -1, 2), aim=(0, 0, 0) if spot else None)
            return s.scene, s.view

        with Renderer(96, 54, 128, 1, subframes=2) as r:
            spot = pose(1, True)
            first = r.render(*spot)
            self.assertEqual(r.lamp_maps.size, (r._lamp_side, r._lamp_side))
            r.render(*pose(1, False))
            self.assertEqual(r.lamp_maps.size, (6*r._lamp_side, r._lamp_side))
            for a, b in ((pose(9, True), pose(9, False)), (pose(8, False), pose(8, False, True))):
                r.expose([a, b], 0)
                # The last pose needs 54 maps. One bulb must remain unshadowed.
                self.assertEqual(len(r._turns[2]), 1)
                self.assertEqual(r.lamp_maps.size, (ROW*r._lamp_side, ROWS*r._lamp_side))
            full = r.lamp_maps
            np.testing.assert_array_equal(first, r.render(*spot))
            self.assertIs(full, r.lamp_maps)

    def test_shadow_flags_survive_draw_order(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(order, lamp):
            s = Stage(0, 1)
            s.camera((0, -8, 5), (0, 0, .25), 38)
            s.light(direction=(.55, .35, 1), power=0 if lamp else 3, ambient=.12, fog=0, softness=0)
            if lamp:
                s.lamp((2, 1, 5), "#ffffff", power=30, radius=.02)
            s.add("box", "#ececec", (0, 0, -.1), (12, 10, .1))
            for j in order:
                pos = ((j % 15 - 7)*.5, (j // 15 - 3.5)*.65, 0)
                s.add("box", "#245387" if j % 2 else "#ec8032", pos, (.105, .105, .46), shadow=j % 2 == 0)
            return renderer.render(s.scene, s.view).astype(float)

        # Alternating casters and non-casters gives 60 ranges, above the batching target of 48.
        with Renderer(160, 90, 512, 1, subframes=2) as renderer:
            for lamp in (False, True):
                with self.subTest(lamp=lamp):
                    grouped = draw(sorted(range(120), key=lambda j: j % 2), lamp)
                    interleaved = draw(range(120), lamp)
                    self.assertLess(np.abs(grouped - interleaved).max(), 3)


class Shots(unittest.TestCase):
    def test_observatory_hooks_compile_and_draw(self):
        from ashen_core import Renderer
        from studio.direct import Script
        shot = Script(str(ROOT / "examples" / "observatory.py"))
        scene, camera = shot.frame(3.0)
        with Renderer(160, 90, 256, 1, source=shot.source) as r:
            rgb = r.render(scene, camera)
        luma = rgb @ [.2126, .7152, .0722]
        self.assertGreater(luma.std(), 10)
        self.assertGreater(np.percentile(luma, 95), 80)

    def test_swarm_matches_single_objects(self):
        """A swarm draws like the same copies added one by one, and hooks can read in.local."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        from studio.swarm import turns
        places = np.array([(-1.2, 0, .6), (0, .5, .9), (1.3, -.2, .5)])
        sizes, angles = np.array([(.5, .4, .6), (.7, .7, .3), (.3, .6, .5)]), np.radians([10, 75, 200])
        spin = turns(np.tile([0, 0, 1.], (3, 1)), angles)
        crowd, single = Stage(0, 1), Stage(0, 1)
        crowd.swarm("box", places, spin, sizes, "#cc7722", name="crowd", metallic=.3, emission=.1)
        for place, size, angle in zip(places, sizes, np.degrees(angles)):
            single.add("box", "#cc7722", place, size, (0, 0, angle), metallic=.3, emission=.1)
        for stage in (crowd, single):
            stage.camera((0, -5, 2), (0, 0, .5), 45)
            stage.water(0, 20)
        source = shader({"SURFACE": "rgb *= .5+.5*abs(in.local);"})
        for options in ({}, {"source": source}):
            with Renderer(160, 90, 256, 1, **options) as r:
                a, b = (r.render(s.scene, s.view).astype(int) for s in (crowd, single))
            self.assertGreater(a.std(), 10)
            self.assertLess(np.abs(a-b).mean(), .05)

    def test_move_hook_moves_only_its_tag(self):
        """Lifting tag 1 in the vertex shader matches lifting the object itself."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def stage(height):
            s = Stage(0, 1)
            s.camera((0, -5, 2), (0, 0, .5), 45)
            s.add("box", "#cc7722", (-.8, 0, height), .5, tag=1, shadow=False)
            s.add("box", "#2277cc", (.8, 0, .2), .5, tag=2, shadow=False)
            return s.scene, s.view
        source = shader({"MOVE": "if (tag == 1.f) at += float3(0, 0, .6f);"})
        with Renderer(160, 90, 256, 1) as r:
            low, high = (r.render(*stage(z)).astype(int) for z in (.2, .8))
        with Renderer(160, 90, 256, 1, source=source) as r:
            moved = r.render(*stage(.2)).astype(int)
        self.assertGreater(np.abs(high-low).mean(), 1)
        self.assertLess(np.abs(moved-high).mean(), .05)

    def test_material_hook_lamps_and_mark(self):
        """MATERIAL runs before the light, lamps reach a dark room and POST reads the mask."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def draw(hooks=None, power=0, **options):
            s = Stage(0, 1)
            s.camera((0, -5, 1), (0, 0, 1), 40)
            s.light(power=0, ambient=0, fog=0, horizon=(0, 0, 0), zenith=(0, 0, 0))
            s.add("box", "#ffffff", (0, 1, 0), (4, .1, 3), tag=1)
            if power:
                s.lamp((0, -1, 1), "#ff8000", power)
            with Renderer(96, 54, 256, 1, source=shader(hooks) if hooks else None, **options) as r:
                return r.render(s.scene, s.view).astype(float)[27, 48]
        self.assertLess(draw().max(), 8)
        lit = draw(power=2)
        self.assertGreater(lit[0], lit[2]+40)
        for options in ({}, dict(subframes=2, bloom=0), dict(subframes=2, lighting="gi", gi_samples=1)):
            glow = draw({"MATERIAL": "if (tag == 1.f) { unlit = true; base = onScreen(float3(.2f, .5f, .1f), view); }"}, **options)
            self.assertLess(np.abs(glow-255*np.array([.2, .5, .1])**(1/2.2)).max(), 4)
            mask = draw({"SURFACE": "mark = 1.f;", "POST": "color = float3(mark, 1.f-image.read(xy).a, 0);"}, **options)
            self.assertLess(np.abs(mask-(255, 255, 0)).max(), 2)

    def test_focus_and_area_light_follow_the_scene(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def draw(focus=None, radius=0, **options):
            s = Stage(0, 1)
            s.camera((0, -4, 1), (0, 0, 1), 40, focus=focus)
            s.light(area_position=(2, -2, 3), area_radius=radius, power=2)
            for k in range(9):
                s.add("box", "#ffffff" if k % 2 else "#202020", (.25*k-1, 0, 0), (.125, .1, 2))
            with Renderer(160, 90, 256, 1, **options) as r:
                return r.render(s.scene, s.view).astype(float)
        lens = dict(subframes=8, aperture=80)
        pinhole = draw(subframes=8)
        blur = lambda focus: np.abs(draw(focus, **lens)-pinhole).mean()
        self.assertLess(3*blur(3.9), blur(1.2))
        self.assertGreater(np.abs(draw()-draw(radius=.5)).mean(), 5)

    def test_hook_errors_point_at_the_line(self):
        from ashen_core import Renderer
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = undefinedThing;"})
        with self.assertRaises(RuntimeError) as caught:
            Renderer(8, 8, 8, 1, source=source)
        self.assertIn("undefinedThing", str(caught.exception))


class Studio(unittest.TestCase):
    def test_render_plan_does_not_write_a_take_or_revision(self):
        from unittest.mock import patch
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        args = {"scene": "start", "size": "4k", "fps": 60, "dry_run": True}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(render, "TAKES", root), patch.object(agent, "STORE", root / "scenes"):
                result = agent.run("render", args, backend=OpenGLStudio())
            self.assertEqual(list(root.iterdir()), [])
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["plan"]["internal"], [3840, 2160])
        self.assertEqual(result["plan"]["fps"], 60)
        self.assertEqual(result["plan"]["codec"], "h264")

    def test_soundtrack_plan_and_local_only_clip_paths(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        args = {"scene": "start", "dry_run": True, "soundtrack": "ambient"}
        plan = agent.run("render", args, backend=backend)["plan"]
        self.assertIn("sound", plan)
        for action in ("render", "score", "sound"):
            self.assertNotIn("clips", agent.inputs(action, backend=backend)["properties"])
            self.assertIn("clips", agent.inputs(action, local=True, backend=backend)["properties"])
        args["clips"] = [{"file": "local.wav", "at": 0}]
        self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])

    def test_opengl_capabilities_and_mcp_options(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        caps = agent.run("capabilities", {}, backend=backend)
        self.assertEqual(caps["backend"], "OpenGL")
        self.assertIn(caps["cloth"]["status"], ("build_on_use", "cached"))
        self.assertEqual(caps["presets"], ["standard", "film", "high"])
        options = agent.inputs("render", backend=backend)["properties"]
        self.assertEqual(options["codec"]["enum"], ["h264", "hevc", "prores"])
        self.assertNotIn("scale", options)
        for option in ({"quality": "cinema"}, {"codec": "hdr"}, {"scale": "performance"}):
            args = {"scene": "start", "dry_run": True, **option}
            self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])


def lighting_stage():
    """A glossy floor meeting a wall, and a bright box resting on the floor. Box scales are half sizes."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.add("box", "#5b6068", (0, 0, -.1), (4, 4, .1), roughness=.04, metallic=0)
    stage.add("box", "#9aa3ad", (0, 1.5, 1.5), (4, .1, 1.5), roughness=.9)
    stage.add("box", "#ffb347", (0, .6, .4), (.4, .4, .4), emission=1.5, roughness=.5)
    stage.camera((0, -3, 1.2), (0, .6, .4), 50)
    return stage


class FilmTargets(unittest.TestCase):
    def test_telephoto_spotlights_keep_their_beams(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(distance):
            s = Stage(0, 1)
            # Dolly back with matching framing on the plane of the two beams.
            fov = np.degrees(2*np.arctan(np.tan(np.radians(22))/distance))
            s.camera((0, -distance, .25), (0, 0, .25), fov, near=.25*distance, far=4*distance)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=5)
            for k, color in ((-1, "#ff9620"), (1, "#208bff")):
                s.lamp((k*.45, 0, .39), color, power=320, radius=.006,
                       aim=(-k*.46, 0, .095), spread=2, air=2)
            return r.render(s.scene, s.view, shadows=False).max(axis=2) > 5

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(240, 135, 256, 1, lighting=mode,
                                                   gi_samples=2, bloom=0, subframes=4) as r:
                reference = draw(4)
                self.assertGreater(reference.sum(), 1000)
                for distance in (16, 32, 44):
                    self.assertLess(np.count_nonzero(draw(distance) != reference), .03*reference.sum())

    def test_short_haze_paths_under_distant_lamps(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(distance, spot):
            s = Stage(0, 1)
            s.camera((0, 0, 0), (0, 1, 0), 2, near=.0005, far=1000)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=35)
            # A sphere cuts the visible dust path from 10 mm to about 3 mm.
            s.add("box", "#000000", (0, .0105, -.05), (.1, .001, .1))
            s.add("sphere", "#000000", (0, .003, 0), .00002)
            s.lamp((0, distance, 0), "#70ceff", power=3*distance**2, radius=.01,
                   air=90, aim=(0, 0, 0) if spot else None, spread=20)
            return r.render(s.scene, s.view, shadows=False).astype(int)

        for mode in ("raster", "gi"):
            with Renderer(160, 90, 256, 1, lighting=mode, gi_samples=2, bloom=0, subframes=4) as r:
                for spot in (False, True):
                    with self.subTest(mode=mode, spot=spot):
                        # Scale power with distance squared to hold irradiance steady.
                        reference = draw(5, spot)
                        distant = draw(500, spot)
                        self.assertGreater(reference[10, 10, 2], reference[45, 80, 2] + 30)
                        self.assertLess(np.abs(distant-reference).max(), 4)

    def test_spotlight_at_the_eye_only_lights_the_forward_cone(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(x, direction):
            s = Stage(0, 1)
            s.camera((0, 0, 0), (0, 1, 0), 50)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=.5)
            s.lamp((x, 0, 0), "#66bcff", radius=.02, aim=(x, direction, 0), spread=35)
            return r.render(s.scene, s.view, shadows=False).max(axis=2) > 5

        with Renderer(160, 90, 256, 1, lighting="gi", gi_samples=2, bloom=0, subframes=4) as r:
            lit = draw(0, 1)
            self.assertGreater(lit.sum(), 2000)
            self.assertLess((lit != draw(.00001, 1)).mean(), .01)
            self.assertFalse(draw(0, -1).any())

    def test_distant_spotlight_beams_keep_their_shape(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k, blocked):
            s = Stage(0, 1)
            s.camera((k, k-1, k+.25), (k, k, k+.25), 44, near=.015625, far=32)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=9)
            s.add("box", "#000000", (k, k+.5, k-1), (4, .125, 3))
            s.lamp((k-.45, k, k+.39), "#ff9620", power=18, radius=.006,
                   aim=(k+.46, k, k+.095), spread=10, air=2)
            if blocked:
                s.add("box", "#000000", (k-.125, k, k), (.03125, .125, .27))
            else:
                s.lamp((k+.45, k, k+.39), "#208bff", power=18, radius=.006,
                       aim=(k-.46, k, k+.095), spread=10, air=2)
            # Dust brightness varies with world position. Compare the beam
            # footprints against a black background instead of matching RGB.
            return r.render(s.scene, s.view, shadows=blocked).max(axis=2) > 5

        for mode in ("raster", "gi"):
            with Renderer(160, 90, 256, 1, lighting=mode, gi_samples=2, bloom=0, subframes=4) as r:
                for blocked in (False, True):
                    with self.subTest(mode=mode, blocked=blocked):
                        reference = draw(0, blocked)
                        self.assertGreater(reference.sum(), 500)
                        self.assertLess((draw(262144, blocked) != reference).mean(), .005)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_top_down_frames_have_independent_storage(self):
        from ashen_core import Renderer
        from unittest.mock import patch
        s = lighting_stage()
        with Renderer(99, 57, 128, 1, subframes=2, bloom=.1) as r:
            with patch.object(r.output, "read_into", wraps=r.output.read_into) as read:
                collect = r.still(s.scene, s.view)
                first = collect().copy()
                later = r.submit([(s.scene, s.view)]*2, 0.)()
                self.assertEqual(read.call_count, 2)
                self.assertTrue(later.flags.c_contiguous and later.flags.writeable)
                np.testing.assert_array_equal(later, first)
                later[:] = 0
                self.assertGreater(first.std(), 10)
        np.testing.assert_array_equal(collect(), first)

    def test_air_reuses_color_after_lighting(self):
        from ashen_core import Renderer
        from unittest.mock import patch
        source = (LINUX / "core.glsl").read_bytes()
        poses = []
        for air, glass in ((0,False), (1,False), (1,True), (0,True)):
            s = lighting_stage()
            s.light(air=air)
            s.lamp((.85,-.55,1.6), "#ffc36a", 3)
            if glass:
                s.add("sphere", "#ffffff", (-.5,-.5,.6), .43, transmission=1, roughness=.12)
            poses.append((s.scene, s.view))

        def frames(r):
            # Air can change between exposures and within one exposure.
            return [r.render(*pose) for pose in poses] + [
                r.expose([poses[2], poses[0]], 0.), r.expose([poses[0], poses[1]], 0.)]

        for mode in ("raster", "gi"):
            options = dict(lighting=mode, gi_samples=1, subframes=2, bloom=.1)
            with self.subTest(mode=mode):
                with Renderer(97, 55, 128, 1, source=source, **options) as full:
                    reference = frames(full)
                    self.assertFalse(np.array_equal(reference[0], reference[1]))
                with Renderer(97, 55, 128, 1, **options) as r:
                    with patch.object(r.ctx, "copy_framebuffer", wraps=r.ctx.copy_framebuffer) as copies:
                        r.render(*poses[1])
                        self.assertEqual(copies.call_count, 0)
                        self.assertIsNone(r._seen)
                    for actual, expected in zip(frames(r), reference):
                        np.testing.assert_array_equal(actual, expected)
                    if mode == "gi":
                        self.assertIsNone(r._scratch)
                        self.assertIsNone(r._seen)
                    else:
                        self.assertIs(r._air[0], r._seen[0])
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_optional_passes_match_full_pipeline(self):
        from ashen_core import Renderer
        source = (LINUX / "core.glsl").read_bytes()
        stage = lighting_stage()
        for options in (dict(exposure=.5), dict(bloom=0, detail=.4), dict(bloom=.6),
                        dict(subframes=4, bloom=0), dict(subframes=2, bloom=.2),
                        dict(lighting="reflections")):
            with self.subTest(options=options):
                # Explicit shader sources retain both passes for custom POST hooks.
                with Renderer(97, 55, 128, 1, source=source, **options) as full:
                    self.assertTrue(hasattr(full, "mean"))
                    self.assertTrue(hasattr(full, "glow"))
                    reference = full.render(stage.scene, stage.view)
                with Renderer(97, 55, 128, 1, **options) as r:
                    self.assertEqual(hasattr(r, "mean"), options.get("subframes", 1) > 1)
                    self.assertEqual(hasattr(r, "glow"), bool(options.get("bloom")))
                    for _ in range(2):
                        np.testing.assert_array_equal(r.render(stage.scene, stage.view), reference)
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")


class ScreenLighting(unittest.TestCase):
    """The high setting: film finish plus screen-space occlusion, reflections and bounce light."""

    def render(self, **options):
        from ashen_core import Renderer
        stage = lighting_stage()
        with Renderer(192, 108, 512, 1, **options) as r:
            pixels = r.render(stage.scene, stage.view).astype(float)
            device = r.device
            occlusion = None
            if hasattr(r, "occlusion"):
                raw = np.frombuffer(r.occlusion.read(), np.uint8).reshape(108, 192)[::-1]
                occlusion = raw / 255
        return pixels, device, occlusion

    def test_gpu_sky_only_passes_uncovered_samples(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        stage = Stage(0, 1)
        stage.light(clouds=.8, stars=.9)
        stage.add("sphere", "#886644", (0, 0, 1), .8)
        stage.camera((0, -4, 1), (0, 0, 1.5), 45)
        # A no-op sky hook keeps the original sky-first path and fragment depth.
        custom = shader({"GLSL_SKY": "if (fragIn.position.z != .5) sky = vec3(1.0);"})
        for samples in (1, 4):
            # Exercise both draw orders even on software-only CI.
            with self.subTest(samples=samples), patch("ashen_core.renderer.describe", return_value=("GPU", False)):
                with Renderer(96, 54, 128, samples, source=custom, bloom=0) as reference:
                    expected = reference.render(stage.scene, stage.view)
                with Renderer(96, 54, 128, samples, bloom=0) as r:
                    query = r.ctx.query(samples=True)
                    draw = r.empty.render

                    def count(**kwargs):
                        with query:
                            draw(**kwargs)

                    with patch.object(r.empty, "render", count):
                        actual = r.render(stage.scene, stage.view)
                    self.assertGreater(query.samples, 0)
                    self.assertLess(query.samples, 96*54*samples)
                    np.testing.assert_array_equal(actual, expected)

    def test_panorama_reuse_and_sky_changes(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        s = lighting_stage()
        with Renderer(96, 54, 128, 1, lighting="gi", gi_samples=1, subframes=2) as r:
            sky = r.sky_panorama
            with patch.object(sky, "build_mipmaps", wraps=sky.build_mipmaps) as builds:
                r.render(s.scene, s.view)
                s.scene.surface_time = 3
                s.camera((1, -4, 2))
                r.render(s.scene, s.view)
                self.assertEqual(builds.call_count, 1)
                light = {}
                for field, value in (("stars", 1), ("direction", (1, 1, 1)),
                                     ("horizon", (.9, .1, .1)), ("zenith", (.1, .9, .1))):
                    previous = sky.read()
                    light[field] = value
                    s.light(**light)
                    r.render(s.scene, s.view)
                    self.assertTrue(sky.read() != previous, field)
                self.assertEqual(builds.call_count, 5)
                clear = sky.read()
                s.light(**light, clouds=.8)
                r.render(s.scene, s.view)
                self.assertEqual(builds.call_count, 7)
                s.light(**light)
                r.render(s.scene, s.view)
                self.assertEqual(builds.call_count, 8)
                self.assertTrue(sky.read() == clear)

    def test_animated_sky_hook_refreshes_panorama(self):
        from ashen_core import Renderer
        from studio.direct import shader
        s = lighting_stage()
        source = shader({"GLSL_SKY": "sky = vec3(t, 0.0, 0.0);"})
        with Renderer(96, 54, 128, 1, lighting="reflections", source=source) as r:
            r.render(s.scene, s.view)
            first = r.sky_panorama.read()
            s.scene.surface_time = 1
            r.render(s.scene, s.view)
            self.assertTrue(r.sky_panorama.read() != first)

    def test_high_lighting_reports_screen_space(self):
        pixels, device, _ = self.render(lighting="gi", gi_samples=2, subframes=2)
        self.assertEqual(device["lighting_method"], "screen space")
        self.assertEqual(device["diffuse_rays"], 2)
        self.assertGreater(device["ray_pass_frames"], 0)
        self.assertGreater(pixels.std(), 10)

    def test_screen_targets_follow_lighting_and_glass(self):
        from ashen_core import Renderer
        opaque, clear = lighting_stage(), lighting_stage()
        # Exercise both sides of the reflection filter cutoff in one pass.
        for x, roughness in ((-.55, .2), (.55, .85)):
            clear.add("sphere", "#ffffff", (x, -.5, .55), .45, roughness=roughness, transmission=1)
        for mode in ("reflections", "gi"):
            with self.subTest(mode=mode), Renderer(97, 55, 128, 1, lighting=mode, gi_samples=1, subframes=2) as r:
                base = r.render(opaque.scene, opaque.view)
                self.assertEqual(r.occlusion.components, 1)
                self.assertEqual(r.bounce is not None, mode == "gi")
                self.assertEqual("gi" in r.screen_targets, mode == "gi")
                self.assertIsNone(r.behind)
                first = r.render(clear.scene, clear.view)
                for half in np.array_split(np.abs(first.astype(float) - base), 2, axis=1):
                    self.assertGreater(half.max(), 10)
                background = r.behind
                self.assertEqual(background.size, (97, 55))
                np.testing.assert_array_equal(r.render(opaque.scene, opaque.view), base)
                np.testing.assert_array_equal(r.render(clear.scene, clear.view), first)
                self.assertIs(r.behind, background)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_occlusion_darkens_where_box_meets_floor(self):
        _, _, ao = self.render(lighting="reflections")
        self.assertGreater(np.median(ao), .99)  # open floor and wall stay unshaded
        self.assertLess(ao.min(), .9)           # the box's footing is occluded

    def test_glossy_floor_reflects_the_box(self):
        film, _, _ = self.render(subframes=2)
        high, _, _ = self.render(lighting="reflections", subframes=2)
        below = (slice(80, 96), slice(80, 112))  # floor in front of the bright box
        self.assertGreater(high[below].mean(), film[below].mean() + 4)

    def test_hooks_work_on_the_finished_colour(self):
        """A replaced colour stays exact, a tint keeps the reflections and a glow adds to them."""
        from studio.direct import shader
        def draw(body, **options):
            return self.render(source=shader({"SURFACE": body}), **options)[0]
        flat = "rgb = float3(.7, .4, .2);"
        high = dict(lighting="gi", gi_samples=2)
        self.assertLessEqual(np.abs(draw(flat, **high)-draw(flat, exposure=1e-9)).max(), 1)
        plain, half = draw("", **high), draw("rgb *= .5;", **high)
        floor = (slice(80, 96), slice(80, 112))
        self.assertGreater(half[floor].std(), .3*plain[floor].std())
        self.assertLess(half[floor].mean(), .7*plain[floor].mean())

    def test_glass_does_not_refract_foreground_posts(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(y, roughness):
            s = Stage(0, 1)
            s.camera((0, -4, 0), (0, 0, 0), 40)
            s.light(power=0, ambient=.05, fog=0, horizon=(.05,)*3, zenith=(.05,)*3)
            s.add("box", "#1252b8", (0, 2, -4), (12, .1, 8), emission=1)
            s.add("box", "#ff0000", (0, y, -2), (.09, .05, 4), emission=2)
            if roughness is not None:
                s.add("sphere", "#ffffff", (0, 0, 0), .95, roughness=roughness, transmission=1)
            image = r.render(s.scene, s.view, shadows=False).astype(int)
            return image[..., 0] - image[..., 2] > 50

        for mode in ("raster", "reflections", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 128, 1, lighting=mode, subframes=2, bloom=0) as r:
                front = draw(-2, None)
                self.assertGreater(front.sum(), 300)
                for roughness in (0, .5):
                    # Allow a few samples on the silhouette and in specular reflections.
                    self.assertLess(np.count_nonzero(draw(-2, roughness) & ~front), 40)
                # A post behind the sphere must still be magnified.
                self.assertGreater(draw(1.6, 0).sum(), draw(1.6, None).sum() + 50)

    def test_glass_refraction_tracks_scene_scale_and_wall_thickness(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(renderer, scale, wall=0, hidden=False):
            s = Stage(0, 1)
            s.camera((0, -4*scale, 0), (0, 0, 0), 40, near=.08*scale, far=50*scale)
            s.scene.fog = 0
            for i in range(-9, 10):
                s.add("box", "#ec5020" if i % 2 else "#175cfa", (i*.24*scale, 2*scale, -scale),
                      (.12*scale, .1*scale, 2*scale), emission=1, shadow=False)
            # A solid backing closes even the tiny gaps between the stripes.
            s.add("box", "#888888", (0, 2.2*scale, -4*scale), (12*scale, .1*scale, 8*scale), shadow=False)
            if hidden:
                s.add("sphere", "#ffffff", (0, 4*scale, 0), 1.4*scale, transmission=1, shadow=False)
            if wall is not None:
                s.add("sphere", "#ffffff", (0, 0, 0), .85*scale, roughness=.02, transmission=1, thickness=wall*scale)
            return renderer.render(s.scene, s.view, shadows=False)[30:60, 63:97].astype(float)

        with Renderer(160, 90, 256, 1, lighting="gi", gi_samples=1, subframes=2) as r:
            background = draw(r, 1, None)
            solid = draw(r, 1)
            small = draw(r, .125)
            hidden = draw(r, 1, hidden=True)
            thin = draw(r, 1, .008)
            thick = draw(r, 1, .12)
        # White glass isolates distortion from absorption. A fixed offset fails
        # the scale check. Changing only absorption depth must leave stripes in place.
        self.assertLess(np.abs(solid - small).mean(), 3)
        np.testing.assert_array_equal(solid, hidden)
        self.assertLess(np.abs(thin - thick).mean(), 1)
        self.assertGreater(np.abs(solid - background).mean(), 15)

        # Raster modes read the resolved opaque depth, including with MSAA.
        for samples, options in ((1, {}), (4, dict(subframes=2, bloom=.1))):
            with self.subTest(samples=samples), Renderer(160, 90, 128, samples, **options) as r:
                np.testing.assert_array_equal(draw(r, 1), draw(r, 1, hidden=True))
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_glass_and_floor_far_from_the_origin(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k):
            s = Stage(0, 1)
            s.camera((k, k-4, k+2), (k, k, k+.5), 44, near=.0625, far=128)
            s.light(power=0, ambient=.1, fog=0, horizon=(.01,)*3, zenith=(.01,)*3)
            s.add("box", "#bbbbbb", (k, k, k-.125), (6, 6, .125), metallic=.75, roughness=.05)
            for i in range(-3, 4):
                s.add("box", "#ff450a" if i % 2 else "#125bff", (k+i*.5, k+.5, k),
                      (.125, .25, 1.5), emission=2)
            s.add("sphere", "#ffffff", (k, k-.5, k+.625), .625, roughness=.02, transmission=1)
            return r.render(s.scene, s.view, shadows=False).astype(float)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode, gi_samples=4, subframes=4) as r:
                reference = draw(0)
                self.assertGreater(reference[55:75].std(), 15)
                limit = .05 if mode == "raster" else .15
                self.assertLess(np.abs(draw(16384) - reference).mean(), limit)
                # The next upload has no correction attribute.
                np.testing.assert_array_equal(draw(0), reference)

        # Lens shifts and short outgoing rays are smaller than a world-space
        # float step here. Exercise both the opaque and glass lighting passes.
        for mode in ("reflections", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode, gi_samples=4,
                                                   subframes=4, aperture=8) as r:
                reference = draw(0)
                for k in (65536, -65536, 0):
                    self.assertLess(np.abs(draw(k) - reference).mean(), .005)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_sun_shadows_keep_detail_far_from_origin(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k):
            s = Stage(0, 1)
            s.camera((k, k-1, k+.5), (k, k, k+.125), 44, near=.015625, far=32)
            s.light(direction=(-.65, -.4, .6), power=2.8, ambient=.2, fog=0)
            s.add("box", "#d3c4af", (k, k, k-.125), (2, 2, .125), roughness=.75)
            for j in range(-4, 5):
                s.add("box", "#417a94", (k+j*.125, k+.25, k), (.03125, .0625, .3125), roughness=.45)
            s.add("sphere", "#cf592a", (k-.1875, k-.125, k+.15625), .15625, roughness=.29, metallic=.12)
            s.add("box", "#ad8152", (k+.125, k-.125, k), (.15625, .15625, .1875), roughness=.5)
            return r.render(s.scene, s.view, shadows=True).astype(int)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode, gi_samples=2,
                                                   bloom=0, subframes=4) as r:
                reference = draw(0)
                # The close maps still snap to whole texels in world space.
                for k in (262144, -262144):
                    self.assertLess(np.abs(draw(k) - reference).mean(), .4)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_end_on_tube_brightness(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(start, end=None, spot=False):
            s = Stage(0, 1)
            s.camera((0, -1.5, 2.5), (0, 0, 0), 42)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3)
            s.add("box", "#eeeeee", (0, 0, -.1), (10, 10, .1), roughness=1)
            s.lamp((0, 0, start), "#ffffff", power=2500, radius=.002,
                   to=(0, 0, end) if end else None, aim=(0, 0, 0) if spot else None, spread=2)
            return r.render(s.scene, s.view, shadows=False).astype(int)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode,
                                                   gi_samples=2, bloom=0, subframes=4) as r:
                reference = draw(100, spot=True)
                self.assertGreater(reference.mean(), 20)
                for length in (.001, .005, .01):
                    actual = draw(100-length/2, 100+length/2, spot=True)
                    self.assertLess(np.abs(actual-reference).mean(), .25)
                # On axis the average of 1/z² along a tube is 1/(start*end).
                # Check both orders near the axis against the equivalent bulb.
                center = np.s_[40:50, 75:85]
                bulb = draw(100)[center]
                for start, end in ((50, 200), (200, 50)):
                    self.assertLess(np.abs(draw(start, end)[center]-bulb).max(), 4)

    def test_local_lamps_and_shadow_maps_move_with_camera(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k, kind, shadows):
            s = Stage(0, 1)
            s.camera((k, k-1, k+.5), (k, k, k+.125), 44, near=.015625, far=32)
            # Off-grid endpoints and a glossy surface expose rounding in both
            # the shadow projection and the apparent length of a tube.
            point = (k-.213, k-.35, k+.49)
            s.light(power=.12 if kind == "area" else 0, area_position=point,
                    area_radius=.022 if kind == "area" else 0, ambient=.012, fog=0,
                    horizon=(.01,)*3, zenith=(.01,)*3)
            if kind != "area":
                s.lamp(point, "#ff9821", power=.12, radius=.022, spread=47,
                       to=(k+.36, k+.12, k+.422) if kind == "tube" else None,
                       aim=(k, k, k) if kind == "spot" else None)
            s.add("box", "#999999", (k, k, k-.125), (3, 3, .125), roughness=.4)
            s.add("sphere", "#efefef", (k, k, k+.15625), .15625, roughness=.11, metallic=.85)
            return r.render(s.scene, s.view, shadows=shadows).astype(int)

        for mode in ("raster", "gi"):
            with Renderer(160, 90, 128, 1, lighting=mode, gi_samples=2, bloom=0, subframes=4) as r:
                for kind in ("bulb", "spot", "area", "tube"):
                    for shadows in (False, True):
                        with self.subTest(mode=mode, kind=kind, shadows=shadows):
                            reference = draw(0, kind, shadows)
                            self.assertGreater(reference.max(), 80)
                            self.assertLess(np.abs(draw(262144, kind, shadows) - reference).mean(), .01)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_custom_composition_keeps_world_camera(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        source = (LINUX / "core.glsl").read_text()
        start, rest = source.split("//// compose.frag")
        _, end = rest.split("//// air.frag")
        source = start + """//// compose.frag
out vec4 fragColor;
void main() {
    fragColor = vec4(view.eyeAndPlane.x > 1000.0 && view.lamps[0].from.x > 1000.0 && view.lamp.x > 1000.0 ? 1.0 : 0.0, 0.0, 0.0, 1.0);
}
//// air.frag""" + end
        with Renderer(96, 54, 128, 1, lighting="gi", gi_samples=1, source=source, bloom=0) as r:
            for k in (0, 16384, 0):
                s = Stage(0, 1)
                s.camera((k, -4, 1), (k, 0, 0), 44)
                s.add("box", "#ffffff", (k, 0, 0))
                s.light(area_position=(k, -1, 2), area_radius=.1)
                s.lamp((k, -2, 1), "#ffffff", power=.2)
                red = r.render(s.scene, s.view, shadows=False)[..., 0]
                self.assertEqual(red.mean() > 100, k > 0)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_planar_mirror_keeps_small_and_distant_objects(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(height, scale):
            s = Stage(0, 1)
            s.camera((0, -4*scale, height + 1.37*scale), (0, 0, height), 44,
                     near=.08*scale, far=128*scale)
            s.light(direction=(0, -1, 1), power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3)
            s.scene.reflection_z = height
            s.add("box", "#000000", (0, 0, height - .125*scale), (20*scale, 20*scale, .125*scale),
                  roughness=.01, reflection=1, shadow=False)
            for i in range(-2, 3):
                s.add("box", "#ff4000", (i*.74*scale, 0, height), (.32*scale, .25*scale, 1.2*scale),
                      emission=2)
            return r.render(s.scene, s.view, shadows=False).astype(int)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(161, 91, 128, 1, lighting=mode, gi_samples=1,
                                                   subframes=4, bloom=0) as r:
                reference = draw(0, 1)
                for height, scale in ((0, .001), (65536, 1/32), (65536.003, 1/32)):
                    with self.subTest(height=height, scale=scale):
                        image = draw(height, scale)
                        self.assertGreater(np.count_nonzero(image[50:, :, 0] > 50), 900)
                        if mode == "raster":
                            self.assertLess(np.abs(image - reference).mean(), .05)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_distant_swarm_only_uploads_lost_precision(self):
        from unittest.mock import patch
        from ashen_core import renderer
        from studio.direct import Stage
        from studio.flatten import flatten

        s = Stage(0, 1)
        places = np.zeros((32, 3))
        places[:, 0] = 16384 + np.arange(32)
        s.swarm("box", places, scale=.5, color="#555555")
        swarm = s.scene.objects[0]

        def pack():
            rows = flatten(s.scene, False, optics=True)[0]
            size = len(rows) // swarm.count
            with patch.object(renderer, "BATCH", 16 * size):
                return renderer._position_errors([(swarm, swarm.count)], [size], rows)

        self.assertIsNone(pack())
        # The final batch straddles a power of two. A step just below
        # 16384 can disappear when a positive corner crosses that boundary.
        swarm.records[-1, 3] = 16384 - 1/1024
        errors = pack().reshape(swarm.count, -1, 3)
        self.assertFalse(errors[:-1].any())
        self.assertEqual(np.abs(errors[-1]).max(), 1/1024)

    def test_distant_indexed_swarm_positions(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from ashen_core import renderer
        from studio.swarm import Swarm
        from studio.flatten import flatten

        points = np.array([[0,0,0], [.321,0,0], [.321,0,.987], [0,0,.987]], "f4")
        order = np.array([0,1,2,0,2,3])
        mesh = SimpleNamespace(positions=points, normals=np.ones_like(points), corners=order)
        places = np.array([[16384., -16384., i] for i in range(5)])
        objects = [Swarm(mesh, [[0,0,0]]), Swarm(mesh, []), Swarm(mesh, places)]
        vertices = flatten(SimpleNamespace(objects=objects), False, optics=True)[0]
        items = [(obj, obj.count) for obj in objects]
        each = [len(order)] * len(items)
        for batch in (4, 13):
            with patch.object(renderer, "BATCH", batch):
                errors = renderer._position_errors(items, each, vertices)
                self.assertFalse(errors[:each[0]].any())
                restored = vertices[:, :3].astype(float) + errors
                copies = restored[each[0]:].reshape(len(places), -1, 3)
                np.testing.assert_allclose(copies, places[:, None, :] + points[order], rtol=0, atol=1e-8)

    def test_film_tint_stops_inside_curved_glass(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        with Renderer(160, 90, 128, 1, subframes=2, bloom=0) as r:
            reds = []
            for wall in (-.2, .6):
                s = Stage(0, 1)
                s.camera((0,-4,0), (0,0,0), 40)
                s.scene.fog = 0
                s.add("box", "#ffffff", (0,wall+.05,-4), (12,.1,8), emission=1, shadow=False)
                s.add("sphere", "#f4f8ff", (0,0,0), 1, roughness=.02, transmission=1, shadow=False)
                rgb = r.render(s.scene, s.view, shadows=False)
                reds.append(int(rgb[45,80,0]))
        # Moving the wall deeper into the sphere must increase absorption.
        # Treating the occluded back face as a visible exit gives equal reds.
        self.assertGreater(reds[0] - reds[1], 20)

    def test_camera_inside_glass_sees_tinted_wall(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(r, distance, wall=4, color="#ffffff"):
            s = Stage(0, 1)
            s.camera((0,0,0), (0,4,0), 75, near=.025, far=50)
            s.light(direction=(.2,-1,.5), ambient=0, power=0, fog=0)
            s.add("box", color, (0,wall,-6), (14,.1,12), emission=1, shadow=False)
            s.add("box", "#f4f8ff", (0,0,-4), (8,2*distance,8), transmission=1, roughness=.02, shadow=False)
            return r.render(s.scene, s.view, shadows=False)[27].astype(int)

        for mode in ("raster", "gi", "reflections"):
            with self.subTest(mode=mode), Renderer(96,54,128,1,lighting=mode,gi_samples=1,subframes=2,bloom=0) as r:
                near = draw(r, .25)
                far = draw(r, 2)
                self.assertGreater(near[48,0]-far[48,0], 40)
                self.assertGreater(far[48,2]-far[48,0], 50)
                # Moving a uniform wall beyond the exit cannot change the glass path.
                np.testing.assert_allclose(far[48], draw(r, 2, wall=6)[48], atol=2)
                red = draw(r, .25, color="#ff0000")
                self.assertGreater(near[48,2]-red[48,2], 80)
                # Beyond the critical angle only internal reflection remains.
                np.testing.assert_allclose(near[:6], red[:6], atol=2)

    def test_glass_path_ends_at_opaque_surface(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        with Renderer(96, 54, 128, 1, lighting="reflections") as r:
            for wall, expected in ((-3, 0), (-1, 1), (1, 3), (3, 4)):
                s = Stage(0, 1)
                s.camera((0, -4, 0), (0, 0, 0), 40)
                s.add("box", "#888888", (0, wall + .05, -4), (12, .1, 8), shadow=False)
                # The slab spans y = -2 to +2. Only the part in front of the wall counts.
                s.add("box", "#ffffff", (0, 0, -1), (2, 4, 2), transmission=1, shadow=False)
                r.render(s.scene, s.view, shadows=False)
                thick = np.frombuffer(r.thick.read(), np.float32).reshape(54, 96, 2)
                self.assertAlmostEqual(thick[27, 48, 0], expected, delta=.002)

    def test_glass_shows_what_is_behind_it(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def draw(wall):
            stage = Stage(0, 1)
            stage.camera((0, -4, 1), (0, 0, 1), 40)
            stage.add("box", wall, (0, 2, -2), (6, .1, 6), emission=1, shadow=False)
            stage.add("sphere", "#ffffff", (0, 0, 1), .6, roughness=.05, transmission=1)
            with Renderer(96, 54, 256, 1, lighting="gi", gi_samples=1, subframes=2) as r:
                return r.render(stage.scene, stage.view).astype(float)[27, 48]
        red, blue = draw("#ff2000"), draw("#0020ff")
        self.assertGreater(red[0]-red[2], 40)
        self.assertGreater(blue[2]-blue[0], 40)

    def test_ray_traced_names_need_no_metal(self):
        from ashen_core import Renderer
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, lighting="path")
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, hdr=True)

    def test_presets_resolve(self):
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        backend = OpenGLStudio()
        plan, settings = backend.resolve({"quality": "high"}, "render", "hd", 1280, 720, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["subframes"]), ("gi", 4, 4))
        self.assertEqual(plan["lighting_method"], "screen space")
        plan, settings = backend.resolve({"quality": "film"}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual((settings["lighting"], settings["subframes"]), ("raster", 4))
        self.assertEqual(plan["quality"], backend.resolve({}, "preview", "draft", 640, 360, 1, 60)[0]["quality"])
        plan, settings = backend.resolve({"quality": "standard"}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual(settings, {"lighting": "raster", "exposure": 0, "samples": 1})
        with self.assertRaises(Problem):
            backend.resolve({"gi_samples": 4}, "preview", "draft", 640, 360, 1, 60)


class Export(unittest.TestCase):
    def test_h264_and_hevc(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            for codec in ("h264", "hevc"):
                frames = (np.full((36, 64, 3), i * 40, np.uint8) for i in range(6))
                path = encode.write(Path(folder) / f"{codec}.mp4", frames, 30, 64, 36, codec)
                self.assertGreater(path.stat().st_size, 0)


class NvidiaEgl(unittest.TestCase):
    """An NVIDIA GPU whose EGL driver is not registered should get a clear hint, nothing else."""

    def test_hint_only_when_software_and_unregistered(self):
        from unittest import mock
        if str(LINUX) not in sys.path:
            sys.path.insert(0, str(LINUX))
        import gl
        with mock.patch.object(gl.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(gl.os.path, "exists", return_value=False), \
                mock.patch.object(gl.os.path, "isfile", side_effect=lambda p: p == gl.NVIDIA_EGL[0]):
            with mock.patch.object(gl.Path, "glob", side_effect=AssertionError("Fallback scan ran")):
                hint = gl.nvidia_egl_hint("llvmpipe (LLVM 20.1, 256 bits)")
            self.assertIn("register-nvidia-egl.sh", hint)
            self.assertIn(gl.NVIDIA_EGL[0], hint)
            self.assertIsNone(gl.nvidia_egl_hint("NVIDIA L4/PCIe/SSE2"))
        with mock.patch.object(gl.shutil, "which", return_value=None):
            self.assertIsNone(gl.nvidia_egl_hint("llvmpipe (LLVM 20.1, 256 bits)"))


if __name__ == "__main__":
    unittest.main()
