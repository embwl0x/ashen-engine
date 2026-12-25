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

    def test_spotlight_motion_and_flashes_in_dust(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def pose(x, power):
            s = Stage(0, 1)
            s.camera((0, -3, 1), (0, 0, 1), 42)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=4)
            if power:
                s.lamp((-.7, 0, 1.9), "#44b5ff", power=power, radius=.04,
                       aim=(x, 0, 0), spread=42, air=3)
            return s.scene, s.view

        off, flash, steady = pose(.6, 0), pose(.6, 10), pose(.6, 5)
        for count in (8, 24):
            with self.subTest(count=count), Renderer(96, 54, 256, 1, lighting="gi",
                                                     gi_samples=2, bloom=0, subframes=count) as r:
                def draw(poses):
                    return r.expose(poses, 0, shadows=False).astype(int)

                # Equal energy over the exposure, including alternating flashes.
                reference = draw([steady]*count)
                self.assertGreater(reference.mean(), 10)
                for poses in ([flash]*(count//2) + [off]*(count//2), [flash, off]*(count//2)):
                    self.assertLess(np.abs(draw(poses)-reference).mean(), .9)
                # Reversing the same sweep should keep its integrated shape.
                sweep = [pose(x, 5) for x in np.linspace(-1.3, 1.3, count)]
                self.assertLess(np.abs(draw(sweep)-draw(sweep[::-1])).mean(), 1.6)

    def test_tube_samples_cover_the_exposure(self):
        from ashen_core.renderer import _tube_stride
        for count in range(1, 129):
            samples = count * (16 if count <= 2 else 4 if count <= 8 else 1)
            stride = _tube_stride(count)
            self.assertEqual(len({i*stride % samples for i in range(samples)}), samples)
            if samples % 7:
                self.assertEqual(stride, 7)

    def test_tube_in_dust_avoids_repeated_positions(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def pose(extra=False):
            s = Stage(0, 1)
            s.camera((0, -3, 1), (0, 0, 1), 42)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=7)
            if extra:
                s.lamp((3, -1, 2), power=4, air=0)
            s.lamp((-1.7, 0, 1.4), "#44b5ff", power=.65, radius=.03, to=(1.7, 0, 1.4), air=2)
            return s.scene, s.view

        def renderer(count):
            return Renderer(96, 54, 256, 1, lighting="gi", gi_samples=2, bloom=0, subframes=count)

        with renderer(32) as r:
            reference = r.render(*pose(), shadows=False).astype(int)
            self.assertGreater(reference.mean(), 30)
        # A fixed step of seven sampled only two positions with 14 subframes
        # and four positions with seven subframes and four looks per subframe.
        for count in (7, 14):
            with self.subTest(count=count), renderer(count) as r:
                actual = r.render(*pose(), shadows=False)
                self.assertLess(np.abs(actual-reference).mean(), 3)
                np.testing.assert_array_equal(actual, r.render(*pose(True), shadows=False))

    def test_dark_lamps_do_not_take_shadow_turns(self):
        from ashen_core import Renderer
        from studio.direct import shader

        def pose(extra, power):
            s = lighting_stage()
            s.light(power=0, area_radius=.4 if extra else 0, air=.3)
            if extra:
                for i in range(7):
                    s.lamp((i-3, -1, 2), power=0)
                s.lamp((0, 0, 1), "#000000", power=3)
            if power:
                s.lamp((-.8, -.5, 2), "#ff9123", power, radius=.12, to=(.5, .2, 1.8))
            return s.scene, s.view

        for source in (None, shader({}).encode()):
            with self.subTest(script=source is not None), Renderer(96, 54, 128, 1, subframes=8, source=source) as r:
                r.render(*pose(True, 0))
                self.assertIsNone(r.lamp_maps)
                powers = (3, 2, 1, 0, 0, 1, 2, 3)
                expected = r.expose([pose(False, p) for p in powers], 0)
                actual = r.expose([pose(True, p) for p in powers], 0)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(r.lamp_maps.size, (6*r._lamp_side, r._lamp_side))

    def test_shadow_priority_follows_brightness_within_one_turn(self):
        from ashen_core import Renderer

        def pose(bright, order=(0, 1)):
            s = lighting_stage()
            s.light(power=0, ambient=.025)
            for i in range(7):
                s.lamp((i-3, 2, 2), power=.08)
            for j in order:
                s.lamp((1.65 if j else -1.65, -.7, 2.4), power=9 if j == bright else .001)
            return s.scene, s.view

        a, b = pose(0), pose(1)
        with Renderer(96, 54, 128, 1, subframes=2) as r:
            # Listing the brighter bulb first should give the same shadows.
            expected = r.expose([a, pose(1, (1, 0))], 0)
            actual = r.expose([a, b], 0)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(r._turns[2], [7])
        with Renderer(96, 54, 128, 1, subframes=8) as r:
            # Each group is weighted for its share of the whole exposure.
            r.expose([a, b]*4, 0)
            self.assertIn(8, r._turns[1][1])
            self.assertEqual(r._turns[4], [7])

    def test_faint_lamp_switch_does_not_pulse_the_key_light(self):
        from ashen_core import Renderer

        def pose(extra):
            s = lighting_stage()
            s.light(power=0, ambient=.025)
            s.lamp((-1.65, -.7, 2.4), "#4099ff", power=6, radius=.001)
            for j in range(8):
                s.lamp((j-3, 2, 2), power=.00001 if j < 7 or extra else 0)
            return s.scene, s.view

        a, b = pose(False), pose(True)
        with Renderer(96, 54, 128, 1, subframes=8) as r:
            reference = r.render(*a).astype(float)
            for pair in ([a, b], [b, a]):
                actual = r.expose(pair*4, 0)
                # Slight differences remain in the sampled shadow edges.
                self.assertLess(np.abs(actual-reference).mean(), .1)

    def test_steady_soft_shadows_keep_all_sample_positions(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def pose(kind, extra):
            s = Stage(0, 1)
            s.camera((0, -6, 4), (0, 0, .25), 42)
            pos = (-1.65, -.7, 2.4)
            area = kind == "area"
            s.light(power=6 if area else 0, ambient=.025, fog=0,
                    area_radius=.48 if area else 0, area_position=pos)
            s.add("box", "#bdc5d6", (0, 0, -.125), (5, 5, .125), roughness=.92)
            s.add("box", "#b94e18", (0, 0, .8), (.3, .32, .8), roughness=.8)
            if not area:
                s.lamp(pos, "#6ecbff", power=6, radius=.04 if kind == "tube" else .48,
                       to=(-1.65, 1.9, 2.4) if kind == "tube" else None)
            # Identical dim bulbs give both turns the same lamp bytes. The
            # shadow cache must still distinguish the steady emitter's poses.
            for _ in range(7 + extra):
                s.lamp((0, 2, 2), power=.00001, radius=.001)
            s.scene._static_token = object()
            return s.scene, s.view

        with Renderer(128, 72, 256, 1, lighting="gi", gi_samples=2, subframes=8) as r:
            for kind in ("tube", "bulb", "area"):
                with self.subTest(kind=kind):
                    reference = r.render(*pose(kind, False)).astype(int)
                    actual = r.render(*pose(kind, True))
                    self.assertEqual(len(r._turns[1]), 2)
                    self.assertLess(np.abs(actual-reference).mean(), .01)

    def test_steady_lamps_leave_room_for_whole_bulbs(self):
        from ashen_core.renderer import _steady_lamps
        # Two bright spots, fourteen bulbs and ten dim spots fill two
        # turns exactly. Removing two dim spots lets both bright ones repeat.
        maps = np.array([1]*2 + [6]*14 + [1]*8)
        power = np.array([8, 7]+[1]*22)
        sets = [list(range(9))+[16, 17, 18, 19], list(range(9, 16))+[20, 21, 22, 23]]
        steady, groups = _steady_lamps(sets, maps, 48, power)
        self.assertEqual(steady, [0, 1])
        self.assertEqual(sorted(steady+groups[0]+groups[1]), list(range(24)))
        for group in groups:
            self.assertEqual(maps[steady+group].sum(), 48)
        self.assertEqual(_steady_lamps(sets, maps, 48, np.ones(24)), ([], sets))
        # One extra six-face bulb leaves no room for even one steady spot.
        maps = np.array([1]+[6]*15)
        sets = [list(range(8)), list(range(8, 16))]
        self.assertEqual(_steady_lamps(sets, maps, 48, power), ([], sets))

    def test_custom_shader_keeps_dark_lamp_slots(self):
        from ashen_core import Renderer
        from studio.direct import shader
        s = lighting_stage()
        s.light(power=0, ambient=0)
        source = shader({"GLSL_MATERIAL": "aglow = vec3(view.room.x);"})
        with Renderer(96, 54, 128, 1, subframes=4, source=source) as r:
            empty = r.render(s.scene, s.view)
            s.lamp((0, 0, 2), power=0)
            lit = r.render(s.scene, s.view)
            self.assertGreater(lit.mean(), empty.mean()+10)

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

    def test_metal_and_glass_reflections_need_light_in_each_channel(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(r, env=(0, 0, 0), lamp=False, ambient=0, glass=False):
            s = Stage(0, 1)
            s.camera((0, -5, 1.7), (0, 0, .5), 43)
            s.light(power=0, ambient=ambient, fog=0, horizon=env, zenith=env)
            if lamp:
                s.lamp((-1, -2, 2.5), "#ff0000", power=4)
            for x, rough in ((-1.6, .02), (0, .55), (1.6, 1)):
                s.add("sphere", "#ffffff", (x, 0, .95), .71, roughness=rough,
                      transmission=float(glass), metallic=float(not glass))
            s.water(color="#000000")
            return r.render(s.scene, s.view, shadows=False)

        for mode in ("raster", "reflections", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 128, 1, lighting=mode, gi_samples=1,
                                                   subframes=2, bloom=0) as r:
                for glass in (False, True):
                    with self.subTest(glass=glass):
                        # Allow one level of dither, including in the planar mirror.
                        self.assertLessEqual(draw(r, glass=glass).max(), 1)
                        for image in (draw(r, lamp=True, glass=glass), draw(r, env=(.62, 0, 0), glass=glass)):
                            self.assertLessEqual(image[..., 1:].max(), 1)
                            if not glass and mode != "raster":
                                self.assertGreater(image[30, 80, 0], 20)
                            self.assertGreater(image[:55, :, 0].max(), 20)
                            self.assertGreater(image[71:, :, 0].max(), 20)
                if mode != "raster":
                    self.assertGreater(draw(r, ambient=.12)[30, 80, 1], 20)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_sun_disk_fades_in_sky_and_reflection_panorama(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        s = Stage(0, 1)
        s.camera((0, -4, 0), (0, 0, 0), 45)
        # Keep a reflective surface in frame so High needs the panorama.
        s.add("sphere", "#ffffff", (1, 0, 0), .4, metallic=1, roughness=.05)
        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 128, 1, lighting=mode, gi_samples=1,
                                                   subframes=2, bloom=0) as r:
                def draw(power, color=(1, 1, 1), direction=(0, 1, 0)):
                    s.light(direction=direction, power=power, color=color, ambient=0, fog=0,
                            horizon=(0, 0, 0), zenith=(0, 0, 0))
                    image = r.render(s.scene, s.view, shadows=False)
                    peaks = [image[45, 80, 0]]
                    if mode == "gi":
                        peaks.append(np.frombuffer(r.sky_panorama.read(), "f2")[::4].max())
                    return image, peaks

                lit, full = draw(2)
                _, dim = draw(.4)
                off, dark = draw(0)
                for a, b, c in zip(full, dim, dark):
                    self.assertGreater(a, b)
                    self.assertGreater(b, c)
                np.testing.assert_array_equal(draw(2, color=(0, 0, 0))[0], off)
                np.testing.assert_array_equal(draw(0, direction=(0, -1, 0))[0], off)
                np.testing.assert_array_equal(draw(2)[0], lit)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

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
