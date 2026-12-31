"""A shutter laid out at a few times must give, at any time between, the rows the pose of that time would have."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from test_sculpt import Sculpted

TIMES = -.5, 0, .5
PICTURE = 1920, 1080


class Between(Sculpted):
    def renderer(self, subframes=1):
        from ashen_core.renderer import Renderer
        with mock.patch.dict(os.environ, ASHEN_THREE_POSES="1"):      # asks a context that can fill in
            r = Renderer(160, 120, 512, lifelike=True, subframes=subframes)
        self.addCleanup(r.close)
        if r.ctx.version_code < 430:
            self.skipTest("This OpenGL has no compute shaders")
        return r

    def pose(self, u, prop=True, extra=False, sweep=14, lens=None, fov=None):
        """The sculpture as it bends through the shutter, by `sweep` degrees of the neck, a thing that turns beside it and
        a camera that moves. 14 degrees in the 1/48 s of a film shutter are 670 a second. `lens` gives what else the scene
        says at that time."""
        from studio.direct import Stage
        stage = Stage(1.3, 2)
        bend = {"neck": [0, 30+sweep*(u+.4*u*u), 0]}
        for name, mesh in self.made.at(1.3, pose=bend, wind=(3, 1, 0))[0].items():
            stage.add(mesh, name=name)
        if prop:
            stage.add(self.made.meshes["ball"], name="prop")
            item = stage.scene.objects[-1]
            item.transform = Rotation.from_euler("x", 150*u, degrees=True).as_matrix()*4
            item.position = np.array([.3+.05*u, -.2, .1+.04*u*u])
        if extra:
            stage.add(self.made.meshes["ball"], name="extra")
        camera = stage.view
        eye = np.asarray(camera.eye, float)+np.array([.06*u, .02*u*u, 0])
        stage.scene._static_token = object()
        vars(stage.scene).update(lens(u) if lens else {})
        return stage.scene, type(camera)(tuple(eye), camera.target, fov or camera.fov, camera.near, camera.far)

    def poses(self, times=TIMES, **more):
        return [self.pose(u, **more) for u in times]

    def rows(self, r):
        rows = np.frombuffer(r._buffers[0].read(), "f4")
        still = np.frombuffer(r._buffers[1].read(), "f4").reshape(-1, 4)
        offsets = [np.frombuffer(b.read(), "f4").reshape(-1, 3).copy() for b in r._buffers[2]]
        return rows.reshape(len(still), -1).copy(), still.copy(), offsets

    def far(self, times, between, **more):
        """The most by which the rows at times between are off, in pixels and in metres."""
        expected, r = self.renderer(), self.renderer()
        span = r.span(self.poses(times, **more), times)
        pixels = metres = 0
        for u in between:
            (rows, *_), camera = self.exact(expected, u, **more)
            r._make_current()
            span.lay(u)
            got = self.rows(r)[0]
            pixels, metres = max(pixels, self.off(rows[:, :3], got[:, :3], camera)), max(metres, np.abs(got[:, :3]-rows[:, :3]).max())
        return pixels, metres

    def exact(self, r, u, **more):
        scene, camera = self.pose(u, **more)
        r._make_current()
        r._load(r._geometry(scene, True, camera))
        return self.rows(r), camera

    def off(self, one, other, camera):
        """How far apart two sets of points are in a picture, in its pixels."""
        matrix = camera.matrix(PICTURE[0]/PICTURE[1])
        a, b = (np.c_[p, np.ones(len(p))] @ matrix.T for p in (one, other))
        return np.abs((a[:, :2]/a[:, 3:]-b[:, :2]/b[:, 3:])*np.divide(PICTURE, 2)).max()

    def check(self, times, pixels, metres):
        expected = self.renderer()
        r = self.renderer()
        span = r.span(self.poses(), TIMES)
        for u in times:
            (rows, still, offsets), camera = self.exact(expected, u)
            r._make_current()
            span.lay(u)
            got, beside, moved = self.rows(r)
            self.assertEqual(got.shape, rows.shape)
            self.assertLessEqual(self.off(rows[:, :3], got[:, :3], camera), pixels, u)
            self.assertLessEqual(np.abs(got[:, :3]-rows[:, :3]).max(), metres, u)
            np.testing.assert_allclose(got[:, 3:6], rows[:, 3:6], rtol=0, atol=3e-2)
            np.testing.assert_allclose(got[:, 6:11], rows[:, 6:11], rtol=0, atol=2e-2)
            np.testing.assert_array_equal(got[:, (11, 14, 15)], rows[:, (11, 14, 15)])
            np.testing.assert_array_equal(got[:, 16:], rows[:, 16:])
            np.testing.assert_allclose(beside, still, rtol=0, atol=2e-2)
            for a, b in zip(offsets, moved, strict=True):
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-4)
            np.testing.assert_allclose(span.camera(u).eye, camera.eye, rtol=0, atol=1e-12)

    def test_the_times_that_were_laid_out_give_their_own_poses(self):
        self.check(TIMES, .002, 2e-7)

    def test_times_between_follow_the_poses(self):
        self.check((-.4, -.25, .1, .35), .1, 2e-4)

    def test_more_poses_follow_a_faster_bend(self):
        """A bend of 50 degrees through the shutter goes past what three poses can follow. Five follow it."""
        between = -.375, -.125, .125, .375
        three, five = (self.far(times, between, sweep=50)[0] for times in (TIMES, (-.5, -.25, 0, .25, .5)))
        self.assertGreater(three, .1)
        self.assertLessEqual(five, .1)

    def test_a_thing_that_turns_goes_by_its_matrix(self):
        """150 degrees through the shutter. Its points go round with it, not along a curve through three places."""
        expected, r = self.renderer(), self.renderer()
        span = r.span(self.poses(), TIMES)
        r._make_current()
        for u in (-.25, .25):
            (rows, *_), _ = self.exact(expected, u)
            (alone, *_), _ = self.exact(expected, u, prop=False)
            r._make_current()
            span.lay(u)
            got = self.rows(r)[0]
            self.assertGreater(len(rows), len(alone))
            np.testing.assert_allclose(got[len(alone):, :3], rows[len(alone):, :3], rtol=0, atol=2e-6)

    def test_poses_with_other_rows_are_refused(self):
        from ashen_core.between import Unlike
        r = self.renderer()
        with self.assertRaisesRegex(Unlike, "rows"):
            r.span([self.pose(-.5), self.pose(0), self.pose(.5, extra=True)], TIMES)

    def test_the_other_poses_choose_the_curve(self):
        from ashen_core.between import Unlike
        every = [i/8-.5 for i in range(9)]
        curves = TIMES, (-.5, -.25, 0, .25, .5)
        r = self.renderer()
        def span(height, sweep):
            return r.span([self.pose(u, prop=False, sweep=sweep) for u in every], every, curves=curves, height=height)
        self.assertEqual(len(span(1080, 14).times), 3)
        self.assertEqual(len(span(1080, 80).times), 5)                # three do not follow this bend, five do
        self.assertEqual(len(span(2, 80).times), 3)                   # in a picture two dots high nobody could tell
        with self.assertRaisesRegex(Unlike, "stray"):
            span(2160, 150)

    def test_a_frame_between_looks_like_one_of_exact_poses(self):
        samples = 8
        times = [(i+.5)/samples-.5 for i in range(samples)]
        expected, r = self.renderer(samples), self.renderer(samples)
        exact = expected.submit((self.pose(u) for u in times), 1.3)()
        span = r.span(self.poses(), TIMES)
        got = r.submit(((span.at(u), None) for u in times), 1.3)()
        difference = np.abs(np.asarray(got, int)-np.asarray(exact, int))
        self.assertLessEqual(difference.mean(), .1)
        self.assertLessEqual((difference.max(-1) > 8).mean(), .002)
        still = expected.submit((self.pose(0) for _ in times), 1.3)()
        self.assertGreater(np.abs(np.asarray(still, int)-np.asarray(exact, int)).mean(), 4*difference.mean())
        again = r.submit((self.pose(u) for u in times), 1.3)()       # the usual way still works after a span
        np.testing.assert_array_equal(again, exact)

    def pull(self, u):
        """A wide opening, and a focus that moves from well before the sculpture to well behind it."""
        away = float(np.linalg.norm(np.subtract(self.pose(0)[1].target, self.pose(0)[1].eye)))
        return {"aperture_mm": away*6, "focus_m": away*(1+1.6*u)}

    def test_the_focus_moves_along_within_the_shutter(self):
        samples = 16
        times = [(i+.5)/samples-.5 for i in range(samples)]
        expected, r = self.renderer(samples), self.renderer(samples)
        still = dict(prop=False, sweep=0, lens=self.pull, fov=5)
        exact = np.asarray(expected.submit((self.pose(u, **still) for u in times), 1.3)(), int)
        span = r.span(self.poses(**still), TIMES)
        got = np.asarray(r.submit(((span.at(u), None) for u in times), 1.3)(), int)
        held = np.asarray(expected.submit((self.pose(u, prop=False, sweep=0, lens=lambda _: self.pull(0), fov=5) for u in times), 1.3)(), int)
        self.assertGreater(np.abs(held-exact).mean(), .2)          # a focus that stands still would show
        self.assertLess(np.abs(got-exact).mean(), .1*np.abs(held-exact).mean())

    def test_a_focus_that_jumps_is_refused(self):
        from ashen_core.between import Unlike
        every = [i/8-.5 for i in range(9)]
        curves = TIMES, (-.5, -.25, 0, .25, .5)
        r = self.renderer()
        def jump(u):
            return {**self.pull(0), "focus_m": self.pull(0)["focus_m"]*(3 if u > .3 else 1)}
        with self.assertRaisesRegex(Unlike, "focus"):
            r.span([self.pose(u, prop=False, sweep=0, lens=jump) for u in every], every, curves=curves, height=1080)
        self.assertEqual(r._keys, {})

    def test_a_still_scene_is_left_to_the_usual_way(self):
        # All its poses share one token, and once laid out its rows are only on the card.
        poses = self.poses(prop=False, sweep=0)
        for scene, _ in poses:
            scene._static_token = poses[0][0]._static_token
        r = self.renderer(3)
        for _ in range(2):                              # a second frame finds it laid out by the first
            with self.assertRaisesRegex(ValueError, "nothing moves but the camera"):
                r.span(poses, TIMES)
            self.assertGreater(r.expose(poses, 1.3).std(), 0)

    def test_poses_that_differ_beside_the_rows_are_refused(self):
        from ashen_core.between import Unlike
        r = self.renderer()
        for name, at in (("softness", lambda u: .27+u), ("area_radius", lambda u: max(0, u)), ("all_sharp", lambda u: u > 0)):
            with self.subTest(name=name), self.assertRaisesRegex(Unlike, name):
                r.span(self.poses(lens=lambda u: {name: at(u)}), TIMES)

    def test_no_room_on_the_card_is_refused_and_given_back(self):
        from ashen_core.between import Unlike
        r = self.renderer()
        r.span(self.poses(), TIMES)
        self.assertTrue(r._keys)
        with mock.patch.dict(os.environ, ASHEN_THREE_POSES_MIB="1"), mock.patch.object(r.ctx, "buffer", wraps=r.ctx.buffer) as made:
            with self.assertRaisesRegex(Unlike, "room"):
                r.span(self.poses(), TIMES)
        self.assertEqual(r._keys, {})
        self.assertFalse([call for call in made.call_args_list if call.kwargs.get("reserve", 0) > 1 << 20])

    def test_what_the_card_says_is_free_counts(self):
        from ashen_core import between
        with mock.patch.object(between, "free", lambda ctx: between.SPARE+(5 << 20)):
            self.assertEqual(between.room(None, 1 << 20), 6 << 20)
        with mock.patch.object(between, "free", lambda ctx: None):
            self.assertEqual(between.room(None, 0), between.MOST << 20)

    def answering(self, *numbers):
        """A driver that writes `numbers` when asked what is free."""
        def ask(name, said):
            for k, number in enumerate(numbers):
                said[k] = number
        return ask

    def test_a_card_with_nothing_free_has_no_room(self):
        from ashen_core import between
        for extension in ("GL_NVX_gpu_memory_info", "GL_ATI_meminfo"):
            ctx = mock.Mock(extensions={extension})
            with self.subTest(extension=extension):
                with mock.patch.object(between, "_integers", lambda: self.answering(0)):
                    self.assertEqual(between.free(ctx), 0)
                    self.assertLess(between.room(ctx, 0), 1)
                with mock.patch.object(between, "_integers", lambda: self.answering()):       # a name it does not answer
                    self.assertIsNone(between.free(ctx))

    def test_without_a_library_to_ask_through_the_card_has_not_said(self):
        from ashen_core import between
        ctx = mock.Mock(extensions={"GL_NVX_gpu_memory_info"})
        between._integers.cache_clear()
        self.addCleanup(between._integers.cache_clear)
        with mock.patch.object(between.ct, "CDLL", side_effect=OSError("not here")):
            self.assertIsNone(between.free(ctx))
        r = self.renderer()
        with mock.patch.object(r, "_software", False), mock.patch.object(between, "_integers", side_effect=OSError("not here")):
            self.assertTrue(r.span(self.poses(), TIMES))

    def test_a_card_that_refuses_is_not_the_end(self):
        import moderngl
        from ashen_core.between import Unlike
        r = self.renderer()
        real = r.ctx.buffer
        def refuses(data=None, reserve=0, dynamic=False):
            if reserve > 1 << 16:
                raise moderngl.Error("out of memory")
            return real(data, reserve=reserve, dynamic=dynamic)
        with mock.patch.object(r.ctx, "buffer", refuses), self.assertRaisesRegex(Unlike, "room"):
            r._make_current()
            r._key(0, 1 << 20)
        self.assertEqual(r._keys, {})
        with mock.patch.object(type(r.ctx), "error", "GL_OUT_OF_MEMORY"), self.assertRaisesRegex(Unlike, "room"):
            r.span(self.poses(), TIMES)
        self.assertEqual(r._keys, {})

    def test_a_pose_made_here_gets_the_room_back(self):
        r = self.renderer()
        r.span(self.poses(), TIMES)
        r.submit([self.pose(0)], 1.3)()
        self.assertEqual(r._keys, {})


RUNNER = """DURATION = 1

def build(s, t):
    s.camera((.3, -3.2, 1.1), (0, 0, .9), 34)
    s.light((-.75, .5, .7), 3, ambient=.4)
    s.floor("#384453", roughness=.4, grain=.85)
    s.person((-.6+t, 0, 0), heading=90, motion="run", color="#982d19")
"""


class Film(Sculpted):
    """The switch, as a shot is drawn: ASHEN_THREE_POSES puts "three_poses" into the plan."""
    def frame(self, **more):
        from studio.direct import Script
        from studio.quality import resolve
        from studio.render import Drawing
        Between.renderer(self)                                        # skips where there are no compute shaders
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"runner.py"
            path.write_text(RUNNER)
            plan, settings = resolve(dict(subframes=16), "render", "full", 160, 90, 24, 24)
            plan.update(more)
            report = {}
            with mock.patch.dict(os.environ, ASHEN_THREE_POSES="1"), \
                 Drawing(Script(str(path)), plan, settings, (160, 90), "full", report=report) as drawing:
                picture, = drawing.pictures([.5])
        return np.asarray(picture, int), report

    def test_the_switch_fills_the_shutter_in(self):
        exact, plain = self.frame()
        got, report = self.frame(three_poses=True)
        self.assertNotIn("three_poses", plain)
        self.assertEqual(sum(report["three_poses"]["filled_from"].values()), 1, report["three_poses"])
        self.assertLessEqual(np.abs(got-exact).mean(), .2)

    def test_without_room_on_the_card_every_subframe_is_posed(self):
        exact, _ = self.frame()
        with mock.patch.dict(os.environ, ASHEN_THREE_POSES_MIB="1"):
            got, report = self.frame(three_poses=True)
        np.testing.assert_array_equal(got, exact)
        self.assertIn("no room on the card for the poses", report["three_poses"]["not_because"])


if __name__ == "__main__":
    unittest.main()
