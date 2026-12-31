"""Hair and what has faces, bent on the card, must look as bent the usual way, and give the same every time."""
from copy import copy
import os
import unittest
from unittest import mock
import weakref

import numpy as np

from test_sculpt import BENT, Sculpted


class CardHair(Sculpted):
    @classmethod
    def setUpClass(cls):
        # What these tests do to the sculpture, and what is worked out from it and kept on its meshes, must not reach the
        # tests that come after: build() hands everybody the same meshes until it is made to forget them.
        from studio import sculpture

        def forget():
            sculpture.planned.cache_clear()
            sculpture._build.__wrapped__.cache_clear()

        forget()
        cls.addClassCleanup(forget)
        super().setUpClass()
        # Fur lies close. Let locks of it hang loose and long, as the hair of a person does.
        cls.made.at(1.3, pose=BENT)         # ties the fur to the bones
        fur = cls.made.meshes["fur"]
        bind, rng = fur.bind.copy(), np.random.default_rng(3)
        bind["loose"] = np.where(rng.random(len(bind)) < .1, 0, rng.random(len(bind)))
        bind["fall"] = rng.uniform(.004, .5, len(bind))
        bind["own"] = rng.integers(0, 65536, len(bind))
        fur.bind = bind

    def renderer(self, card):
        from ashen_core.renderer import Renderer
        with mock.patch.dict(os.environ, {"ASHEN_CARD_HAIR": "1" if card else ""}):
            r = Renderer(160, 120, 512, lifelike=True)
        self.addCleanup(r.close)
        if card and r._card is None:
            self.skipTest("This OpenGL has no compute shaders")
        return r

    def stage(self, pose=BENT, gust=(3, 1, 0), turn=None):
        """The sculpture in a pose, its hair blown by `gust` and swinging behind the bones."""
        from studio.bones import Bent
        from studio.direct import Stage
        stage = Stage(1.3, 2)
        for name, mesh in self.made.at(1.3, pose=pose)[0].items():
            bones = mesh.bones.copy()
            bones[:, 14, :3] = gust
            bones[:, 4:13, 3] += np.tile(np.float32([.01, -.006, .004]), 3)*np.repeat(np.float32([1, 2, 3]), 3)
            stage.add(Bent(mesh.rest, None, bones, (mesh.rest.positions[:64], mesh.rest.bind[:64])), name=name)
        if turn is not None:
            for item in stage.scene.objects:
                item.transform, item.position = turn, np.array([.3, -.2, .1])
        return stage

    def rows(self, r, stage):
        """The rows the card holds for drawing, what goes beside them and the balls around the parts."""
        stage.scene._static_token = object()
        r._make_current()
        geometry = r._geometry(stage.scene, True, stage.view)
        spheres, kinds = geometry.spheres.copy(), sorted(geometry.life)
        r._load(geometry)
        rows = np.frombuffer(r._refilled["vertices"].read(), "f4").copy()
        still = np.frombuffer(r._refilled["still"].read(), "f4").reshape(-1, 4).copy()
        return rows.reshape(len(still), -1), still, spheres, kinds

    def close(self, a, b):
        rows, still, spheres, kinds = a
        self.assertEqual(kinds, b[3])
        self.assertEqual(rows.shape, b[0].shape)
        np.testing.assert_allclose(b[0][:, :3], rows[:, :3], rtol=0, atol=2e-5)        # metres
        np.testing.assert_allclose(b[0][:, 3:6], rows[:, 3:6], rtol=0, atol=2e-3)
        np.testing.assert_array_equal(b[0][:, 6:], rows[:, 6:])
        np.testing.assert_allclose(b[1], still, rtol=0, atol=2e-5)
        np.testing.assert_allclose(b[2], spheres, rtol=0, atol=2e-5)

    def test_it_is_off_unless_asked_for(self):
        r = self.renderer(False)
        self.assertIsNone(r._card)

    def test_a_context_with_compute_shaders_is_asked_for(self):
        """Some drivers give exactly the version that is asked for, and 4.1 has no compute shaders."""
        from ashen_core import renderer
        usual = renderer.create_standalone_context
        for on, refused, expected in ((False, 0, [410]), (True, 0, [430]), (True, 430, [430, 410])):
            asked = []

            def made(require):
                asked.append(require)
                if require == refused:
                    raise RuntimeError("This card has no such version")
                return usual(require=require)

            with mock.patch.object(renderer, "create_standalone_context", made):
                self._asks(on)
            self.assertEqual(asked, expected)

    def _asks(self, on):
        from ashen_core.renderer import Renderer
        with mock.patch.dict(os.environ, {"ASHEN_CARD_HAIR": "1" if on else ""}):
            self.addCleanup(Renderer(160, 120, 512, lifelike=True).close)

    def test_the_hair_of_this_sculpture_hangs_and_swings(self):
        """Else the tests below would not reach the hanging."""
        bind = self.made.meshes["fur"].bind
        self.assertGreater(((bind["loose"] > 0) & (bind["fall"] > 0)).mean(), .5)
        usual = self.renderer(False)
        self.assertFalse(np.array_equal(self.rows(usual, self.stage())[0], self.rows(usual, self.stage(gust=(-3, 0, 0)))[0]))

    def test_the_card_gives_the_rows_of_the_usual_way(self):
        from ashen_core import cardhair
        usual, card = self.renderer(False), self.renderer(True)
        turn = np.array([[0, -1.2, 0], [1.2, 0, 0], [0, 0, 1.2]])
        for settings in (dict(), dict(pose={"neck": [20, -40, 10]}, gust=(-8, 0, 2), turn=turn)):
            expected = self.rows(usual, self.stage(**settings))
            with mock.patch.object(cardhair.CardHair, "run", autospec=True, side_effect=cardhair.CardHair.run) as used:
                got = self.rows(card, self.stage(**settings))
            self.assertTrue(used.called)
            self.close(expected, got)

    def test_the_card_is_told_before_the_lids_are_found(self):
        """It works while this side finds the lids and makes its own rows, and is told only once. A driver may hold commands
        back until it is asked to send them."""
        from ashen_core import cardhair, openness
        card, seen = self.renderer(True), []
        lidded, start = openness.lidded, cardhair.CardHair.start

        def found(scene, *card):
            seen.append("lids")
            return lidded(scene, *card)

        def told(*args):
            seen.append("card")
            return start(*args)

        with mock.patch.object(openness, "lidded", found), mock.patch.object(cardhair.CardHair, "start", told), \
                mock.patch.object(cardhair, "_sent", lambda: seen.append("sent")):
            self.rows(card, self.stage())
        self.assertEqual(seen, ["card", "sent", "lids"])

    def test_telling_the_card_early_gives_the_same_rows(self):
        from ashen_core import deform
        early, late = self.renderer(True), self.renderer(True)
        turn = np.array([[0, -1.2, 0], [1.2, 0, 0], [0, 0, 1.2]])
        for settings in (dict(), dict(pose={"neck": [20, -40, 10]}, gust=(-8, 0, 2), turn=turn)):
            got = self.rows(early, self.stage(**settings))
            with mock.patch.object(deform.Spread, "ahead", lambda *args, **kwargs: []):
                expected = self.rows(late, self.stage(**settings))
            self.assertEqual(got[3], expected[3])
            for a, b in zip(got[:3], expected[:3]):
                self.assertEqual(a.tobytes(), b.tobytes())

    def test_rows_the_card_makes_are_not_measured_here(self):
        """The card gives the ends of its parts, so their rows here, which nothing fills, are not looked through."""
        from ashen_core import renderer
        r, usual = self.renderer(True), self.renderer(False)
        measured, whole, jobs, run = [], renderer._bounds, [], r._card.run

        def bounds(vertices, starts):
            measured.append(len(vertices))
            return whole(vertices, starts)

        def ran(some, wide):
            jobs.extend(some)
            return run(some, wide)

        with mock.patch.object(renderer, "_bounds", bounds), mock.patch.object(r._card, "run", ran):
            got = self.rows(r, self.stage())
        self.assertTrue(jobs)
        self.assertEqual(sum(measured), len(got[0])-sum(job["rows"] for job in jobs))
        self.close(self.rows(usual, self.stage()), got)

    def test_the_same_again_is_the_same_to_the_last_bit_and_a_change_is_seen(self):
        card = self.renderer(True)
        first = self.rows(card, self.stage())
        again = self.rows(card, self.stage())
        for a, b in zip(first[:3], again[:3]):
            self.assertEqual(a.tobytes(), b.tobytes())
        for other in (dict(gust=(-3, 0, 0)), dict(pose={"neck": [0, 49, 0]})):      # other bones
            self.assertFalse(np.array_equal(self.rows(card, self.stage(**other))[0], first[0]))
        # Other rows at rest: what the card holds from before must not come back.
        usual = self.renderer(False)
        fur = self.made.meshes["fur"]
        old = fur.positions
        self.addCleanup(setattr, fur, "positions", old)
        fur.positions = old*np.float32(1.05)
        changed = self.rows(card, self.stage())
        self.assertFalse(np.array_equal(changed[0], first[0]))
        self.close(self.rows(usual, self.stage()), changed)

    def moved(self):
        """The part whose points a new shape of a film frame moves."""
        return "fur"

    def test_new_points_upload_only_what_moves(self):
        """A new shape of the hair in each frame gives new points and normals. The rest of each row stays on the card."""
        from studio.shapes import Formed
        usual, card = self.renderer(False), self.renderer(True)
        name = self.moved()
        base = self.made.meshes[name]

        def shaped(much):
            step = np.asarray(base.positions, "f4")*np.float32(much)
            return Formed(base, [(1., np.arange(len(step)), step, np.zeros_like(step), None)])

        def put(mesh):
            self.made.meshes[name] = mesh
            self.made.last = (None, None)

        self.addCleanup(put, base)
        put(shaped(.01))
        self.rows(card, self.stage())
        first = card._card.held
        put(shaped(.02))
        moved = self.rows(card, self.stage())
        self.assertLessEqual(card._card.held-first, .5*first)       # all of the part again would be as much as at first
        self.close(self.rows(usual, self.stage()), moved)
        held = card._card.held
        for _ in range(2):
            self.made.last = (None, None)
            self.rows(card, self.stage())
        self.assertEqual(card._card.held, held, "the next poses of the same shape upload nothing")
        for much in (.03, .04, .05):
            put(shaped(much))
            self.rows(card, self.stage())
        self.assertLessEqual(card._card.held, held+(held-first), "old shapes do not stay on the card")

    def one_posed_so(self, change):
        """The sculpture as ever but for the part under test, which `change` poses in a way of its own."""
        stage = self.stage()
        item = next(o for o in stage.scene.objects if o.mesh.rest is self.made.meshes[self.moved()])
        item.mesh = copy(item.mesh)
        change(item.mesh)
        return stage, item

    def stays_here(self, change):
        """The card leaves such a part alone, and it comes out as without the card."""
        from ashen_core import cardhair
        usual, card = self.renderer(False), self.renderer(True)
        plain = self.rows(usual, self.stage())[0]
        stage, item = self.one_posed_so(change)
        self.assertFalse(cardhair.takes(item, card._card))
        expected = self.rows(usual, stage)
        self.assertFalse(np.array_equal(expected[0], plain), "what is asked of the part does not reach its rows")
        with mock.patch.object(cardhair.CardHair, "run", autospec=True, side_effect=cardhair.CardHair.run) as used:
            got = self.rows(card, self.one_posed_so(change)[0])
        for call in used.call_args_list:
            self.assertNotIn(self.moved(), [name for name, mesh in self.made.meshes.items()
                                            if any(job["mesh"].card[0] is mesh for job in call.args[1])])
        self.close(expected, got)

    def test_a_curtain_of_long_hair_behind_the_bones_stays_on_this_side(self):
        from studio.curtain import DOWN, MARK, WAYS
        rows = -(-2*WAYS*DOWN//5)
        curtain = np.zeros((rows+1, 18, 4), "f4")
        curtain[1:, :15].reshape(-1, 3, 4)[:, 0, 3] = .02            # every lock hangs 2 cm to the side
        curtain[0, 0] = 0, 0, 100, 1
        curtain[0, 1, 1:3] = WAYS, DOWN
        curtain[0, 2, :3], curtain[0, 3, :3] = -100, 100
        curtain[-1, 16] = MARK, rows+1, 0, 0

        def change(mesh):
            mesh.bones = np.concatenate((mesh.bones, curtain))

        self.stays_here(change)

    def test_a_lean_to_the_side_a_camera_sees_stays_on_this_side(self):
        from studio.bones import MARK
        lean = np.zeros((2, 18, 4), "f4")
        lean[0].reshape(-1)[:24] = np.tile(np.float32([.02, 0, 0]), 8)      # all places round the part shift alike
        lean[1].reshape(-1)[:9] = MARK, 2, 2, 2, -1000, -1000, -1000, 1/2000, 1

        def change(mesh):
            mesh.bones = np.concatenate((mesh.bones, lean))

        self.stays_here(change)

    def test_points_moved_ahead_of_the_bones_stay_on_this_side(self):
        def change(mesh):
            rest = copy(mesh.rest)
            rest.looks = np.zeros(len(rest.positions), [("at", "u4"), ("p", "f4", 3)])
            rest.looks["at"], rest.looks["p"] = np.arange(len(rest.positions)), (.02, 0, 0)
            mesh.rest, mesh.amounts = rest, ((0, len(rest.looks), 1.),)

        self.stays_here(change)

    def test_arms_joined_to_a_trunk_stay_on_this_side(self):
        walls = np.zeros(40, "f4")
        walls[8:16] = 0, 0, 0, 1000, 0, 0, 0, 1000           # both joints reach all of the part
        walls[16:24] = 0, 0, .02, 0, 0, 0, .02, 0            # and lift it 2 cm each

        def change(mesh):
            rest = copy(mesh.rest)
            rest.join = walls.tobytes(), np.ones(len(rest.positions), "u1")
            mesh.rest = rest
            mesh.bones = mesh.bones.copy()
            mesh.bones[0, 13, 2] = 1                                        # how far the arms are lifted

        self.stays_here(change)

    def test_the_bones_an_array_names_are_looked_up_once(self):
        """Every pose asks which bone a part names last. Reading all its points for that each time costs tens of milliseconds."""
        class Counted(np.ndarray):
            reads = 0

            def __getitem__(self, key):
                if isinstance(key, str):
                    type(self).reads += 1
                return super().__getitem__(key)

        card = self.renderer(True)._card
        bind = np.zeros(1000, [("bone", "u4"), ("rest", "f4", 8)])
        bind["bone"][7] = 5
        counted = bind.view(Counted)
        self.assertEqual((card.top_bone(counted), card.top_bone(counted)), (5, 5))
        self.assertEqual(Counted.reads, 1)
        other = bind.copy()
        other["bone"][3] = 9
        self.assertEqual(card.top_bone(other), 9)      # a new array is read again
        ref = weakref.ref(other)
        del other
        self.assertIsNone(ref())

    def test_the_picture_is_the_same(self):
        pictures = []
        for on in (False, True):
            r = self.renderer(on)
            stage = self.stage()
            pictures.append(np.asarray(r.render(stage.scene, stage.view), float)[..., :3])
        difference = np.abs(pictures[0]-pictures[1])
        self.assertLess(difference.mean(), .1)
        self.assertLess(np.percentile(difference, 99.9), 6)


class CardFaces(CardHair):
    """The same for what has faces, whose sums the card gathers to turn the normals where the body stretches."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Let the collar and the strap hang and swing a little, as loose cloth does, and leave a few points without a side.
        cls.made.at(1.3, pose=BENT)
        rng = np.random.default_rng(5)
        for name in ("collar", "strap"):
            mesh = cls.made.meshes[name]
            bind = mesh.bind.copy()
            bind["loose"] = np.where(rng.random(len(bind)) < .3, 0, .4*rng.random(len(bind)))
            bind["fall"] = rng.uniform(.004, .1, len(bind))
            bind["own"] = rng.integers(0, 65536, len(bind))
            mesh.bind = bind
        collar = cls.made.meshes["collar"]
        collar.normals = collar.normals.copy()
        collar.normals[::97] = 0

    def renderer(self, card, shapes=False, skin=False):
        from ashen_core import cardhair
        from ashen_core.renderer import Renderer
        few = mock.patch.object(cardhair, "FACES", 100)
        few.start()
        self.addCleanup(few.stop)
        with mock.patch.dict(os.environ, {"ASHEN_CARD_FACES": "1" if card else "", "ASHEN_CARD_HAIR": "",
                                          "ASHEN_CARD_SHAPES": "1" if shapes else "", "ASHEN_CARD_SKIN": "1" if skin else ""}):
            r = Renderer(160, 120, 512, lifelike=True)
        self.addCleanup(r.close)
        if card and r._card is None:
            self.skipTest("This OpenGL has no compute shaders")
        return r

    def _asks(self, on):
        from ashen_core.renderer import Renderer
        with mock.patch.dict(os.environ, {"ASHEN_CARD_FACES": "1" if on else "", "ASHEN_CARD_HAIR": ""}):
            self.addCleanup(Renderer(160, 120, 512, lifelike=True).close)

    def moved(self):
        return "collar"

    # What has faces the card moves ahead of the bones itself, see test_points_moved_before_the_bones_are_moved_on_the_card.
    test_points_moved_ahead_of_the_bones_stay_on_this_side = None

    def jobs(self, r, stage):
        from ashen_core import cardhair
        with mock.patch.object(cardhair.CardHair, "run", autospec=True, side_effect=cardhair.CardHair.run) as used:
            got = self.rows(r, stage)
        return got, [job["mesh"] for call in used.call_args_list for job in call.args[1]]

    def test_which_parts_go_and_how_much_stays_can_be_set(self):
        """Without settings only large parts with faces go to the card. ASHEN_CARD_FROM takes smaller ones too, and
        ASHEN_CARD_KEEP says how many MiB of parts at rest stay there."""
        from ashen_core import cardhair
        from ashen_core.renderer import Renderer
        for settings, expected, keeps in (({}, [], 2 << 30), ({"ASHEN_CARD_FROM": "100", "ASHEN_CARD_KEEP": "1"}, [0, 12], 1 << 20)):
            with mock.patch.dict(os.environ, {"ASHEN_CARD_FACES": "1", "ASHEN_CARD_HAIR": "", **settings}):
                r = Renderer(160, 120, 512, lifelike=True)
            self.addCleanup(r.close)
            if r._card is None:
                self.skipTest("This OpenGL has no compute shaders")
            self.assertEqual(r._card.keeps, keeps)
            got, meshes = self.jobs(r, self.stage())
            self.assertEqual(sorted(getattr(mesh, "alive", 0) for mesh in meshes), expected)
        self.close(self.rows(self.renderer(False), self.stage()), got)

    def test_the_card_bends_what_has_faces_and_leaves_skin_and_eyes(self):
        _, meshes = self.jobs(self.renderer(True), self.stage())
        kinds = sorted(getattr(mesh, "alive", 0) for mesh in meshes)
        self.assertEqual(kinds, [0, 12])                                            # the strap and the collar of cloth

    def test_what_the_card_cannot_bend_stays_on_this_side(self):
        from ashen_core.cardhair import takes
        from studio.bones import MARK as LEANS
        from studio.curtain import MARK as CURTAIN
        card = self.renderer(True)._card
        item = next(o for o in self.stage().scene.objects if o.mesh.rest is self.made.meshes["collar"])
        self.assertTrue(takes(item, card))
        posed = copy(item)
        posed.mesh = copy(item.mesh)
        posed.mesh.lit = True
        self.assertFalse(takes(posed, card), "lit")
        fur = next(o for o in self.stage().scene.objects if o.mesh.rest is self.made.meshes["fur"])
        with mock.patch.object(card, "hair", True):
            self.assertTrue(takes(fur, card))
            fur.mesh.amounts = ((0, 1, .5),)
            self.assertFalse(takes(fur, card), "hair moved before the bones")
        painted = copy(item)
        painted.finish_mask = 1
        self.assertFalse(takes(painted, card))
        for at, mark in (((0, 0), LEANS), ((16, 0), CURTAIN)):
            more = np.zeros((1, 18, 4), "f4")
            more[(0, *at)] = mark
            more[0, 16, 1] = 1
            posed = copy(item)
            posed.mesh = copy(item.mesh)
            posed.mesh.bones = np.concatenate((item.mesh.bones, more))
            self.assertFalse(takes(posed, card), mark)
        with mock.patch.object(item.mesh.rest, "join", (b"", b""), create=True):
            self.assertFalse(takes(item, card))

    def test_the_hair_of_this_sculpture_hangs_and_swings(self):
        collar = self.made.meshes["collar"]
        self.assertGreater(((collar.bind["loose"] > 0) & (collar.bind["fall"] > 0)).mean(), .5)
        usual = self.renderer(False)
        self.assertFalse(np.array_equal(self.rows(usual, self.stage())[0], self.rows(usual, self.stage(gust=(-3, 0, 0)))[0]))

    def test_the_same_again_is_the_same_to_the_last_bit_and_a_change_is_seen(self):
        card = self.renderer(True)
        first = self.rows(card, self.stage())
        again = self.rows(card, self.stage())
        for a, b in zip(first[:3], again[:3]):
            self.assertEqual(a.tobytes(), b.tobytes())
        for other in (dict(gust=(-3, 0, 0)), dict(pose={"neck": [0, 49, 0]})):
            self.assertFalse(np.array_equal(self.rows(card, self.stage(**other))[0], first[0]))
        usual = self.renderer(False)
        collar = self.made.meshes["collar"]
        old = collar.positions
        self.addCleanup(setattr, collar, "positions", old)
        collar.positions = old*np.float32(1.05)
        changed = self.rows(card, self.stage())
        self.assertFalse(np.array_equal(changed[0], first[0]))
        self.close(self.rows(usual, self.stage()), changed)

    def test_shapes_can_be_mixed_on_the_card(self):
        """With ASHEN_CARD_SHAPES the card adds the steps of the shapes to a part itself, and the rows come out as the
        usual way makes them. Without it this side mixes them."""
        from studio.shapes import Formed
        base, rng = self.made.meshes["collar"], np.random.default_rng(9)
        count = len(base.positions)

        def step(size, much):
            return (rng.random((size, 3))-.5).astype("f4")*np.float32(much)

        def change(much, share, coloured):
            at = np.sort(rng.choice(count, int(count*share), replace=False))
            return much, at, step(len(at), .003), step(len(at), .4), step(len(at), 1.5) if coloured else None

        def put(mesh):
            self.made.meshes["collar"] = mesh
            self.made.last = (None, None)

        self.addCleanup(put, base)
        usual, card = self.renderer(False), self.renderer(True, shapes=True)
        parts = [change(.7, .6, True), change(-.4, .5, False), change(1.3, .3, True)]
        for changes in (parts, [(.2, *parts[0][1:]), parts[2]], parts[1:2]):
            put(Formed(base, changes))
            expected = self.rows(usual, self.stage())
            here = Formed(base, changes)
            put(here)
            stage = self.stage()
            vars(here).pop("positions", None)              # this stage looks at a few of them itself
            got = self.rows(card, stage)
            self.assertNotIn("positions", vars(here), "mixed on this side as well")
            self.assertEqual(got[3], expected[3])
            rows, other = expected[0], got[0]
            self.assertLessEqual(np.abs(other[:, :3]-rows[:, :3]).max(), 1e-5)          # .01 mm
            lengths = np.linalg.norm(rows[:, 3:6], axis=1)*np.linalg.norm(other[:, 3:6], axis=1)
            cosine = np.einsum("ij,ij->i", rows[:, 3:6], other[:, 3:6])[lengths > 0]/lengths[lengths > 0]
            self.assertLessEqual(np.degrees(np.arccos(np.clip(cosine.astype("f8"), -1, 1))).max(), .1)
            self.assertLessEqual(np.abs(other[:, 6:9]-rows[:, 6:9]).max(), 1e-3)
            np.testing.assert_array_equal(other[:, 9:], rows[:, 9:])
            np.testing.assert_allclose(got[1], expected[1], rtol=0, atol=2e-5)
            np.testing.assert_allclose(got[2], expected[2], rtol=0, atol=2e-5)
        plain = Formed(base, parts)
        put(plain)
        stage = self.stage()
        vars(plain).pop("positions", None)
        self.rows(self.renderer(True), stage)
        self.assertIn("positions", vars(plain))

    def test_points_moved_before_the_bones_are_moved_on_the_card(self):
        """An elbow or a hand moves points by its `amounts` before the bones take them. The card moves them too, and
        measures the stretch of the faces from the part at rest, as the usual way does."""
        from ashen_core import cardhair
        from studio.muscles import CHANGE
        from studio.shapes import Formed
        base, rng = self.made.meshes["collar"], np.random.default_rng(13)
        count = len(base.positions)

        def run(share):
            rows = np.zeros(int(count*share), CHANGE)
            rows["at"] = np.sort(rng.choice(count, len(rows), replace=False))
            rows["p"] = (rng.random((len(rows), 3))-.5)*.01
            return rows

        first, second = run(.4), run(.2)
        looks = np.concatenate((first, second))
        amounts = [(0, len(first), .8), (len(first), len(second), -1.3)]
        tilted = (.7, first["at"], first["p"].copy(), first["p"]*40, None)

        def put(mesh):
            self.made.meshes["collar"] = mesh
            self.made.last = (None, None)

        def stage(moved):
            out = self.stage()
            for item in out.scene.objects:
                if moved and item.mesh.rest.corners is base.corners:
                    item.mesh.rest.looks, item.mesh.amounts = looks, moved
            return out

        self.addCleanup(put, base)
        usual, card = self.renderer(False), self.renderer(True, shapes=True)
        for formed in (False, True):
            for moved in (amounts, [(0, len(first), -.3)], amounts):
                put(Formed(base, [tilted]) if formed else base)
                plain = self.rows(usual, stage([]))[0]
                expected = self.rows(usual, stage(moved))
                self.assertFalse(np.array_equal(plain, expected[0]))
                got, meshes = self.jobs(card, stage(moved))
                self.assertTrue(any(vars(mesh).get("acts") for mesh in meshes), "bent on this side")
                rows, other = expected[0], got[0]
                self.assertEqual(got[3], expected[3])
                self.assertLessEqual(np.abs(other[:, :3]-rows[:, :3]).max(), 2e-5)
                self.assertLessEqual(np.abs(other[:, 3:6]-rows[:, 3:6]).max(), 2e-3)
                np.testing.assert_allclose(got[1], expected[1], rtol=0, atol=2e-5)
                np.testing.assert_allclose(got[2], expected[2], rtol=0, atol=2e-5)
            with mock.patch.object(cardhair.CardHair, "_acted", autospec=True, side_effect=AssertionError("moved for nothing")):
                self.rows(card, stage([]))

    def test_a_figure_with_one_skin_over_arm_and_trunk_stays_on_this_side(self):
        """The card has neither the join nor the one skin, so it must leave such a figure to the processor, and still bend
        what stands beside it."""
        from ashen_core import cardhair
        from studio.bones import Bent, outer
        from studio.sculpt import Figure as Sculpture
        from test_one_skin import Figure
        made = Figure()
        surface = np.tile(np.array([.8, .5, .4, 0, 0, -8], "f4"), (len(made.points), 1))
        corners = made.corners.ravel()

        def stage(join):
            rest = Sculpture(made.points, made.normals, surface, corners)
            rest.bind, rest.own = made.bind, np.arange(len(made.points))     # a part the card knows, as of a sculpture
            if join is not None:
                rest.join = join
            some = outer(made.points, made.bind, 3)
            out = self.stage()
            out.add(Bent(rest, None, made.bones(165), (made.points[some], made.bind[some])), name="figure")
            return out, rest

        usual, card = self.renderer(False), self.renderer(True, shapes=True, skin=True)
        self.assertTrue(cardhair.takes(stage(None)[0].scene.objects[-1], card._card), "it would go to the card without its join")
        self.assertFalse(cardhair.takes(stage(made.join())[0].scene.objects[-1], card._card))
        expected = self.rows(usual, stage(made.join())[0])
        alone = self.rows(usual, stage(made.join(whole=False))[0])
        self.assertFalse(np.array_equal(expected[0], alone[0]), "no one skin is laid")
        shown, rest = stage(made.join())
        got, meshes = self.jobs(card, shown)
        self.assertTrue(meshes, "nothing went to the card")
        self.assertFalse(any(mesh.card[0] is rest for mesh in meshes), "the figure went to the card")
        self.close(expected, got)
        drawn = stage(made.join())[0]
        picture = np.asarray(usual.render(drawn.scene, drawn.view), float)[..., :3]
        drawn = stage(made.join())[0]
        difference = np.abs(picture-np.asarray(card.render(drawn.scene, drawn.view), float)[..., :3])
        self.assertLess(difference.mean(), .1)
        self.assertLess(np.percentile(difference, 99.9), 6)

    def test_bent_elbows_of_a_sculpture_are_bent_on_the_card(self):
        """A sculpture that asks for elbows moves its skin and sleeve ahead of the bones, in all points and in fewer."""
        import tempfile
        from studio import clay
        from studio.direct import Stage
        from studio.sculpture import build
        from test_sculpture_elbows import BENT as ELBOW, DOC
        kept = tempfile.TemporaryDirectory()
        self.addCleanup(kept.cleanup)
        with mock.patch.object(clay, "KEPT", type(clay.KEPT)(kept.name)):
            made = build({**DOC, "elbows": True})

        def stage(dot=None, still=False):
            out = Stage(0, 2)
            for name, mesh in made.at(0, pose=ELBOW, life=0)[0].items():
                if dot is not None:
                    mesh = mesh.seen(dot)
                if still:                       # as it would be without elbows
                    mesh = copy(mesh)
                    mesh.amounts = []
                out.add(mesh, name=name)
            return out

        usual, card = self.renderer(False), self.renderer(True, shapes=True, skin=True)
        for dot in (None, .004):
            with self.subTest(dot=dot):
                expected = self.rows(usual, stage(dot))
                self.assertFalse(np.array_equal(expected[0], self.rows(usual, stage(dot, still=True))[0]), "no elbow moves")
                got, meshes = self.jobs(card, stage(dot))
                self.assertEqual(sorted(mesh.alive for mesh in meshes if vars(mesh).get("acts")), [9, 12])
                rows, other = expected[0], got[0]
                self.assertEqual(got[3], expected[3])
                self.assertEqual(other.shape, rows.shape)
                self.assertLessEqual(np.abs(other[:, :3]-rows[:, :3]).max(), 2e-5)          # metres
                # A stretch that turns a normal by less than .26 degrees leaves it as it is, and at that edge rounding
                # decides, on a few points of a bent arm. Fewer points can also leave faces back to back that are not
                # added up one after the other: what rounding leaves of them turns the normal, here and on the processor,
                # and no two machines leave the same. That is a handful of points.
                off = np.abs(other[:, 3:6]-rows[:, 3:6]).max(1)
                self.assertLessEqual((off > 6e-3).sum(), 0 if dot is None else 10)
                self.assertLessEqual((off > 2e-3).mean(), 1e-3)
                np.testing.assert_allclose(other[:, 6:], rows[:, 6:], rtol=0, atol=2e-3)
                np.testing.assert_allclose(got[1], expected[1], rtol=0, atol=2e-5)
                np.testing.assert_allclose(got[2], expected[2], rtol=0, atol=2e-5)

    def test_skin_can_be_bent_on_the_card(self):
        """With ASHEN_CARD_SKIN the card bends large skin too. It measures how far the lips are open, keeps the place of
        the pores, mixes the shapes and hands back the posed skin around the eyes, where the lids are found. All comes
        out as the usual way makes it."""
        from ashen_core import openness
        from studio.shapes import Formed
        base, rng = self.made.meshes["skin"], np.random.default_rng(11)
        count = len(base.positions)
        lipped, surface = copy(base), base.surface.copy()
        at = rng.choice(count, count//20, replace=False)
        surface[at, 3:5] = -1-rng.integers(0, count, (len(at), 2))        # the two points each is measured between
        surface[at, 5] = -9.43
        lipped.surface = surface

        def put(mesh):
            self.made.meshes["skin"] = mesh
            self.made.last = (None, None)

        def looked(r, stage):
            found, real = [], openness._away

            def away(eye, skins, *more):
                out = real(eye, skins, *more)
                found.append((out, sum(len(s.positions) for s in skins)))
                return out

            with mock.patch.object(openness, "_away", away):
                got, meshes = self.jobs(r, stage)
            return got, sorted(getattr(mesh, "alive", 0) for mesh in meshes), found

        self.addCleanup(put, base)
        usual, card = self.renderer(False), self.renderer(True, shapes=True, skin=True)
        moved = np.sort(rng.choice(count, count//2, replace=False))
        shape = moved, (rng.random((len(moved), 3))-.5).astype("f4")*.003, (rng.random((len(moved), 3))-.5).astype("f4")*.4, None
        for mesh in (lipped, Formed(lipped, [(.6, *shape)])):
            put(mesh)
            expected, _, lids = looked(usual, self.stage())
            got, kinds, near = looked(card, self.stage())
            self.assertEqual(kinds, [0, 9, 12])
            self.assertEqual(got[3], expected[3])
            rows, other = expected[0], got[0]
            self.assertEqual(rows.shape, other.shape)
            lip = rows[:, 9] == -1
            self.assertTrue(lip.any() and ((rows[lip, 10] > 0) & (rows[lip, 10] < 1)).any(), "no lips to compare")
            self.assertLessEqual(np.abs(other[:, :3]-rows[:, :3]).max(), 1e-5)          # .01 mm
            lengths = np.linalg.norm(rows[:, 3:6], axis=1)*np.linalg.norm(other[:, 3:6], axis=1)
            cosine = np.einsum("ij,ij->i", rows[:, 3:6], other[:, 3:6])[lengths > 0]/lengths[lengths > 0]
            self.assertLessEqual(np.degrees(np.arccos(np.clip(cosine.astype("f8"), -1, 1))).max(), .1)
            self.assertLessEqual(np.abs(other[:, 6:9]-rows[:, 6:9]).max(), 1e-3)
            np.testing.assert_allclose(other[:, 9:11], rows[:, 9:11], rtol=0, atol=2e-3)
            np.testing.assert_array_equal(other[:, 11:], rows[:, 11:])
            np.testing.assert_allclose(got[1], expected[1], rtol=0, atol=2e-5)
            np.testing.assert_allclose(got[2], expected[2], rtol=0, atol=2e-5)
            self.assertEqual(len(near), len(lids))
            self.assertTrue(any(away is not None and (away < .004).any() for away, _ in lids), "no eye near the skin")
            for (away, whole), (beside, some) in zip(lids, near):
                self.assertLess(some, whole, "the whole skin came back, not only what lies around the eye")
                np.testing.assert_allclose(beside, away, rtol=0, atol=2e-5)             # .02 mm

    def test_faces_back_to_back_leave_the_normals_to_the_bones(self):
        """Where each face lies on another turned the other way, the faces around a point add up to nothing and only the
        bones turn its normal. A product fused into a difference would leave a direction made of rounding there."""
        base = self.made.meshes["collar"]
        folded = copy(base)
        faces = np.asarray(base.corners).reshape(-1, 3)
        folded.corners = np.stack((faces, faces[:, [0, 2, 1]]), 1).reshape(-1).astype(base.corners.dtype)

        def put(mesh):
            self.made.meshes["collar"] = mesh
            self.made.last = (None, None)

        self.addCleanup(put, base)
        put(folded)
        rows = self.rows(self.renderer(False), self.stage())[0]
        got, meshes = self.jobs(self.renderer(True), self.stage())
        self.assertEqual(sorted(getattr(mesh, "alive", 0) for mesh in meshes), [0, 12])
        other = got[0]
        self.assertEqual(rows.shape, other.shape)
        lengths = np.linalg.norm(rows[:, 3:6], axis=1)*np.linalg.norm(other[:, 3:6], axis=1)
        cosine = np.einsum("ij,ij->i", rows[:, 3:6], other[:, 3:6])[lengths > 0]/lengths[lengths > 0]
        self.assertLessEqual(np.degrees(np.arccos(np.clip(cosine.astype("f8"), -1, 1))).max(), .1)

    def test_shapes_that_move_points_in_each_pose_reuse_what_meets_where(self):
        """A correction of a joint or folds give a part new points at rest in every pose. Its corners stay."""
        from studio import clay
        usual, card = self.renderer(False), self.renderer(True)
        collar = self.made.meshes["collar"]
        old = collar.positions
        self.addCleanup(setattr, collar, "positions", old)
        lib = clay._native()
        first = self.rows(card, self.stage())
        with mock.patch.object(lib, "ashen_meet", wraps=lib.ashen_meet) as met, mock.patch.object(clay, "_native", lambda: lib):
            collar.positions = old*np.float32(1.02)
            moved = self.rows(card, self.stage())
        self.assertEqual(met.call_count, 0)
        self.assertFalse(np.array_equal(moved[0], first[0]))
        self.close(self.rows(usual, self.stage()), moved)


if __name__ == "__main__":
    unittest.main()
