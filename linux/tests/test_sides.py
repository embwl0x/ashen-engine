"""Pictures from several sides become one figure on Linux, with a figure drawn from a model whose joints are known."""
from copy import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

PLAIN, SKIN, SHOE, JEANS = (225, 222, 210), ((225, 175, 145),)*3, ((50, 40, 35),)*3, ((90, 100, 130),)*3
SHIRT = (200, 50, 45), (40, 130, 70), (60, 80, 190)          # its front, its back and its sides
# The left side of somebody 170 cm tall, in centimetres: to the left, to the back and up.
JOINTS = {"neck_1": (0, 0, 142), "shoulder_1": (17, 0, 138), "forearm": (36, 1, 119), "hand": (54, -2, 101), "upLeg": (9, 0, 87), "leg": (11, -1, 49), "foot": (13, 0, 10)}


def limbs(**other):
    """Round limbs from one point to another, how thick they are at both and their colours. `other` moves joints of the left side."""
    out = [((0, 0, 158), (0, 0, 160), 9, 10.5, (*SKIN[:1], (60, 40, 30), *SKIN[:1])), ((0, 0, 138), (0, 0, 150), 5.5, 5.5, SKIN), *[((x*5, 0, 98), (x*7, 0, 130), 11, 11, SHIRT) for x in (-1, 1)]]
    for s in (1, -1):
        J = {k: np.array(v, float)*[s, 1, 1] for k, v in {**JOINTS, **(other if s > 0 else {})}.items()}
        out += [(J["shoulder_1"], J["forearm"], 6, 4.8, SHIRT), (J["forearm"], J["hand"], 4.8, 3.3, SKIN), (J["hand"], 1.4*J["hand"]-.4*J["forearm"], 3.6, 2.6, SKIN),
                (J["upLeg"], J["leg"], 9, 6, JEANS), (J["leg"], J["foot"], 6, 4.2, JEANS), (J["foot"]-[0, 0, 6], J["foot"]+[2*s, -15, -6], 4, 3.6, SHOE)]
    return out


def seen(side, tall=500, some=None):
    """The figure from one side, as a long lens sees it, and where it covers the backdrop."""
    k = tall/190; w = round(150*k); y, x = np.mgrid[:tall, :w]+.5; near = np.full((tall, w), 1e9); out = np.empty((tall, w, 3)); out[:] = PLAIN
    c, s = np.cos(np.radians(side)), np.sin(np.radians(side)); turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    for a, b, ra, rb, tones in some or limbs():
        a, b = np.array(a, float), np.array(b, float)
        for t in np.linspace(0, 1, int(np.linalg.norm(b-a)*2)+2):
            r = ra+(rb-ra)*t; p = turn @ (a+(b-a)*t-[0, 0, 85]); size = k/(1+p[1]/1020); u, v = w/2+size*p[0], tall/2-size*p[2]
            box = tuple(slice(max(0, int(m-size*r)), int(m+size*r)+2) for m in (v, u)); right, up = (x[box]-u)/size, (v-y[box])/size; deep = r*r-right**2-up**2; out_ = np.sqrt(np.maximum(deep, 0)); mine = (deep > 0) & (p[1]-out_ < near[box])
            back = (np.stack((right, -out_, up), -1)/r @ turn)[..., 1]; tone = np.array(tones, float)[np.where(back < -.45, 0, np.where(back > .45, 1, 2))]
            near[box][mine] = (p[1]-out_)[mine]; out[box][mine] = (tone*(.75+.25*out_/r)[..., None])[mine]
    return Image.fromarray(out.round().astype("u1")), near < 1e8


SIDES = {"front-0": 0, "right-90": 90, "back-180": 180, "left-90": -90}


@unittest.skipUnless(sys.platform == "linux", "a Mac finds the person and the joints with Vision")
class FigureFromSeveralSides(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drawn = {n: seen(a) for n, a in SIDES.items()}; cls.read = {}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def pictures(self, **other):
        """The pictures as Ashen reads them, with some of them changed. None leaves one out."""
        from studio import around
        here = self.folder/"anna/around"; here.mkdir(parents=True, exist_ok=True); out = {}
        for n, side in SIDES.items():
            im = other.get(n.split("-")[0], self.drawn[n][0])
            if im is None: continue
            if (id(im), n) not in self.read: im.save(here/f"{n}.png"); self.read[id(im), n] = im, around.Picture(here/f"{n}.png", side)
            q = out[f"{n}.png"] = copy(self.read[id(im), n][1]); q.body, q.found = {}, dict(q.found, people=[])
        return out

    def test_the_joints_are_found_in_the_round_and_every_picture_shows_them(self):
        from studio import plainly
        some = self.pictures(); joints = plainly.stand(some)
        for n, q in some.items():
            own = self.drawn[Path(n).stem][1]; mask = q.mask > .5
            with self.subTest(n): self.assertGreater((own & mask).sum()/(own | mask).sum(), .95)
        for name, at in JOINTS.items():
            for way, side in ((1, "left_"), (-1, "right_")) if name != "neck_1" else ((1, ""),):
                with self.subTest(side+name): self.assertLess(np.linalg.norm(joints[side+name]-np.array(at)*[way, 1, 1]), 6)
        for n, q in some.items():
            self.assertEqual((len(q.body), q.found["people"][0].keys()), (14, q.body.keys()))
            for name, (x, y) in q.body.items():
                with self.subTest(f"{name} in {n}"): self.assertTrue(q.mask[int(y), int(x)] > .5)
        left = {n: some[n+".png"].body["left_hand_joint"][0]-some[n+".png"].body["root"][0] for n in ("front-0", "back-180")}
        self.assertGreater(left["front-0"], 50); self.assertLess(left["back-180"], -50)      # its left hand is on the right from the front, and on the left from behind

    def test_what_is_wrong_with_the_pictures_is_said(self):
        from studio import plainly
        from studio.schema import Problem
        front = np.asarray(self.drawn["front-0"][0]); busy = Image.fromarray(np.random.default_rng(1).integers(0, 255, front.shape, "u1"))
        beside = front.copy(); beside[330:480, 30:80] = (30, 30, 160); beside = Image.fromarray(beside)
        cut = Image.fromarray(front[:, 40:]); small = Image.new("RGB", (400, 400), PLAIN); small.paste(self.drawn["front-0"][0].resize((118, 150)), (140, 100))
        grey = Image.fromarray(np.where((np.abs(front.astype(int)-PLAIN).sum(2) > 9)[..., None], (30, 190, 200), front).astype("u1")); raised = seen(0, some=limbs(forearm=(40, 0, 143), hand=(58, 0, 155)))[0]
        for changed, words in ((dict(front=busy), "backdrop is not plain in front-0.png, or"), (dict(front=beside), "falls to pieces in front-0.png"), (dict(front=cut), "cut off by the edge in front-0.png"),
                               (dict(front=small), "only 1[0-9][0-9] pixels tall in front-0.png"), (dict(front=grey), "do not show the same person or thing.*front-0.png"), (dict(front=raised), "not sure where the left elbow and left wrist are: front-0.png and back-180.png"),
                               (dict(right=self.drawn["left-90"][0]), 'feet in right-90.png point.*"right-90.png": -90')):
            with self.subTest(words), self.assertRaisesRegex(Problem, words): plainly.stand(self.pictures(**changed))
        some = self.pictures()
        for q, side in zip(some.values(), (45, 135, -135, -45)): q.side = side
        self.assertIsNone(plainly.stand(some))      # nobody says no to them, it moves as one piece

    def test_one_picture_is_enough_for_the_joints(self):
        from studio import plainly
        for gone in (dict(right=None, back=None, left=None), dict(back=None, left=None), dict(right=None, left=None)):
            with self.subTest(gone):
                joints = plainly.stand(self.pictures(**gone))
                for name, at in JOINTS.items(): self.assertLess(np.linalg.norm((joints["left_"+name if name != "neck_1" else name]-np.array(at))[[0, 2]]), 7)

    def test_a_figure_cut_off_at_the_feet_is_said_at_once(self):
        """Wide feet on the lower edge look like a close picture and narrow ones like a whole figure. Taken for either the build ran for long and ended in a bare error."""
        from studio import plainly
        from studio.schema import Problem
        def cut(name, much): im, own = self.drawn[name]; y = np.flatnonzero(own.any(1)); return im.crop((0, 0, im.width, round(y[0]+much*len(y))))
        for name in SIDES:
            for much in (.98, .95, .8, .6):
                with self.subTest(name, much=much), self.assertRaisesRegex(Problem, f"cut off by the edge in {name}.png. Use pictures that show all of it"): plainly.checked(self.pictures(**{name.split("-")[0]: cut(name, much)}))
        every = {name.split("-")[0]: cut(name, .9) for name in SIDES}
        with self.assertRaisesRegex(Problem, "cut off by the edge in back-180.png, front-0.png, left-90.png, right-90.png"): plainly.checked(self.pictures(**every))
        with self.assertRaisesRegex(Problem, "cut off by the edge in front-0.png"): plainly.checked(self.pictures(front=cut("front-0", .25)))      # nothing tells where the legs of this one are
        plainly.checked(self.pictures(back=cut("back-180", .25))); plainly.checked(self.pictures(front=cut("front-0", 1)))      # a close picture of the head, and soles that touch the edge
        near = self.pictures()["front-0.png"]
        for much in (.98, .95, .25):                                   # a whole one from halfway round makes up for it, as one from the front does for a close one
            some = self.pictures(front=cut("front-0", much)); some["left-45.png"] = q = copy(near); q.side = -45; plainly.checked(some)
        some = self.pictures(**{k: v for k, v in every.items() if k != "left"}, left=cut("left-90", .8)); some["left-45.png"] = q = copy(some["front-0.png"]); q.side = -45
        self.assertFalse(some["left-90.png"].close); self.assertEqual(plainly.cropped(some), {*some})               # all of them, though a narrow one passes for whole

    def test_a_vase_is_no_person(self):
        from studio import plainly
        vase = seen(0, some=[((0, 0, 20), (0, 0, 60), 18, 30, SKIN), ((0, 0, 60), (0, 0, 150), 30, 9, SKIN)])[0]
        some = self.pictures(front=vase, back=vase, left=vase, right=vase)
        self.assertIsNone(plainly.stand(some)); self.assertFalse(any(q.found["people"] for q in some.values()))

    def test_a_transparent_picture_keeps_its_own_outline(self):
        """What is black on nothing cannot be told from the black that a transparent picture is laid on."""
        from studio import plainly
        im, own = self.drawn["front-0"]; dark = Image.fromarray(np.dstack((np.zeros_like(im), own*255)).astype("u1"), "RGBA"); file = self.folder/"anna/around/front-0.jpg"; file.parent.mkdir(parents=True)
        plainly.keep(plainly.through(dark), file); masks, found = plainly.seen(np.zeros((*own.shape, 3), "f4"), file)
        self.assertEqual((masks[0] > .5).tolist(), own.tolist()); self.assertNotIn("odd", found)
        plainly.keep(plainly.through(im.convert("RGBA")), file); self.assertFalse(plainly.cut_of(file).exists())

    def test_no_outline_is_kept_through_a_link(self):
        from studio import figures
        from studio.schema import Problem
        away, here, made = self.folder/"away", self.folder/"anna", self.folder/"figures/anna"; [d.mkdir(parents=True) for d in (away, here, made)]; (away/"front-0.png").write_bytes(b"mine"); (made/"outlines").symlink_to(away)
        for alpha in (0, 255):                                         # one would be written there, the other taken away
            for n in SIDES: Image.new("RGBA", (300, 400), (90, 90, 90, alpha)).save(here/f"{n}.png")
            with patch.object(figures, "HOME", self.folder/"figures"), self.assertRaisesRegex(Problem, "outlines is a link.*Put a real folder in its place"): figures.advance(str(here))
        self.assertEqual({p.name: p.read_bytes() for p in away.iterdir()}, {"front-0.png": b"mine"})

    def test_what_a_mac_built_is_built_again_here(self):
        """OpenGL does not draw its pictures, so it would be wrong without a word."""
        from studio import figures, plainly, sides
        from studio.schema import Problem
        here = self.folder/"figures/anna"; (here/"around").mkdir(parents=True); reading = {"around": {"front-0.jpg": 0}}; self.drawn["front-0"][0].save(here/"around/front-0.jpg"); (here/"reading.json").write_text(json.dumps(reading))
        with patch.object(plainly, "needed", return_value=False): mac = sides.key(here, reading)
        self.assertNotEqual(sides.key(here, reading), mac)
        with patch.object(figures, "HOME", self.folder/"figures"), patch.object(figures, "worn", return_value="drawn") as worn:
            for kept in (None, {"key": mac}):
                if kept: np.savez(here/"worn.npz", **kept)
                with self.assertRaisesRegex(Problem, "was not built here.*agent bring anna"): figures.load("anna")
            worn.assert_not_called(); np.savez(here/"worn.npz", key="here", plain=True); self.assertEqual(figures.load("anna"), "drawn")
            (here/"worn.npz").write_bytes((here/"worn.npz").read_bytes()[:90])      # cut off while it was copied
            with self.assertRaisesRegex(Problem, "was not built here"): figures.load("anna")
        whole = sides.key(here, reading); (here/"outlines").mkdir(); Image.new("L", (4, 4)).save(here/"outlines/front-0.png"); self.assertNotEqual(sides.key(here, reading), whole)      # another outline makes another figure
        with patch.object(plainly, "needed", return_value=False): self.assertEqual(sides.key(here, reading), mac)

    def test_a_face_that_cannot_move_asks_for_no_more_pictures(self):
        from studio import around, bring, plainly
        from studio.schema import Problem
        for kind, here, there in ((around.Around, "use a sculpture", "put one in its folder"), (bring.Brought, "use a sculpture", "Bring in a folder of pictures")):
            for needed, words in ((True, here), (False, there)):
                with patch.object(plainly, "needed", return_value=needed), self.assertRaisesRegex(Problem, words): kind.mesh(SimpleNamespace(face=None), face={"feel": "joy"})

    def test_a_mac_goes_on_looking_for_itself(self):
        from studio import around, plainly
        mask = self.drawn["front-0"][1].astype("f4")
        with patch.object(plainly, "native", return_value=SimpleNamespace(ashen_picture_notice=None)), patch.object(around, "notice", return_value=(mask[None], {"people": [], "faces": []})) as eyes, patch.object(plainly, "seen", side_effect=AssertionError("not here")):
            self.addCleanup(plainly.needed.cache_clear); plainly.needed.cache_clear(); self.read.clear(); self.assertFalse(plainly.needed()); q = self.pictures(right=None, back=None, left=None)["front-0.png"]
        self.read.clear(); eyes.assert_called_once(); self.assertEqual(q.ends, (True, True))

    def home(self, *more):
        """Keep what these tests make to themselves, with these changes too, and give a way to bring in the folder."""
        from studio import agent, figures, places, render
        from studio.opengl import OpenGLStudio
        for module, name, value in ((render, "TAKES", self.folder/"takes"), (agent, "TAKES", self.folder/"takes"), (agent, "STORE", self.folder/"scenes"), (figures, "HOME", self.folder/"figures"), (places, "HOME", self.folder/"places"), *more):
            change = patch.object(module, name, value); change.start(); self.addCleanup(change.stop)
        (self.folder/"takes").mkdir(); (self.folder/"anna").mkdir()
        return lambda **q: agent.run("bring", {"picture": str(self.folder/"anna"), "kind": "person", **q}, backend=OpenGLStudio(), local=True, way="cli")

    def test_from_four_pictures_to_a_figure_that_walks(self):
        """All of it but the drawing, in cells just fine enough for its arms. The fine shape of its hands and feet is left out, which takes most of the time."""
        from studio import around, figures, sides
        from studio.bones import bent
        from studio.schema import Problem
        cells = around.Grid.__init__
        bring = self.home((around.Grid, "__init__", lambda grid, lo, hi, h: cells(grid, lo, hi, {1.: 1.5, .6: .9}.get(h, h))), (around.Baked.__init__, "__defaults__", (.7, 1.8)), (around.Solid.mesh, "__defaults__", (.9, 1.5)),
                          (around.stance, "found", lambda *a: None), (around, "Hand", lambda *a: SimpleNamespace(ok=False)), (sides, "fitted", lambda *a: {}), (sides, "beside", lambda *a: Image.new("RGB", (4, 4))))
        pack = [((x, 22, 104), (x, 22, 130), 9, 9, ((235, 120, 30),)*3) for x in (-7, 7)]
        for n, side in SIDES.items(): seen(side, 340, limbs()+pack)[0].save(self.folder/f"anna/{n}.png")
        last = bring()
        self.assertEqual((last["step"], last["ready"], last["figure"]), ("2 of 2: alive", True, "anna")); self.assertLessEqual({"walk", "wave"}, set(last["can"]))
        self.drawn["front-0"][0].save(self.folder/"anna/left-45.png")
        with patch.object(around, "Picture", side_effect=Problem("set", "Not this one")), self.assertRaisesRegex(Problem, "Not this one"): bring()
        figure = figures.load("anna"); p, n, tone = figure.rest.positions*100, figure.rest.normals, figure.rest.surface[:, :3]; chest = (np.abs(p[:, 0]) < 8) & (np.abs(p[:, 2]-115) < 10)      # it goes on as it was
        self.assertEqual(len(figure.pictures), 4)
        front, back = (tone[chest & (n[:, 1]*way > .9)].mean(0) for way in (-1, 1))
        self.assertGreater(front[0], 2*front[1]); self.assertGreater(back[0], 3*back[2])      # red from the front, and the orange of what it carries from behind
        fore = (np.abs(p[:, 0]) > 34) & (np.abs(p[:, 0]) < 52) & (np.abs(p[:, 2]-110) < 16)
        self.assertGreater(fore.sum(), 100); self.assertLess(np.abs(p[fore, 1]).max(), 9)      # as deep as an arm, and not as all that is behind and before the body there
        raised = bent(figure.rest.positions, figure.bind, figure.mesh(do="cheer").bones)*100
        self.assertEqual(int(((np.abs(raised[:, 0]) > 34) & (np.abs(raised[:, 2]-110) < 16)).sum()), 0)      # and all of it goes up
        posed = figure.mesh(pose={"left_arm.1": [0, -90, 0]})      # its elbow is its own: it is never taken in fewer points, as a sculpture with `elbows` may be
        self.assertTrue(posed.amounts)
        self.assertIs(posed.seen(.02), posed)
        self.assertTrue(around.whole_armed(self.folder/"figures/anna"))      # what follows the laying over its pictures: its sleeves are made whole
        figure = figures.load("anna"); self.assertTrue(figure.whole_arms); self.assertIsNotNone(figure.rest.join)
        self.assertTrue(np.isfinite(bent(figure.rest.positions, figure.bind, figure.mesh(do="cheer").bones)).all())

    def test_pictures_that_cannot_be_read_leave_what_was_there(self):
        from studio import sides
        from studio.schema import Problem
        bring, made = self.home((sides, "load", Mock(side_effect=Problem("set", "Not these")))), self.folder/"figures/anna"
        def fails(**q):
            with self.assertRaisesRegex(Problem, "Not these"): bring(**q)
        for n in SIDES: self.drawn[n][0].save(self.folder/f"anna/{n}.png")
        fails(); self.assertFalse(made.exists())                       # of new ones nothing stays
        fails(set={"left-90": -80}); was = (made/"reading.json").read_text(); self.assertIn('"left-90.jpg": -80', was)      # but for what somebody has said
        self.drawn["front-0"][0].save(self.folder/"anna/left-45.png"); fails(); self.assertEqual((made/"reading.json").read_text(), was)

    def test_what_floats_beside_an_arm_goes(self):
        """From halfway round too the body hides what may be before or behind an arm. An arm that is deeper than wide is one, and stays."""
        from studio import around, plainly
        some = self.pictures(); front = some["front-0.png"]
        for side in (45, 135, -135, -45): q = some[f"{side}.png"] = copy(front); q.side = side
        joints = {"neck_1_joint": np.array(JOINTS["neck_1"], float), **{f"{way}_{k}_joint": np.array(JOINTS[k], float)*[x, 1, 1] for way, x in (("left", 1), ("right", -1)) for k in ("shoulder_1", "forearm", "hand")}}
        grid = around.Grid([14, -22, 88], [70, 24, 148], .8); a, b = (np.array(JOINTS[k], float) for k in ("shoulder_1", "hand")); near = lambda y, deep: np.linalg.norm((grid.at-[0, y, 0]-(a+np.clip((grid.at-[0, y, 0]-a) @ (b-a)/((b-a) @ (b-a)), 0, 1)[:, None]*(b-a)))/[1, deep, 1], axis=1)-4.5
        def left(names, solid):
            pictures = {n: some[n] for n in names}; field = SimpleNamespace(body=(grid, solid.reshape(grid.n).astype("f4")), top=None); plainly.slimmed(field, dict(joints=joints, views={n: plainly.camera(q) for n, q in pictures.items()}), pictures); return lambda y: float(grid.sample(field.body[1], np.array([[36., y, 119.], [48., y, 107.]])).max())
        arm = left(some, np.minimum(near(0, 1.5), near(14, .7)))
        self.assertLess(arm(0), -2); self.assertLess(arm(5), 0); self.assertGreater(arm(14), 0)
        slab = left([f"{n}.png" for n in SIDES], near(0, 4)); self.assertLess(slab(0), -2); self.assertGreater(slab(9), 0); self.assertGreater(slab(-9), 0)

    def test_a_head_has_no_corners(self):
        """From the front and the side alone it has, and there the face would stand beside its profile. Pictures from halfway cut them off by themselves."""
        from studio import around, plainly
        some = self.pictures(); front = some["front-0.png"]
        for side in (45, -45): q = some[f"{side}.png"] = copy(front); q.side = side
        grid = around.Grid([-14, -14, 140], [14, 14, 174], .7); box = np.maximum(np.abs(grid.at[:, :2]).max(1)-10, 0*grid.at[:, 2]-1).reshape(grid.n).astype("f4")
        def left(names):
            pictures = {n: some[n] for n in names}; field = SimpleNamespace(body=(grid, box.copy()), top=None); plainly.rounded(field, dict(joints={"neck_1_joint": np.array(JOINTS["neck_1"], float)}, views={n: plainly.camera(q) for n, q in pictures.items()}), pictures); return field.body[1]
        four = left([f"{n}.png" for n in SIDES]); at = lambda *p: float(grid.sample(four, np.array([p], float))[0])
        for x, y in ((8.5, 8.5), (-8.5, 8.5), (8.5, -8.5), (-8.5, -8.5)): self.assertGreater(at(x, y, 160), .5)
        for x, y in ((8.5, 0), (-8.5, 0), (0, 8.5), (0, -8.5), (5, 5)): self.assertLess(at(x, y, 160), 0)
        low = grid.at[:, 2] < 143; np.testing.assert_array_equal(four.ravel()[low], box.ravel()[low])
        np.testing.assert_array_equal(left(some), box)

    def test_how_far_along_an_arm_something_lies(self):
        """A Mac asks the same of the same code, which is with that for sculptures here."""
        from studio.around import Hand
        path = np.array([[0, 0, 0], [30, 0, 0], [30, 0, -25], [30, 0, -49]], float); along, off, wrist = Hand.run(None, np.array([[10, 4, 0], [30, 0, -10], [33, 4, -20]], float), path)
        np.testing.assert_allclose(along, [10, 40, 50]); np.testing.assert_allclose(off, [4, 0, 5], atol=1e-9); self.assertEqual(wrist, 55)

    def test_only_what_shows_here_is_put_right(self):
        """OpenGL draws the colours of a figure and not the pictures, so nothing else is worth hundreds of drawings."""
        from studio import around, overlay, sides
        here = self.folder; (here/"overlay.npz").touch(); (here/"reading.json").write_text('{"around": {}}')
        with patch.object(overlay, "Laid") as Laid, patch.object(around, "whole_armed") as armed:
            laid = Laid.return_value; laid.relit.return_value = None; laid.judged.return_value = [], {"line": .1}; laid.each = {}; laid.page.return_value = Image.new("RGB", (4, 4))
            self.assertEqual(sides.fitted(here, "anna", None, lambda **q: q)["fit"], {"line": .1})
        for name in ("relit", "judged"): getattr(laid, name).assert_called_once()
        armed.assert_called_once_with(here)      # its arms may go up here as on a Mac
        for name in ("shaped", "lit", "rimmed", "leans", "crisped", "swung"): getattr(laid, name).assert_not_called()


if __name__ == "__main__":
    unittest.main()
