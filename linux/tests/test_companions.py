"""Hair and cloth in files beside a glTF model are read by bring, and nothing changes without them."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

# The files are in the frame of the .glb: metres, +Y up, the figure faces +Z.
HIPS, CHEST, HEAD = 3, 4, 5


def box_rings():
    """A body from the floor to 1.7 m, dense enough that hair roots lie on it."""
    around = [(x, z) for x, z in ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0))]
    p = [[.12*x, y, .08*z] for y in np.linspace(0, 1.7, 18) for x, z in around]
    t = []
    for r in range(17):
        for i in range(8):
            a, b, c, d = r*8+i, r*8+(i+1)%8, (r+1)*8+(i+1)%8, (r+1)*8+i
            t += [[a, c, b], [a, d, c]]
    return np.array(p), np.array(t)


def panel(low, high, wide, depth, columns=5, rows=5):
    p = [[x, y, depth] for y in np.linspace(high, low, rows) for x in np.linspace(-wide/2, wide/2, columns)]
    t = []
    for r in range(rows-1):
        for c in range(columns-1):
            a = r*columns+c
            t += [[a, a+columns, a+columns+1], [a, a+columns+1, a+1]]
    return np.array(p), np.array(t)


BODY = box_rings()
TAIL = panel(1.45, 1.66, .06, -.11)
CAPE = panel(.95, 1.40, .30, -.12)


def glb(path):
    """A skinned figure with a simple tail and cape, three joints and a clip that turns the chest."""
    data, views, accessors, meshes = bytearray(), [], [], []

    def store(rows, kind="f4"):
        values = np.asarray(rows, dtype=kind)
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=values.nbytes))
        data.extend(values.tobytes()+bytes(-values.nbytes % 4))
        accessors.append(dict(bufferView=len(views)-1, count=len(values),
                              type={1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[values.shape[1]],
                              componentType={"f4": 5126, "u2": 5123}[kind]))
        if values.shape[1] == 3:
            accessors[-1].update(min=values.min(0).tolist(), max=values.max(0).tolist())
        return len(accessors)-1

    for (p, t), joint, material in ((BODY, None, 0), (TAIL, 2, 1), (CAPE, 1, 2)):
        bone = np.where(p[:, 1] > 1.45, 2, np.where(p[:, 1] > .9, 1, 0)) if joint is None else np.full(len(p), joint)
        joints = np.column_stack((bone, 0*bone, 0*bone, 0*bone))
        attributes = dict(POSITION=store(p), JOINTS_0=store(joints, "u2"), WEIGHTS_0=store([[1, 0, 0, 0]]*len(p)))
        meshes.append(dict(primitives=[dict(attributes=attributes, indices=store(t.reshape(-1, 1), "u2"), material=material)]))
    at = dict(hips=.9, chest=1.2, head=1.5)
    bind = [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -y, 0, 1] for y in at.values()]
    lean = np.radians(25)/2
    turned = [[0, 0, 0, 1], [np.sin(lean), 0, 0, np.cos(lean)], [0, 0, 0, 1]]
    names = ["Body", "StandIn_Tail", "StandIn_Cape"]
    nodes = [dict(name=name, mesh=i, skin=0) for i, name in enumerate(names)]
    nodes += [dict(name="hips", translation=[0, .9, 0], children=[CHEST]),
              dict(name="chest", translation=[0, .3, 0], children=[HEAD]),
              dict(name="head", translation=[0, .3, 0])]
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0, 1, 2, HIPS])], nodes=nodes, meshes=meshes,
               skins=[dict(joints=[HIPS, CHEST, HEAD], inverseBindMatrices=store(bind))],
               materials=[dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=color, metallicFactor=0))
                          for name, color in (("skin", [.5, .3, .2, 1]), ("tail", [.1, .05, .02, 1]), ("wool", [.3, .02, .04, 1]))],
               animations=[dict(name="lean", samplers=[dict(input=store([[0], [.5], [1]]), output=store(turned))],
                                channels=[dict(sampler=0, target=dict(node=CHEST, path="rotation"))])],
               accessors=accessors, bufferViews=views, buffers=[dict(byteLength=len(data))])
    text = json.dumps(doc).encode()
    text += b" "*(-len(text) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28+len(text)+len(data))
                     + struct.pack("<I4s", len(text), b"JSON")+text+struct.pack("<I4s", len(data), b"BIN\0")+bytes(data))
    return path


STRANDS, POINTS = 6, 8


def strands():
    """Roots on the back of the head, falling behind the shoulders."""
    s = np.linspace(0, 1, POINTS)
    return np.array([np.column_stack((x+0*s, 1.66-.34*s, -.085-.1*np.sqrt(s))) for x in np.linspace(-.05, .05, STRANDS)])


def usda(points):
    vec = lambda rows: ", ".join("(%.6f, %.6f, %.6f)" % tuple(r) for r in rows)
    return f'''#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)

def Xform "Hair"
{{
    def BasisCurves "Tail"
    {{
        uniform token type = "linear"
        int[] curveVertexCounts = [{", ".join([str(POINTS)]*len(points))}]
        point3f[] points = [{vec(points.reshape(-1, 3))}]
        float[] widths = [{", ".join(["0.004"]*(len(points)*POINTS))}]
        color3f[] primvars:displayColor = [{vec([(.2, .1, .05)]*len(points))}] (
            interpolation = "uniform"
        )
    }}
}}
'''


def hair_spec():
    return dict(format="ashen-sample-hair", version=1, curves="/Hair/Tail", replaces_node="StandIn_Tail",
                root_joint=["head"]*STRANDS, guide_of_strand=[i//3*3+1 for i in range(STRANDS)], pinned_points=2,
                shape_hold_per_s2=60., shape_hold_tie_factor=4., bend_compliance_times_mass_s2=2e-5,
                damping_per_s=2., friction=.4, collider_margin_m=.004, collides_with=["back"])


def cloth_spec():
    p = CAPE[0]
    pins = [dict(vertex=i, rest_position=p[i].tolist(), joint="chest", weight=1.) for i in range(5)]
    material = dict(areal_density_kg_per_m2=.25, stretch_stiffness_n_per_m=3000., shear_stiffness_n_per_m=120.,
                    bend_stiffness_n_m=2e-5, damping_per_s=1.5, friction=.4, thickness_m=.002)
    sheet = dict(name="cape", mesh_node="StandIn_Cape", replaces_node="StandIn_Cape",
                 topology=dict(vertex_count=len(p), triangle_count=len(CAPE[1])), pins=pins, material=material,
                 collides_with=["back"], self_collision=False)
    return dict(format="ashen-sample-cloth", version=2, cloths=[sheet])


def collision_spec():
    return dict(format="ashen-sample-collision", version=1,
                shapes=[dict(name="back", joint="chest", a=[0, 1.0, 0], b=[0, 1.4, 0], radius_a=.09, radius_b=.09)])


def dress(folder, hair=True, cloth=True, collision=True, prefix=""):
    if hair:
        (folder/(prefix+"hair.usda")).write_text(usda(strands()))
        (folder/(prefix+"hair.json")).write_text(json.dumps(hair_spec()))
    if cloth:
        (folder/(prefix+"cloth.json")).write_text(json.dumps(cloth_spec()))
    if collision:
        (folder/(prefix+"collision.json")).write_text(json.dumps(collision_spec()))


def tiny(M):
    return abs(np.linalg.det(M[:3, :3])) < 1e-12


class Companions(unittest.TestCase):
    def setUp(self):
        from studio import models
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"asset"
        self.folder.mkdir()
        for name, value in (("HOME", Path(tmp.name)/"models"), ("_open", {})):
            stub = patch.object(models, name, value)
            stub.start()
            self.addCleanup(stub.stop)
        self.path = glb(self.folder/"figure.glb")

    def brought(self, change=None):
        from studio import models
        name, saved = models.take_in(self.path, change)
        return models.load(name), saved

    def parts(self, made, t=0., clip=None, **kw):
        return {name: (mesh, M) for name, mesh, M in made.at(t, clip, **kw)[0]}

    def notes(self, saved):
        return " | ".join(saved["meta"]["notes"])

    def simple(self, saved, *said):
        """The model stays as its file has it, and the notes say why."""
        from studio import models
        made = models.load("figure")
        self.assertNotIn("worn", saved["meta"])
        self.assertEqual({"Body", "StandIn_Tail", "StandIn_Cape"}, set(self.parts(made)))
        self.assertFalse(any(tiny(M) for _, M in self.parts(made).values()))
        for words in said:
            self.assertIn(words, self.notes(saved))

    def test_a_model_with_nothing_beside_it_is_kept_and_posed_as_before(self):
        made, saved = self.brought()
        self.assertNotIn("companions", saved)
        self.assertNotIn("worn", saved["meta"])
        self.assertFalse([k for k in made.arrays if k.startswith("worn")])
        (self.folder/"notes.json").write_text("{}")                   # not one of the four names
        self.assertIs(saved["meta"].get("worn"), self.brought()[1]["meta"].get("worn"))
        a, b = made.at(.4), made.at(.4, dressed=False)
        self.assertEqual([n for n, *_ in a[0]], [n for n, *_ in b[0]])
        for (_, mesh, M), (_, other, N) in zip(a[0], b[0]):
            np.testing.assert_array_equal(M, N)

    def test_hair_and_cloth_take_the_place_of_the_simple_ones(self):
        dress(self.folder)
        made, saved = self.brought()
        self.assertIn("StandIn_Tail", self.notes(saved))
        self.assertIn("StandIn_Cape", self.notes(saved))
        parts = self.parts(made)
        self.assertEqual({"Body", "StandIn_Tail", "StandIn_Cape", "hair", "cape"}, set(parts))
        self.assertTrue(tiny(parts["StandIn_Tail"][1]) and tiny(parts["StandIn_Cape"][1]))
        self.assertFalse(tiny(parts["hair"][1]) or tiny(parts["cape"][1]) or tiny(parts["Body"][1]))
        for mesh in (parts["hair"][0], parts["cape"][0]):
            self.assertTrue(np.isfinite(mesh.positions).all())
        # The simple ones stay in what is measured, copied into crowds and exported.
        self.assertEqual({"Body", "StandIn_Tail", "StandIn_Cape"}, set(self.parts(made, dressed=False)))
        later = self.parts(made, .5)
        self.assertGreater(np.abs(later["hair"][0].positions-parts["hair"][0].positions).max(), .03)
        self.assertGreater(np.abs(later["cape"][0].positions-parts["cape"][0].positions).max(), .03)
        # Any order of asking gives the same pose.
        made.worn.forget()
        np.testing.assert_array_equal(self.parts(made, .5)["hair"][0].positions, later["hair"][0].positions)
        self.parts(made, 2.7)
        np.testing.assert_array_equal(self.parts(made, .5)["cape"][0].positions, later["cape"][0].positions)

    def test_roots_and_pins_ride_their_joints_and_hair_keeps_its_length(self):
        dress(self.folder)
        made, _ = self.brought()
        into = made.place @ made.axes
        to = lambda p, M: p @ M[:3, :3].T+M[:3, 3]
        rest = made.stand(0, "none")[0]
        length = np.linalg.norm(np.diff(strands(), axis=1), axis=2)
        for t in (0., .5, .9):
            now = made.stand(t)[0]
            head, chest = (now[k] @ np.linalg.inv(rest[k]) for k in (made.node("head"), made.node("chest")))
            p = self.parts(made, t)["hair"][0].positions.reshape(STRANDS, POINTS, 2, 3).mean(2)
            np.testing.assert_allclose(p[:, 0], to(to(strands()[:, 0], into), head), atol=1e-5)
            np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=1), axis=2)[1::3], length[1::3], rtol=.02)
            cape = self.parts(made, t)["cape"][0]
            held = to(to(CAPE[0][:5], into), chest)
            d = np.linalg.norm(cape.positions[None]-held[:, None], axis=2).min(1)
            self.assertLess(d.max(), .0015)                           # half the thickness to either side

    def test_a_cut_in_the_motion_carries_hair_and_cloth_with_the_body(self):
        from studio.export import still
        dress(self.folder)
        made = self.brought()[0]
        clip = [{"clip": "lean", "speed": 0}, {"clip": "lean", "from": 1, "start": .5, "speed": 0, "blend": 0}]
        def seen(t, name, joint):
            """The points of a part as its joint sees them."""
            mesh, M = self.parts(made, t, clip)[name]
            J = made.stand(t, clip)[0][made.node(joint)]
            return (still(mesh).positions @ M[:3, :3].T+M[:3, 3]-J[:3, 3]) @ np.linalg.inv(J[:3, :3]).T
        for name, joint in (("cape", "chest"), ("hair", "head")):
            before = seen(1-1/192, name, joint)
            np.testing.assert_allclose(seen(1, name, joint), before, atol=.004)        # the body jumps, and they go along
            self.assertLess(np.linalg.norm(seen(1.1, name, joint)-before, axis=1).max(), .03)

    def test_a_model_that_starts_out_of_its_rest_pose_starts_with_hair_and_cloth_on_it(self):
        from studio.export import still
        dress(self.folder)
        made = self.brought()[0]
        clip = {"clip": "lean", "start": .5, "speed": 0}                          # the chest is turned from the start
        rows = lambda t, c: still(self.parts(made, t, c)["cape"][0]).positions[:len(CAPE[0])]
        span = lambda q: np.linalg.norm(q[CAPE[1]]-q[CAPE[1][:, [1, 2, 0]]], axis=2)
        np.testing.assert_allclose(span(rows(1, clip)), span(rows(1, "none")), rtol=.06)      # and its cloth is not torn

    def test_either_one_alone(self):
        for hair, cloth, shown, hidden in ((True, False, "hair", "StandIn_Tail"), (False, True, "cape", "StandIn_Cape")):
            with self.subTest(shown):
                for f in self.folder.glob("*.*"):
                    if f != self.path: f.unlink()
                dress(self.folder, hair, cloth)
                made, _ = self.brought()
                parts = self.parts(made)
                self.assertEqual({"Body", "StandIn_Tail", "StandIn_Cape", shown}, set(parts))
                self.assertEqual([hidden], [n for n, (_, M) in parts.items() if tiny(M)])

    def test_bring_reads_the_files_again_when_they_change(self):
        from studio import models
        self.assertNotIn("worn", self.brought()[1]["meta"])
        dress(self.folder)
        first = self.brought()[1]
        self.assertIn("worn", first["meta"])
        self.assertEqual(first["arrays"], self.brought()[1]["arrays"])         # nothing changed, so nothing is read again
        (self.folder/"hair.json").unlink()
        (self.folder/"hair.usda").unlink()
        self.assertIn("give its cloth from cloth.json", self.brought()[1]["meta"]["notes"][0])
        self.assertNotIn("hair", self.parts(models.load("figure")))

    def test_plain_names_belong_to_a_model_only_when_it_is_the_only_one(self):
        dress(self.folder)
        glb(self.folder/"other.glb")
        made, saved = self.brought()
        self.simple(saved, "other.glb", "figure.hair.usda")
        dress(self.folder, prefix="figure.")
        self.assertIn("worn", self.brought()[1]["meta"])
        # Files named after another model are not taken.
        for name in list(self.folder.glob("figure.*.*")):
            name.rename(self.folder/name.name.replace("figure.", "other."))
        for name in ("hair.usda", "hair.json", "cloth.json", "collision.json"):
            (self.folder/name).unlink()
        self.assertNotIn("companions", self.brought()[1])

    def test_what_cannot_be_used_leaves_the_simple_version_and_says_why(self):
        from studio import models

        def edit(name, **change):
            spec = json.loads((self.folder/name).read_text())
            (self.folder/name).write_text(json.dumps({**spec, **change}))

        def sheet(**change):
            spec = cloth_spec()
            spec["cloths"][0].update(change)
            (self.folder/"cloth.json").write_text(json.dumps(spec))

        def strand(text):
            (self.folder/"hair.usda").write_text(text)

        pin = cloth_spec()["cloths"][0]["pins"]
        cases = {
            "collision.json is not there": lambda: (self.folder/"collision.json").unlink(),
            "hair.usda is not there": lambda: (self.folder/"hair.usda").unlink(),
            "hair.json cannot be read": lambda: (self.folder/"hair.json").write_text("{"),
            "collision.json cannot be read": lambda: (self.folder/"collision.json").write_text("{"),
            "cloth.json cannot be read": lambda: (self.folder/"cloth.json").write_text("["*100000),
            "newer than this Ashen reads": lambda: (edit("hair.json", version=2), edit("cloth.json", version=3)),
            "is not an ashen-sample-cloth file": lambda: edit("cloth.json", format="something"),
            '"damping_per_s"': lambda: edit("hair.json", damping_per_s=float("nan")),
            '"shape_hold_per_s2"': lambda: edit("hair.json", shape_hold_per_s2=1e30),
            '"pinned_points"': lambda: edit("hair.json", pinned_points=True),
            "no node called tail_9": lambda: edit("hair.json", root_joint=["tail_9"]*STRANDS),
            "one joint for each strand": lambda: edit("hair.json", root_joint=["head"]),
            "guide_of_strand": lambda: edit("hair.json", guide_of_strand=[10**30]*STRANDS),
            "no shape called chin": lambda: (edit("hair.json", collides_with=["chin"]), sheet(collides_with=["chin"])),
            "no surface": lambda: (edit("hair.json", replaces_node="head"), sheet(replaces_node="head")),
            "rest_position": lambda: sheet(pins=[dict(pin[0], rest_position=[0, 3, 0])]),
            "triangle_count": lambda: sheet(topology=dict(triangle_count=7)),
            "not text USD": lambda: (self.folder/"hair.usda").write_bytes(b"PXR-USDC"+bytes(80)),
            "no curves at /Hair/Tail": lambda: strand('#usda 1.0\n(\n subLayers = [@/etc/hostname@]\n)\ndef "Hair" (\n references = @../x.usda@\n) {}\n'),
            "cannot be read": lambda: strand("#usda 1.0\ndef Xform \"Hair\" {"*500),
            "not on the model": lambda: strand(usda(strands()+[0, 5, 0])),
            "points": lambda: strand(usda(strands()*np.nan)),
            "too large": lambda: (self.folder/"cloth.json").write_text(" "*(9 << 20)),
            "outside its folder": lambda: ((self.folder/"cloth.json").rename(self.folder.parent/"away.json"),
                                           (self.folder/"cloth.json").symlink_to(self.folder.parent/"away.json")),
        }
        for said, damage in cases.items():
            with self.subTest(said):
                for f in self.folder.glob("*.*"):
                    if f != self.path: f.unlink()
                # One of the two can be right while the other is not: damage only what is tried.
                both = said in ("collision.json is not there", "collision.json cannot be read", "newer than this Ashen reads", "no shape called chin", "no surface")
                cloth = said in ("cloth.json cannot be read", "is not an ashen-sample-cloth file", "rest_position", "triangle_count", "too large", "outside its folder")
                dress(self.folder, both or not cloth, both or cloth)
                damage()
                self.simple(self.brought()[1], said)

    def test_one_broken_file_does_not_take_the_other_with_it(self):
        dress(self.folder)
        (self.folder/"cloth.json").write_text("nonsense")
        made, saved = self.brought()
        self.assertIn("cloth.json cannot be read", self.notes(saved))
        self.assertEqual(["StandIn_Tail"], [n for n, (_, M) in self.parts(made).items() if tiny(M)])

    def test_a_solver_that_fails_leaves_the_simple_ones_in_sight(self):
        from studio.cloth import Cloth
        dress(self.folder)
        made, _ = self.brought()
        with patch.object(Cloth, "record", side_effect=ValueError("The cloth came apart")), patch("sys.stderr") as heard:
            parts = self.parts(made, .5)
        self.assertIn("came apart", "".join(str(c) for c in heard.write.call_args_list))
        self.assertEqual(["cape", "hair"], sorted(n for n, (_, M) in parts.items() if tiny(M)))

    def test_scenes_and_python_shots_draw_them(self):
        from studio.direct import Stage
        from studio.models import bounds, stage
        from studio.render import glimpse
        from studio.scene import Shot
        pictures = []
        for files in (False, True):
            if files: dress(self.folder)
            made, _ = self.brought()
            scene = stage("figure", bounds(made, "none"), {"rotation": [0, 0, 150], "clip": "lean"}, "square", 1)
            pictures.append(np.asarray(glimpse(Shot(scene), at=.5, size="draft"), float))
            shot = Stage(.5, 1.)
            names = set(shot.model("figure", heading=150))
            self.assertEqual(files, {"hair", "cape"} <= names)
        self.assertGreater((np.abs(pictures[0]-pictures[1]).max(2) > 20).mean(), .003)

    def test_export_says_what_stays_behind(self):
        from studio.export import Out
        from studio import models
        dress(self.folder)
        self.brought()
        out = Out(None)
        out.model(models.load("figure"), "figure")
        self.assertIn("stay in Ashen", " ".join(out.left))


if __name__ == "__main__":
    unittest.main()
