import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from ashen_core import Camera, Material, Renderer, Scene, Sun, box, prism, render_sequence, save_png, triangles
from ashen_core.examples import SCENES, colonnade, mobile


class DataTests(unittest.TestCase):
    def test_metric_bounds_and_winding(self):
        mesh = box(2,4,3)
        np.testing.assert_allclose(mesh.positions.min(axis=0), [-1,-2,0])
        np.testing.assert_allclose(mesh.positions.max(axis=0), [1,2,3])
        centres=mesh.positions.reshape(-1,3,3).mean(axis=1)-[0,0,1.5]
        self.assertTrue(np.all((centres*mesh.normals[::3]).sum(axis=1)>0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            triangles([(0,0,0)]*3,[(0,1,2)])
        with self.assertRaises(ValueError):
            Sun((0,0,0))
        with self.assertRaises(ValueError):
            Scene().add(box(), Material("#123456"),scale=(1,0,1))
        with self.assertRaises(ValueError):
            Camera.look_at((0,0,0),(0,0,0)).matrix(1)
        self.assertTrue(np.isfinite(Camera.look_at((0,0,3),(0,0,0)).matrix(1)).all())

    def test_transform(self):
        i=Scene().add(box(),Material("#ffffff"),(4,3,2),(0,0,90),(2,1,3))
        np.testing.assert_allclose(i.transform @ [1,0,1]+i.position,[4,5,5])


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renderer=Renderer(193,129,512)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def test_shadow_and_repeat(self):
        world,cam=colonnade()
        a=self.renderer.render(world,cam)
        np.testing.assert_array_equal(a,self.renderer.render(world,cam))
        control=self.renderer.render(world,cam,shadows=False)
        self.assertGreater(np.any(a!=control,axis=2).sum(),100)
        self.assertGreater(float(control.mean()),float(a.mean()))
        world.sun=Sun((1,-.45,.7))
        self.assertGreater(np.mean(np.abs(a.astype(float)-self.renderer.render(world,cam))),2)

    def test_camera_and_material_edit(self):
        s,c=mobile()
        a=self.renderer.render(s,c)
        b=self.renderer.render(s,Camera.orbit(c.target,10,85,30))
        self.assertGreater(np.mean(np.abs(a.astype(float)-b)),4)
        s.objects[0].material=Material("#e9233b")
        self.assertGreater(np.mean(np.abs(a.astype(float)-self.renderer.render(s,c))),3)

    def test_reflection_tracks_actual_world(self):
        s=Scene(fog=0,reflection_z=0)
        s.add(box(28,28,.15),Material("#19504e",reflection=1),position=(0,0,-.15),casts_shadow=False)
        obj=s.add(box(2,2,4),Material("#f13223"),position=(0,2,0))
        camera=Camera.look_at((3,-9,2.5),(0,1,.8))
        beauty=self.renderer.render(s,camera)
        s.reflection_z=None
        control=self.renderer.render(s,camera)
        difference=np.abs(beauty.astype(int)-control).max(2)>4
        self.assertGreater(difference.sum(),300)
        s.reflection_z=0
        obj.material=Material("#1628d3")
        blue=self.renderer.render(s,camera)
        s.reflection_z=None
        blue_control=self.renderer.render(s,camera)
        receiver=difference & np.all(control==blue_control,axis=2)
        self.assertGreater(np.sum(receiver & (np.abs(beauty.astype(int)-blue).max(2)>5)),15)

    def test_all_installed_examples(self):
        for name,make_scene in SCENES.items():
            with self.subTest(name=name):
                pic=self.renderer.render(*make_scene(.5))
                self.assertEqual(pic.shape,(129,193,3))
                self.assertGreater(pic.std(),12)

    def test_png_sequence_clock(self):
        observed=[]
        def maker(t):
            observed.append(t)
            return mobile(t)
        with tempfile.TemporaryDirectory() as d:
            paths=render_sequence(self.renderer,maker,d,3,10,2)
            self.assertEqual(observed,[.2,.3,.4])
            self.assertEqual([p.name for p in paths],["frame_000002.png","frame_000003.png","frame_000004.png"])
            with Image.open(paths[0]) as im:
                self.assertEqual(im.size,(193,129))
            self.assertNotEqual(paths[0].read_bytes(),paths[2].read_bytes())
            with self.assertRaises(FileExistsError):
                render_sequence(self.renderer,maker,d,1,10,2)
            with self.assertRaises(OSError):
                save_png(paths[0]/"child.png",self.renderer.render(*mobile()))

if __name__ == "__main__":
    unittest.main()
