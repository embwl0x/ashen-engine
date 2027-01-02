"""Empty space between distant triangles must not spend the depth buffer."""
import unittest
from unittest.mock import patch
from studio import swarm
from studio.direct import Stage
from studio.scene import corners, whole_view
from ashen_core import triangles


def street(gap=.003, across=False):
    stage = Stage(0, 1)
    stage.camera((0,-6,1), (0,0,1), 22)
    # Two pieces packed together. The eye is just outside their shared
    # box, metres from either wall. Optionally add a real near surface.
    points = [(x,-6+y,z) for x in (-5,5) for y,z in ((gap,0),(7,0),(gap,3))]
    faces = [(0,1,2),(3,5,4)]
    if across:
        points.extend([(-1,-6+gap,0),(1,-6+gap,0),(0,-6+gap,3)])
        faces.append((6,7,8))
    stage.add(triangles(points,faces), '#695743')
    return stage


class CameraGap(unittest.TestCase):
    def test_outside_empty_box(self):
        for gap in (0, .003, .026, .14):
            s = street(gap)
            self.assertEqual(whole_view(s.scene,s.view).near,s.view.near)

    def test_a_posed_figure_is_not_searched_from_outside_its_box(self):
        s = Stage(0, 1)
        s.camera((0, -6, 1), (0, 0, 1), 22)
        s.sculpt("mei")
        low = min((corners(o.mesh) @ o.transform.T+o.position)[:, 1].min() for o in s.scene.objects)
        s.camera((0, float(low)-.02, 1.), (0, 0, 1), 30)
        with patch.object(swarm, 'clearance', wraps=swarm.clearance) as search:
            whole_view(s.scene, s.view)
        search.assert_not_called()

    def test_close_wall(self):
        s = street(across=True)
        self.assertLess(whole_view(s.scene,s.view).near,.003)

    def test_manual_plane(self):
        s = street(across=True)
        self.assertEqual(whole_view(s.scene,s.view,automatic=False).near,s.view.near)

    def test_vertex_shader_clearance(self):
        s = street()
        self.assertLess(whole_view(s.scene,s.view,bends=True).near,.003)
