"""Over a raised arm and the trunk lies one skin, as coreOneSkin lays it on the Mac. The figure here is made of round
shapes, so how far a place lies from each is known exactly."""
import ctypes as ct
import unittest
from unittest import mock

import numpy as np

REACH = .14                                     # of a shoulder, as around.py gives an arm
CELLS, HALF = 69, .24                           # a box of distances round each shoulder
TRUNK = np.array([[0, 0, .85], [0, 0, 1.33]]), .16
JOINTS = np.array([[-.17, 0, 1.36], [.17, 0, 1.36]])
LONG, THICK = .50, .055


def capsule(places, ends, thick):
    a, v = ends[0], ends[1]-ends[0]
    along = np.clip((places-a) @ v/(v @ v), 0, 1)
    return np.linalg.norm(places-a-along[..., None]*v, axis=-1)-thick


def hanging(a):
    """The two ends of an arm at rest, straight down."""
    return np.array([JOINTS[a], JOINTS[a]-[0, 0, LONG]])


def shell(ends, thick, rings=90, round_=96):
    """Points, normals and triangles all over a capsule that stands."""
    low, high = sorted((ends[0][2], ends[1][2]))
    cap = rings//3
    down = np.linspace(-np.pi/2, 0, cap)
    up = np.linspace(0, np.pi/2, cap)
    tall = np.r_[low+thick*np.sin(down), np.linspace(low, high, rings)[1:-1], high+thick*np.sin(up)]
    wide = np.r_[thick*np.cos(down), np.full(rings-2, thick), thick*np.cos(up)]
    lean = np.r_[down, np.zeros(rings-2), up]
    a = np.linspace(0, 2*np.pi, round_, endpoint=False)
    out = np.stack((np.cos(a), np.sin(a), 0*a), -1)
    points = ends[0]*[1, 1, 0]+out[None]*wide[:, None, None]+np.array([0, 0, 1])*tall[:, None, None]
    normals = out[None]*np.cos(lean)[:, None, None]+np.array([0, 0, 1])*np.sin(lean)[:, None, None]
    i = np.arange(len(tall)*round_).reshape(len(tall), round_)
    right = np.roll(i, -1, 1)
    corners = np.stack((i[:-1], right[:-1], right[1:], i[:-1], right[1:], i[1:]), -1).reshape(-1, 3)
    return points.reshape(-1, 3), normals.reshape(-1, 3), corners


class Figure:
    """A trunk and two arms that hang a little inside it, each a closed thing of its own."""

    def __init__(self):
        from studio.bones import BIND
        parts = [shell(*TRUNK)]+[shell(hanging(a), THICK) for a in (0, 1)]
        self.points = np.concatenate([p for p, _, _ in parts]).astype("f4")
        self.normals = np.concatenate([n for _, n, _ in parts]).astype("f4")
        starts = np.cumsum([0]+[len(p) for p, _, _ in parts])
        self.corners = np.concatenate([c+s for (_, _, c), s in zip(parts, starts)]).astype("u4")
        self.part = np.repeat(np.arange(3), [len(p) for p, _, _ in parts])        # nought the trunk, then the arms
        self.tags = (self.part+1).astype("u1")
        self.bind = np.zeros(len(self.points), BIND)
        self.bind["weight"][:, 0], self.bind["bone"][:, 0], self.bind["middle"] = 65535, self.part, self.points
        head, grids = [], []
        for a in (0, 1):
            low = JOINTS[a]-HALF
            step = (CELLS-1)/(2*HALF)
            x = low+np.stack(np.meshgrid(*[np.arange(CELLS)]*3, indexing="ij"), -1)/step
            grids += [capsule(x, hanging(a), THICK).astype("f4"), capsule(x, *TRUNK).astype("f4")]
            head.append([*low, step])
        head += [[*j, REACH] for j in JOINTS]+[[0, 0, 1, 1]]*2+[[0, 0, -1, 0]]*2
        self.head, self.grids = np.array(head, "f4"), np.concatenate([g.ravel() for g in grids])

    def join(self, whole=True, grids=None):
        sizes = np.array([[CELLS]*3+[24], [0, 1, 2, int(whole)]], "i4")
        grids = self.grids if grids is None else grids
        return self.head.tobytes()+sizes.tobytes()+grids.tobytes(), self.tags

    def bones(self, angle, raised=True):
        """Both arms raised so many degrees out from the body, with the shoulders as far up as Skeleton.shoulders takes them.
        `raised` says whether one skin is laid over them, and nothing else."""
        from studio.bones import smooth, told
        from studio.sculpt import rotate
        R, T = [np.eye(3)], [np.zeros(3)]
        swell = np.zeros((3, 4))
        rise = 1.7*.035*smooth(30., 165., angle)
        for a, side in enumerate((-1, 1)):
            turn = rotate(0, -side*angle, 0).astype(float)
            R.append(turn)
            T.append(JOINTS[a]-turn @ JOINTS[a]+[0, 0, rise])
            swell[1+a] = 0, .075*1.7*smooth(4., 60., angle), rise, smooth(4., 60., angle)*raised
        bones = told(np.array(R), np.array(T))
        bones[:, 13] = swell
        return bones

    def bent(self, angle, join, raised=True):
        from studio.bones import Bent, outer
        from studio.sculpt import Figure as Sculpted
        from ashen_core.deform import bent
        surface = np.tile(np.array([.8, .5, .4, 0, 0, -8], "f4"), (len(self.points), 1))
        rest = Sculpted(self.points, self.normals, surface, self.corners.ravel())
        rest.join = join
        out = bent(Bent(rest, self.bind, self.bones(angle, raised), outer(self.points, self.bind, 3)))
        return out.positions, out.normals


def section(points, corners):
    """The lines in which the triangles cut the plane through both arms."""
    p = points[corners].astype(float)
    p[..., 1] -= 1e-5                                       # no corner lies in the plane itself
    side = p[..., 1] > 0
    cut = side.any(1) & ~side.all(1)
    lines = []
    for tri, over in zip(p[cut], side[cut]):
        ends = [tri[i]+(tri[j]-tri[i])*tri[i, 1]/(tri[i, 1]-tri[j, 1]) for i, j in ((0, 1), (1, 2), (2, 0)) if over[i] != over[j]]
        lines.append([ends[0][[0, 2]], ends[1][[0, 2]]])
    return np.array(lines)


def profile(lines, eye, angles):
    """How far from `eye` each of some ways first meets the lines."""
    way = np.stack((np.cos(angles), np.sin(angles)), -1)
    a, v = lines[:, 0]-eye, lines[:, 1]-lines[:, 0]
    under = way[:, None, 0]*v[None, :, 1]-way[:, None, 1]*v[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (a[:, 0]*v[:, 1]-a[:, 1]*v[:, 0])/under
        along = (a[:, 0]*way[:, None, 1]-a[:, 1]*way[:, None, 0])/under
    far = np.where((far > 0) & (along >= 0) & (along <= 1), far, np.inf)
    return eye+way*far.min(1)[:, None]


def sharpest(line, step=.008):
    """The most a line turns, in degrees, between one stretch of `step` and the next."""
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.arange(0, length[-1], step)
    q = np.stack([np.interp(at, length, line[:, k]) for k in (0, 1)], -1)
    v = np.diff(q, axis=0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip((v[1:]*v[:-1]).sum(1), -1, 1))).max())


class OneSkin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.figure = Figure()

    def same(self, a, b):
        self.assertEqual([x.tobytes() for x in a], [x.tobytes() for x in b])

    def test_figures_without_whole_arms_keep_every_bit(self):
        """What lies in the boxes of distances is nothing to them."""
        other = np.full_like(self.figure.grids, .01)
        for angle in (0, 90, 165):
            self.same(self.figure.bent(angle, self.figure.join(whole=False)), self.figure.bent(angle, self.figure.join(False, other)))

    def test_hanging_arms_are_left_as_they_are(self):
        other = np.full_like(self.figure.grids, .01)
        self.same(self.figure.bent(0, self.figure.join()), self.figure.bent(0, self.figure.join(grids=other)))
        self.same(self.figure.bent(0, self.figure.join()), self.figure.bent(0, self.figure.join(whole=False)))

    def test_raised_arms_and_the_trunk_get_one_skin(self):
        """Where the two only meet, the corner under the arm is as sharp as they cross. One skin rounds it."""
        corners = self.figure.corners
        for angle, eye, ways in ((90, (.30, 1.17), (50, 220)), (165, (.34, 1.34), (105, 232)), (180, (.34, 1.34), (105, 232))):
            with self.subTest(angle=angle):
                points, normals = self.figure.bent(angle, self.figure.join())
                self.assertTrue(np.isfinite(points).all() and np.isfinite(normals).all())
                plain = self.figure.bent(angle, self.figure.join(), raised=False)[0]
                moved = np.linalg.norm(points-plain, axis=1)
                self.assertGreater(moved.max(), .008)
                self.assertLess(moved.max(), .08)
                self.assertEqual(moved[self.figure.points[:, 2] < 1.].max(), 0)          # the waist and the hands stay
                angles = np.radians(np.linspace(*ways, 600))
                before, after = (profile(section(p, corners), np.array(eye), angles) for p in (plain, points))
                self.assertTrue(np.isfinite(before).all() and np.isfinite(after).all())
                self.assertGreater(sharpest(before), 45)
                self.assertLess(sharpest(after), min(50, sharpest(before)-10))

    def test_any_number_of_threads_gives_the_same(self):
        from studio import clay
        library = ct.CDLL(str(clay._linux_library("sculpting")))
        seen = []
        for helpers in (0, 1, 7):
            library.ashen_crew(helpers)
            try:
                with mock.patch.object(clay, "_native", lambda: library):
                    seen.append(self.figure.bent(120, self.figure.join()))
            finally:
                library.ashen_crew(-helpers)
        for other in seen[1:]:
            self.same(seen[0], other)


if __name__ == "__main__":
    unittest.main()
