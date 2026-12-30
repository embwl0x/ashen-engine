"""The corner of a bent elbow.

Skin that turns with two bones goes round the outside of a joint in an arc, like a hose. An arm has the end of a bone there:
both its outer sides run on straight until they meet. How far that is out depends on how much the elbow bends, and where on
the sleeve on which way it does, so it is worked out for a few bends and a few ways, and a pose takes what lies between."""
import numpy as np

from .bones import hinge_lines, hinge_span
from .moves import Mover, across
from .muscles import CHANGE

BENDS, STANDS = np.radians([0, 55, 80, 105, 145]), (0., 1., .8, .35, 0.)      # and how much the bone stands out there: in a folded arm it lies flat under the skin
WAYS = np.radians([-90, -60, -30, 0, 30, 60, 90])      # round the arm, from the way it already bends at rest. Nothing at either end
MOST, BLUNT = .2, 6.                              # of the thickness: how far the corner stands out at most, and how suddenly that stops it
BONE = .9                                        # how broad the end of the bone is, and what lies beside it comes out half as far
ROUND, FULL = .16, .78                            # no bone ends in an edge, and cloth over it even less


class Elbows:
    """What every elbow of a figure moves, as rows for `coreAct`, from row `first` on."""

    def __init__(self, s, p, bind, skin, first=0):
        self.arms, rows = [], []; move = Mover(s)
        for i, _ in hinge_lines(s, move):
            l = s.limbs[i]; j = l.joints
            if l.name not in move.arms or not (span := hinge_span(j, 1, 1)): continue
            along, turn, _ = span; inside = across(along, turn if np.linalg.norm(turn) > .1 else move.ahead, [0, 0, 1], move.side); side = np.cross(along, inside); a = s.start[i]
            own = [*range(a, s.start[i+1]), *(s.start[k] for k, q in enumerate(s.limbs) if q.kind == "ulna" and q.on == l.name)]
            at = np.flatnonzero(skin & (np.linalg.norm(p-j[1], axis=1) < 3.5*l.radii[1])); w = bind["weight"][at]/65535.; on = (w*np.isin(bind["bone"][at], own)).sum(1) > .9; at, w = at[on], w[on]
            t = 1-(w*(bind["bone"][at] == a)).sum(1); on = (t > .004) & (t < .996); at, t = at[on], t[on]
            if len(at) < 50: continue
            q = p[at]-j[1]; made = {}
            for m, way in enumerate(WAYS[1:-1], 1):
                out, beside = -(np.cos(way)*inside+np.sin(way)*side), np.cos(way)*side-np.sin(way)*inside; high = np.maximum(q @ out, 0); wide = max(np.percentile(np.abs(q @ beside), 95), 1e-6); bone = .5+.5*np.exp(-((q @ beside)/(BONE*wide))**2)
                for n, bend in enumerate(BENDS[1:-1], 1):
                    far = 1/np.cos(np.minimum(bend*(.5-np.hypot(t-.5, ROUND)+ROUND)*FULL, 1.45))-1; far = far/(1+(far/MOST)**BLUNT)**(1/BLUNT); much = high*far*bone*STANDS[n]; some = much > 1e-5
                    row = np.zeros(some.sum(), CHANGE); row["at"], row["p"] = at[some], much[some, None]*out; rows.append(row); made[m, n] = first, len(row); first += len(row)
            self.arms.append((a, (j[1]-j[0])/np.linalg.norm(j[1]-j[0]), (j[2]-j[1])/np.linalg.norm(j[2]-j[1]), inside, side, made))
        self.rows = np.concatenate(rows) if rows else np.zeros(0, CHANGE)

    def now(self, R):
        """Which rows count in a pose, and how much."""
        for a, up, low, inside, side, made in self.arms:
            d = R[a].T @ R[a+1] @ low; bend = np.arccos(np.clip(d @ up, -1, 1)); way = np.arctan2(d @ side, d @ inside)
            n, m = (np.clip(np.interp(v, k, np.arange(len(k))), 0, len(k)-1) for v, k in ((bend, BENDS), (way, WAYS)))
            for (x, y), rows in made.items():
                much = max(0, 1-abs(m-x))*max(0, 1-abs(n-y))
                if much > 1e-3 and rows[1]: yield (*rows, float(much))
