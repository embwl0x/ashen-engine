"""One banner in the wind over four thousand standing stones.

The stones are a swarm: one mesh, placed from arrays. The banner is cloth: it is
simulated once, then posed at any moment the shutter asks for.
"""
from functools import cache
import numpy as np
from ashen_core import box
from studio.cloth import Cloth, Fabric, sheet, triangles, weave

DURATION, ASPECT = 6, "wide"
WIDE, DROP, COLUMNS, ROWS = 1.5, 3.2, 38, 81
POINTS, QUADS = sheet(WIDE, DROP, COLUMNS, ROWS)
STONE = box(.16, .10, .9)
N = 4000
angle, reach = np.arange(N)*2.399963, 9+.62*np.sqrt(np.arange(N))
FIELD = np.column_stack((reach*np.cos(angle), 3+reach*np.sin(angle), np.zeros(N)))


def wind(t):
    gust = 5*np.exp(-((t-2.2)/.45)**2)
    return 1.2+.8*np.sin(t*1.7), 3.2+1.5*np.sin(t*2.3)+gust, .3


@cache
def banner():
    links, give = weave(POINTS, QUADS)
    free = np.ones(len(POINTS))
    free[:COLUMNS] = 0                       # the top row is tied to the bar
    cloth = Cloth(POINTS+[0, 0, 4.1], links, faces=triangles(QUADS), freedom=free, give=give,
                  weight=.3*WIDE*DROP/len(POINTS))
    return cloth.record(DURATION, wind=wind), Fabric(QUADS, len(POINTS))


def build(s, t):
    s.camera((-1.5+.25*t, -4.9, 1.3), (.1, 0, 2.35), 46)
    s.light((-.62, -.45, .34), power=3.4, color=(1, .74, .48), ambient=.42, fog=.007,
            horizon=(.80, .46, .30), zenith=(.10, .17, .34))
    s.water(0, 400, color="#0a1016")
    lift = .75+.35*np.sin(reach*.5-t*2.4)
    s.swarm(STONE, FIELD+np.column_stack((0*lift, 0*lift, lift)), scale=1, color="#39424d", roughness=.35, metallic=.6, shadow=False)
    moment, fabric = banner()
    s.add("cylinder", "#20252c", (-.85, 0, 4.12), (.025, .025, 1.7), (0, 90, 0), metallic=1, roughness=.3)
    s.add(fabric.mesh(moment(t), (.60, .045, .030)), name="banner", roughness=.8)
