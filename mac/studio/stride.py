"""How a body goes along with its legs in a walk: what the hips, the ribs, the head and the arms do through one stride.

Each row is one turn as harmonics of the stride, which begins as the left foot lands: how far it goes in degrees and when, as a share of a round.
`PLAIN` is the middle of a hundred walks of some fifty people. `SWAY` is what those do who show a walk off: the hips rise and swing further over the
leg that carries, the ribs lean against them, the feet come down on one line and a step takes its time. Only these numbers come from the recordings."""
from functools import lru_cache

import numpy as np

SPEED = 1.18                                      # metres a second at which somebody 1.75 m tall walks if nobody says how fast
# (how often in a stride, how far, when) about the axis to the left, the one up and the one ahead
PLAIN = dict(hips=((2, 1.1, .06), (1, 4.7, .45), (1, 4.8, .70)), ribs=((2, .8, .16), (1, 2.9, .06), (1, 1.6, .40)), head=((2, .7, .30), (1, 1.6, .09), (1, .8, .45)))
SWAY = dict(hips=((2, 1.7, .88), (1, 8.0, .41), (1, 8.4, .66)), ribs=((2, 1.7, .10), (1, 6.5, .97), (1, 6.0, .36)), head=((2, .8, .25), (1, 1.6, .20), (1, 1.4, .20)))
OVER = ((1, .034, .69), (1, .046, .66)); ALONG = ((2, .012, .50), (2, .009, .60))      # how far the hips go over the leg that carries and on ahead, in leg lengths
# An arm against the leg on its side: how far the upper arm and the forearm point ahead of hanging down and out from the body, in degrees. First the middle, then how it swings.
ARM = dict(plain=(((0, -5., 0), (1, 9.4, .54), (2, .8, .10)), ((0, 3.4, 0), (1, 4.8, .51)), ((0, 22.7, 0), (1, 15.1, .51), (2, 2.6, .17)), ((0, 6.1, 0), (1, 1.8, .10), (2, 1.4, .60))),
           sway=(((0, -3., 0), (1, 11., .51), (2, 1.8, .32)), ((0, 4., 0), (1, 5.4, .47), (2, 1.2, .28)), ((0, 26., 0), (1, 16., .51), (2, 4., .33)), ((0, 6.1, 0), (1, 4.5, .86), (2, 2.4, .41))))
TRAIL = .05                                       # how much later than the forearm the hand comes, in rounds
BOB = .72, .55                                    # how much of the way up to a straight leg the hips take as they pass over it, plain and swaying
OWN = .07                                         # how much one stride is bigger or smaller than another. Measured between strides of one walk
NARROW = .62                                      # how much closer to one line the feet come


def wave(row, u): often, much, when = row; return much*np.cos(2*np.pi*(often*u+when))


def turned(u, sway=0., speed=SPEED):
    """The turns of hips, ribs and head at u of a stride, each seen from the way it goes, and how far the hips are to the left and ahead."""
    k = float(np.clip(speed/SPEED, .3, 1.7))**.5
    both = lambda a, b: k*(1-sway)*wave(a, u)+sway*wave(b, u)
    return {n: np.array([both(a, b) for a, b in zip(PLAIN[n], SWAY[n])]) for n in PLAIN}, both(*OVER), both(*ALONG)


def arm(u, sway=0., speed=SPEED, big=1.):
    """Where an arm points at u of the round of the leg on its side: upper arm, forearm and hand, each ahead and out in degrees. `big` is how much of its swing it does."""
    k = big*float(np.clip(speed/SPEED, .3, 1.7))**.5
    at = lambda rows, u: sum(q[1] if not q[0] else k*wave(q, u) for q in rows)
    both = lambda i, u: (1-sway)*at(ARM["plain"][i], u)+sway*at(ARM["sway"][i], u)
    return (both(0, u), both(1, u)), (both(2, u), both(3, u)), (.85*both(2, u-TRAIL), .6*both(3, u-TRAIL))


def trunk(u, sway=0., speed=SPEED):
    """The same with each part seen from the one below it: the hips, the ribs on them and the head on those."""
    W, over, along = turned(u, sway, speed); return W["hips"], W["ribs"]-W["hips"], W["head"]-W["ribs"], over, along


def seconds(speed, sway=0.):
    """How long a stride takes somebody 1.75 m tall at a speed. Slower walks have slower and shorter steps, and one that sways takes longer ones."""
    return 1.09*float(np.interp((speed/SPEED)**2*.161, (.04, .08, .161, .29), (1.34, 1.18, 1., .89)))*(1+.18*sway)


@lru_cache(64)
def paced(gait, speed): return gait if speed == SPEED else gait.at(speed)
