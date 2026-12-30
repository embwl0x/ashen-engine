"""Where the pupil of an open lens stands in each subframe. Both renderers ask here, so a shot looks the same on both."""
from functools import cache
import math

import numpy as np


@cache
def lens_points(count):
    """Where the lens stands in each of `count` subframes of a scene that sets `lens_even`: points of the unit disk.

    The usual spiral leaves gaps along the axes, which show as stripes in blurred windows and rails. Here the shadow
    of the points on a line is nearly as even as the shadow of the whole disk, most of all across and down. The
    points still come in pairs on opposite sides, one after the other, so the picture keeps its place in every part
    of an open shutter. Pairs stand from the middle outwards, as on the usual spiral."""
    half = count // 2
    if not half:
        return np.zeros((count, 2))
    k = np.arange(half)
    points = np.sqrt((k + .5) / half)[:, None] * np.column_stack((np.cos(k * 2.3999632297), np.sin(k * 2.3999632297)))
    across = np.linspace(-1, 1, 4001)
    share = .5 + (across * np.sqrt(1 - across * across) + np.arcsin(across)) / math.pi
    wanted = np.interp((np.arange(2 * half) + .5) / (2 * half), share, across)     # the shadow of an even disk
    turns = np.r_[np.arange(180) * math.pi / 180, [0] * 6, [math.pi / 2] * 6]      # across and down count more
    ways = np.column_stack((np.cos(turns), np.sin(turns)))
    for _ in range(200):
        shadows = np.r_[points, -points] @ ways.T
        rank = shadows.argsort(0, kind="stable").argsort(0, kind="stable")
        move = (wanted[rank] - shadows) @ ways * (2 / len(ways))
        points = points + .5 * (move[:half] - move[half:])
    points = points[np.argsort(np.hypot(*points.T), kind="stable")]
    out = np.zeros((count, 2))
    out[0:2 * half:2], out[1:2 * half:2] = points, -points
    out.flags.writeable = False
    return out


def pupil(i, count, aperture_mm, even=False):
    """Where the pupil stands for subframe `i` of `count`, in metres across and up from the middle of a lens
    `aperture_mm` wide. `even` takes the points of lens_points in place of the usual spiral."""
    if even:
        return .0005 * aperture_mm * lens_points(count)[i]
    radius = .0005 * aperture_mm * np.sqrt((i // 2 + .5) / ((count + 1) // 2))
    angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
    return radius * np.array([np.cos(angle), np.sin(angle)])
