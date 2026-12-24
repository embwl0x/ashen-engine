"""Evaluate imported model poses before expanding the indexed mesh for OpenGL."""
from copy import copy

import numpy as np


def posed(mesh):
    """Apply shape deltas, then skin the vertices and inverse-transpose their normals."""
    out = copy(mesh.rest)
    p, n = out.positions.copy(), out.normals.copy()
    for start, size, weight in mesh.amounts:
        changes = mesh.shapes[start:start+size]
        p[changes["at"]] += weight * changes["p"]
        n[changes["at"]] += weight * changes["n"]
    if mesh.bones is not None:
        ways = mesh.skin.shape[1] // 2
        # Bound temporary storage even for a large skin with many influences.
        for start in range(0, len(p), 16384):
            part = slice(start, start+16384)
            skin = mesh.skin[part]
            matrix = np.zeros((len(skin), 3, 4), "f4")
            for k in range(ways):
                weight = skin[:, ways+k].astype("f4") / 65535
                matrix += mesh.bones[skin[:, k]] * weight[:, None, None]
            linear = matrix[:, :, :3]
            p[part] = np.einsum("nij,nj->ni", linear, p[part]) + matrix[:, :, 3]
            # Cofactors avoid an inverse at singular blends, matching coreSkin.
            x, y, z = linear.transpose(1, 0, 2)
            cof = np.stack((np.cross(y,z), np.cross(z,x), np.cross(x,y)), axis=1)
            turned = np.einsum("nij,nj->ni", cof, n[part])
            turned[(x*cof[:, 0]).sum(1) < 0] *= -1
            length = np.linalg.norm(turned, axis=1, keepdims=True)
            np.divide(turned, length, out=n[part], where=length > 1e-20)
    out.positions, out.normals = p, n
    return out
