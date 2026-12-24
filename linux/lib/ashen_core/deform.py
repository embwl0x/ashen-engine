"""Evaluate imported model poses before expanding the indexed mesh for OpenGL."""
from copy import copy

import numpy as np


def _cofactors(linear):
    """Signed cofactors give the normal transform even at singular blends."""
    x, y, z = linear.transpose(1, 0, 2)
    cof = np.stack((np.cross(y, z), np.cross(z, x), np.cross(x, y)), axis=1)
    cof[(x*cof[:, 0]).sum(1) < 0] *= -1
    return cof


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
        bone_normals = None
        # Bound temporary storage even for a large skin with many influences.
        for start in range(0, len(p), 16384):
            part = slice(start, start+16384)
            skin = mesh.skin[part]
            # Import sorts weights largest first and quantizes each row to sum
            # to 65535. A rigid batch needs just one transform per bone.
            if np.all(skin[:, ways] == 65535):
                if bone_normals is None:
                    bone_normals = _cofactors(mesh.bones[:, :, :3])
                matrix = np.take(mesh.bones, skin[:, 0], axis=0)
                cof = np.take(bone_normals, skin[:, 0], axis=0)
            else:
                matrix = np.zeros((len(skin), 3, 4), "f4")
                for k in range(ways):
                    weights = skin[:, ways+k]
                    if not weights.any():
                        continue
                    weight = weights.astype("f4") / 65535
                    matrix += np.take(mesh.bones, skin[:, k], axis=0) * weight[:, None, None]
                cof = _cofactors(matrix[:, :, :3])
            p[part] = np.einsum("nij,nj->ni", matrix[:, :, :3], p[part]) + matrix[:, :, 3]
            turned = np.einsum("nij,nj->ni", cof, n[part])
            length = np.linalg.norm(turned, axis=1, keepdims=True)
            np.divide(turned, length, out=n[part], where=length > 1e-20)
    out.positions, out.normals = p, n
    return out
