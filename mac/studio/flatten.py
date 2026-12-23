"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag.
"""
import numpy as np

EYE = -4  # studio.sculpt surface kinds are negative. An eye runs down to -4.45.


def _figure(surface):
    """Plain materials for a generated character.

    Its finish holds local coordinates and a negative surface kind that only
    Core.metal shades. Use the matte finish Metal gives figures in reflections
    and colour the pupil and the white of the eye from the iris coordinates.
    """
    out = np.array(surface, "f4")
    kind = out[:, 5]
    figure = kind < 0
    eye = figure & (np.round(kind) == EYE)
    radius = np.hypot(out[eye, 3], out[eye, 4])[:, None]
    colour = np.where(radius < .38, (.003, .002, .005), out[eye, :3])
    out[eye, :3] = np.where(radius > .97, (.54, .50, .47), colour)
    out[figure, 3:] = .57, 0, 0
    return out


def flatten(scene, shadows=True):
    """Return (vertices, casters). Smoke needs a translucent pass, so it is left out."""
    items = [item for item in scene.objects if not hasattr(item.mesh, "smoke")]
    if not items:
        return np.empty((0, 15), "f4"), None
    corners = [getattr(item.mesh, "corners", None) for item in items]
    sizes = [len(item.mesh.positions if c is None else c) for item, c in zip(items, corners)]
    vertices = np.empty((sum(sizes), 15), "f4")
    start = 0
    for item, order, size in zip(items, corners, sizes):
        mesh, mat = item.mesh, item.material
        pick = slice(None) if order is None else order
        chunk = vertices[start:start+size]
        chunk[:, :3] = (mesh.positions @ item.transform.T + item.position)[pick]
        chunk[:, 3:6] = (mesh.normals @ np.linalg.inv(item.transform))[pick]
        chunk[:, 6:] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                        getattr(mat, "emission", 0), getattr(mat, "tag", 0))
        if hasattr(mesh, "surface"):
            chunk[:, 6:12] = _figure(mesh.surface)[pick]
        start += size
    normals = vertices[:, 3:6]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    casters = None
    if shadows:
        mask = np.repeat([item.casts_shadow for item in items], sizes)
        if mask.any():
            casters = np.ascontiguousarray(vertices[mask, :3])
    return vertices, casters
