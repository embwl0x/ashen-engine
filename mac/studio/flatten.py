"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another.
"""
import numpy as np

BATCH = 16384  # corners per batch of temporary transforms and normal lengths
EYE = -4  # studio.sculpt surface kinds are negative. An eye runs down to -4.45.
LIMIT = 8_000_000  # triangles, about 1.5 GB of rows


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


def material_row(mat):
    """The nine values shared by every corner of a plain object."""
    return (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
            getattr(mat, "emission", 0), getattr(mat, "tag", 0))


def _normalize(normals):
    # Three components in float32, in the same order as the row-wise norm.
    for first in range(0, len(normals), BATCH):
        rows = normals[first:first+BATCH]
        x, y, z = rows.T
        length = x*x + y*y + z*z
        rows /= np.sqrt(length)[:, None]


def _single(chunk, item, pick, optics):
    mesh = item.mesh
    chunk[:, :3] = (mesh.positions @ item.transform.T + item.position)[pick]
    chunk[:, 3:6] = (mesh.normals @ np.linalg.inv(item.transform))[pick]
    _finish(chunk, item, optics)


def holds(item):
    """What rain finds. 0 is a thing, which drains. On ground, 1 plus how well water stands there."""
    if (said := getattr(item, "holds", None)) is not None:
        return 1+said                                  # a ground layer says
    mat = item.material
    if hasattr(item.mesh, "sea"):
        return 3.                                      # water that has waves
    drinks, made = getattr(mat, "drinks", None), getattr(mat, "made", None)
    if drinks is None and isinstance(made, dict): drinks = made.get("drinks")
    if drinks is not None:
        return 2.-drinks                               # its maker says, so it takes rain as ground does
    ground = (getattr(item, "floor", False) or getattr(item, "owner", None) == "floor" or hasattr(item.mesh, "grove")
              or getattr(item, "studio_primitive", (None,))[0] == "terrain")
    return 2. if ground else 0.                        # bare floors, land and terrain are hard


def _finish(chunk, item, optics):
    mat = item.material
    chunk[:, 6:15] = material_row(mat)
    if optics:
        # How much light passes, brushing and wall thickness, packed as in a Metal record.
        packed = (round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
                  + 65536*round(getattr(mat, "thickness", 0)*1000))
        chunk[:, 15] = packed if item.casts_shadow else -packed-1
        if not getattr(mat, "emission", 0):           # what does not glow says here what rain finds
            chunk[:, 13] = -holds(item)
        if getattr(item.mesh, "alive", 0):            # a layer of a place keeps the light of its picture
            chunk[:, 11] = -item.mesh.alive


def _copies(chunk, items, pick, optics):
    """Transform adjacent copies together, keeping the original matrix precision."""
    mesh = items[0].mesh
    transforms = np.stack([item.transform for item in items])
    positions = np.stack([item.position for item in items])
    out = chunk.reshape(len(items), -1, chunk.shape[1])
    out[..., :3] = (mesh.positions @ transforms.transpose(0, 2, 1) + positions[:, None, :])[:, pick]
    out[..., 3:6] = (mesh.normals @ np.linalg.inv(transforms))[:, pick]
    _finish(chunk, items[0], optics)


def swarm_materials(out, rows):
    """Broadcast each record's material over corners or triangles."""
    out[..., :3] = rows[:, None, 24:27]
    out[..., 3:6] = np.minimum(rows[:, None, 28:31], 1)   # more grain than that is smoke, which has a mesh of its own
    out[..., 6:9] = rows[:, None, 15:24:4]


def _swarm(chunk, item, pick, optics):
    """Place every copy from its record. See studio.swarm for the layout."""
    r, mesh = item.records, item.mesh
    copies = chunk.reshape(item.count, -1, chunk.shape[1])
    points, normals = mesh.positions[pick], mesh.normals[pick]
    # Keep each copy intact, even if a single mesh exceeds the target.
    step = max(1, BATCH // len(points))
    for first in range(0, item.count, step):
        out, rows = copies[first:first+step], r[first:first+step]
        # Translations and material fields sit in the last column. When the
        # other columns agree, transform and normalize just one mesh.
        matrices = rows[:, :24].reshape(-1, 6, 4)[:, :, :3]
        if len(rows) > 1 and (matrices == matrices[:1]).all():
            matrices = matrices[:1]
        place, normal = matrices[:, :3], matrices[:, 3:]
        np.add(points @ place.transpose(0, 2, 1), rows[:, None, 3:12:4], out=out[..., :3])
        directions = np.asarray(normals @ normal.transpose(0, 2, 1), "f4")
        _normalize(directions.reshape(-1, 3))
        out[..., 3:6] = directions
        # Assemble the material once per copy before broadcasting to corners.
        material = np.empty((len(rows), 1, 9+optics), "f4")
        swarm_materials(material, rows)
        if optics:
            material[:, 0, 9] = rows[:, 27]
            material[:, 0, 7] = np.where(rows[:, 19], rows[:, 19], -rows[:, 31])
        out[..., 6:15+optics] = material


def flatten(scene, shadows=True, local=False, optics=False, data=False, matter=False):
    """Return (vertices, casters).

    local adds three columns with each corner's position in its own mesh.
    data adds four before those with the numbers a shot gave each copy of a swarm.
    optics is for a renderer with all of Core.metal's surfaces, such as OpenGL.
    It adds a column for glass and brushed metal, keeps the skin, hair and eyes
    of a generated character and draws smoke. Otherwise characters get plain
    materials and smoke is left out.
    """
    own = 15+optics
    width = own+4*data+4*matter+3*local
    items = [item for item in scene.objects if optics or not hasattr(item.mesh, "smoke")]
    if not optics and any(getattr(item.mesh, "paint", None) for item in items):
        raise RuntimeError("Pictures need the Metal or the OpenGL renderer")
    if any(hasattr(item.mesh, "rest") for item in items):
        raise ValueError("Sculptures, figures, models and places that move are drawn on a Mac. Everything else in this scene can be drawn here, and so can a place with life 0")
    if not items:
        return np.empty((0, width), "f4"), None
    corners = [getattr(item.mesh, "corners", None) for item in items]
    sizes = [len(item.mesh.positions if c is None else c)*getattr(item, "count", 1) for item, c in zip(items, corners)]
    if sum(sizes) > 3*LIMIT:
        raise ValueError(f"This scene has {sum(sizes)//3:,} triangles and this renderer draws up to {LIMIT:,}. "
                         "Use fewer or simpler copies, or render it on a Mac")
    vertices = np.empty((sum(sizes), width), "f4")
    start = pending = 0
    stop = 0
    while stop < len(items):
        i = stop
        stop += 1
        item, order, size = items[i], corners[i], sizes[i]
        mesh, count = item.mesh, getattr(item, "count", 1)
        pick = slice(None) if order is None else order
        if not size:
            continue
        swarm = hasattr(item, "records")
        if not swarm and getattr(mesh, "paint", None) is not None:
            # Bound both the transformed vertices and the expanded corners.
            limit = min(len(items), i+BATCH//max(size, len(mesh.positions)))
            while stop < limit:
                other = items[stop]
                if (other.mesh is not mesh or hasattr(other, "records") or other.material is not item.material or
                        other.casts_shadow != item.casts_shadow or other.transform.dtype != item.transform.dtype or
                        np.asarray(other.position).dtype != np.asarray(item.position).dtype):
                    break
                stop += 1
            count = stop-i
        end = start + size*(stop-i)
        chunk = vertices[start:end]
        if swarm:
            # Normalize consecutive single objects together. A swarm already
            # normalizes its directions while they are contiguous in cache.
            _normalize(vertices[pending:start, 3:6])
            _swarm(chunk, item, pick, optics)
            pending = end
        elif stop > i+1:
            _copies(chunk, items[i:stop], pick, optics)
        else:
            _single(chunk, item, pick, optics)
        code = getattr(item.material, "matter", 0) if matter else 0
        if hasattr(mesh, "surface") and not code:
            surface = np.asarray(mesh.surface, "f4") if optics else _figure(mesh.surface)
            chunk.reshape(count, -1, width)[..., 6:12] = surface[pick]
            if swarm and count and item.records[0, 30] == -21:
                rgb = item.records[:, 32:36].astype("u4")
                dyes = ((rgb[..., None] >> [16,8,0]) & 255).astype("f4")/255
                out = chunk.reshape(count, -1, width)
                for i in range(4):
                    use = surface[pick,0] == -1-i
                    out[:,use,6:9] = dyes[:,i:i+1]**2*surface[pick[use],1,None]
            if swarm and hasattr(mesh,"rule"):
                chunk.reshape(count, -1, width)[..., 6:9] *= item.records[:,None,24:27]
        if hasattr(mesh, "smoke"):
            chunk.reshape(count, -1, width)[..., 11] = 2+np.asarray(mesh.smoke, "f4")[pick]
        if data:
            chunk.reshape(count, -1, width)[..., own:own+4] = item.records[:, None, 32:36] if swarm else 0
        if matter and not code:
            chunk[:,own+4*data:own+4*data+4] = 0
        if code:
            chunk[:,11] = 0
            # Like coreGeometry, keep the lengths of the three axes, without their turn.
            axes = item.records[:,:12].reshape(count,3,4)[:,:,:3] if swarm else np.broadcast_to(item.transform,(count,3,3))
            at = own+4*data
            block = chunk.reshape(count,-1,width)[...,at:at+4]
            block[...,:3] = getattr(mesh,"flat",mesh.positions)[pick]*np.linalg.norm(axes,axis=1)[:,None,:]
            block[...,3] = code
        if local:
            chunk.reshape(count, -1, width)[..., -3:] = getattr(mesh,"flat",mesh.positions)[pick]
        if code and hasattr(mesh,"surface"):
            dust = mesh.surface[pick]
            if hasattr(mesh,"damp"):
                chunk[:,6:9] *= 1-.59*dust[:,3:4]
                chunk[:,9] -= .34*dust[:,3]
            chunk[:,10:12] = dust[:,[5,4]]
            chunk[:,-3:] = dust[:,:3]
        start = end
    _normalize(vertices[pending:, 3:6])
    casters = None
    if shadows:
        casts = [item.casts_shadow for item in items]
        if len(vertices) and all(casts):
            casters = np.ascontiguousarray(vertices[:, :3])
        elif any(casts):
            # Copy adjacent casting objects together. A per-corner mask
            # would also allocate an integer index for every selected row.
            edges = np.flatnonzero(np.diff(np.asarray(casts, bool), prepend=False, append=False))
            spans = np.cumsum([0, *sizes])[edges].reshape(-1, 2)
            if (spans[:, 1] > spans[:, 0]).any():
                casters = np.concatenate([vertices[a:b, :3] for a, b in spans])
    return vertices, casters
