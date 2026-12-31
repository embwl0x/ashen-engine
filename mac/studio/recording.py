"""Read a take as world points and turns, before giving any joint a job."""
from functools import partial
import json
import math
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .doing import align
from .crew import each

KINDS = (".bvh", ".npz", ".npy", ".glb", ".gltf", ".fbx")
LIMIT = 96 << 20
LARGE = "Too much motion in one file. Export a shorter section with just the skeleton"


def bound(frames, joints, fps):
    if not 2 <= frames <= 90000 or not 1 <= joints <= 512 or frames*joints > 2600000:
        raise ValueError(f"{frames} frames of {joints} joints. Give 2–90000 frames, at most 512 joints and 2600000 joint samples")
    if not 0 < fps <= 2000: raise ValueError("Give the motion's fps, greater than zero and at most 2000")


def order(up):
    seen = {-1}
    while len(seen) <= len(up):
        level = [i for i, p in enumerate(up) if i not in seen and p in seen]
        if not level: raise ValueError("Give a parent index for each joint, -1 for a root, with no cycles")
        seen.update(level)
        yield from level


def world(up, offsets, pos, turns, local=True):
    rest = offsets.copy()
    for i in order(up):
        p = up[i]
        if p < 0: continue
        rest[i] += rest[p]
        pos[:, i] = pos[:, p]+np.einsum("nij,nj->ni", turns[:, p], pos[:, i])
        if local: turns[:, i] = turns[:, p] @ turns[:, i]
    return rest, pos, turns


def bvh(path):
    with path.open("rb") as f:
        header = f.read(256 << 10)
        match = re.search(rb"\bMOTION\s+Frames\s*:\s*(\d+)\s+Frame\s+Time\s*:\s*([.\deE+-]+)\s*", header, re.I)
        if not match: raise ValueError("Expected BVH hierarchy, MOTION, Frames and Frame Time")
        frames, step = int(match[1]), float(match[2])
        tokens = iter(re.findall(r"[^\s{}]+|[{}]", header[:match.start()].decode("utf-8-sig")))
        names, up, offsets, fields, stack = [], [], [], [], []
        for word in tokens:
            if word in ("HIERARCHY", "{"): continue
            if word in ("ROOT", "JOINT", "End"):
                name = next(tokens)
                up.append(stack[-1] if stack else -1)
                stack.append(len(names))
                names.append(name if word != "End" else "")
                fields.append([])
            elif word == "}": stack.pop()
            elif word == "OFFSET": offsets.append([float(next(tokens)) for _ in range(3)])
            elif word == "CHANNELS":
                n = int(next(tokens))
                if not 0 <= n <= 6: raise ValueError("Expected up to six BVH channels per joint")
                fields[stack[-1]] = [next(tokens).lower() for _ in range(n)]
            else: raise ValueError(f"Unexpected BVH field {word}")
        fps = 1/step if step > 0 else 0
        bound(frames, len(names), fps)
        if stack or len(names) != len(offsets): raise ValueError("Give each BVH joint an offset and close its braces")
        width = sum(map(len, fields))
        f.seek(match.end())
        data = f.read(LIMIT+1)
        if len(data)>LIMIT or not width: raise ValueError("Expected BVH motion channels within the file limit")
        values = np.fromstring(data, sep=" ")
        if values.size != frames*width: raise ValueError(f"Expected {frames} BVH frames with {width} channels each, found {values.size} numbers")
    values = values.reshape(frames, width)
    offsets = np.asarray(offsets)
    pos = np.tile(offsets, (frames, 1, 1))
    turns = np.tile(np.eye(3), (frames, len(names), 1, 1))
    k = 0
    for i, row in enumerate(fields):
        for key in row:
            axis = key[0]
            if key == axis+"position": pos[:, i] += turns[:, i, :, "xyz".index(axis)]*values[:, k, None]
            elif key == axis+"rotation": turns[:, i] = turns[:, i] @ Rotation.from_euler(axis, values[:, k, None], degrees=True).as_matrix()
            else: raise ValueError(f"Unknown BVH channel {key}")
            k += 1
    return names, up, fps, *world(up, offsets, pos, turns)


def header(f, size):
    # Check the shape too. A small zip entry can claim an enormous empty array.
    fmt = np.lib.format
    version = fmt.read_magic(f)
    read = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}.get(version)
    if not read: raise ValueError("Use NumPy format 1 or 2 with plain arrays")
    shape, _, dtype = read(f)
    if dtype.kind not in "fiubUS" or not dtype.itemsize: raise ValueError("Save numbers and joint names as plain arrays without pickle")
    if len(shape) > 4 or any(not 0 <= n <= 10000000 for n in shape) or math.prod(shape)*dtype.itemsize != size-f.tell():
        raise ValueError("Motion array size does not match its shape")


def words(v):
    """Every number and word in what a JSON file holds."""
    if isinstance(v,(dict,list)):
        for q in v.values() if isinstance(v,dict) else v: yield from words(q)
    else: yield v


def arrays(path):
    if path.suffix.lower() == ".npy":
        with path.open("rb") as f: header(f, path.stat().st_size)
        side = path.with_suffix(".json")
        if side.exists() and side.stat().st_size > 1 << 20: raise ValueError(LARGE)
        data = json.loads(side.read_text()) if side.exists() else {}
        # NumPy gives every word of a list the room of the longest, so one long word among many short ones asks for gigabytes.
        for v in data.values():
            count,long = 0,0
            for q in words(v): count,long = count+1,max(long,len(q) if isinstance(q,str) else 0)
            if count*long > 1<<18: raise ValueError(LARGE)
        data[data.pop("array", "positions")] = np.load(path, allow_pickle=False)
        return data
    with ZipFile(path) as z:
        rows = z.infolist()
        if len(rows) > 128 or sum(x.file_size for x in rows) > LIMIT: raise ValueError(LARGE)
        for x in rows:
            with z.open(x) as f: header(f, x.file_size)
    with np.load(path, allow_pickle=False) as data: return dict(data)


def named_tree(names):
    """Only infer links when the names describe a complete, unambiguous chain."""
    from .capture import SIDES, named
    ids = named(names)
    trunk = [k for k in ("root","spine","chest","neck","head") if k in ids]
    up = [-1]*len(names)
    def join(line):
        for a,b in zip(line,line[1:]): up[ids[b]] = ids[a]
    if trunk and trunk[0]=="root":
        join(trunk)
        for s in SIDES:
            for base, chain in (("root", ("thigh","shin","foot","toes")),
                                ("chest" if "chest" in ids else "spine", ("arm","forearm","hand"))):
                parts = [s+"_"+k for k in chain if s+"_"+k in ids]
                if base in ids and len(parts)>=3: join([base]+parts)
    if up.count(-1)!=1: raise ValueError("Cannot tell all links from joint_names. Give parents (-1 for root) with the rotations")
    list(order(up))
    return up


# The one body most models that move people share. Its joints come without names, always in this order. Where each bone leaves
# the one before it, arms out to the sides, in rough measures of our own: only the ways count, a move is rebuilt on other bones.
SHARED = [("pelvis",-1,(0,0,0)), ("left_hip",0,(.09,-.08,0)), ("right_hip",0,(-.09,-.08,0)), ("spine1",0,(0,.12,0)),
          ("left_knee",1,(0,-.4,0)), ("right_knee",2,(0,-.4,0)), ("spine2",3,(0,.13,0)), ("left_ankle",4,(0,-.41,0)),
          ("right_ankle",5,(0,-.41,0)), ("spine3",6,(0,.06,0)), ("left_toe",7,(0,-.06,.13)), ("right_toe",8,(0,-.06,.13)),
          ("neck",9,(0,.2,0)), ("left_collar",9,(.07,.11,0)), ("right_collar",9,(-.07,.11,0)), ("head",12,(0,.1,0)),
          ("left_shoulder",13,(.1,.03,0)), ("right_shoulder",14,(-.1,.03,0)), ("left_elbow",16,(.26,0,0)),
          ("right_elbow",17,(-.26,0,0)), ("left_wrist",18,(.25,0,0)), ("right_wrist",19,(-.25,0,0))]


COUNTS = (22,24,52,55)
REST = ("rest_positions","rest_joints")
OFFSETS = ("offsets","joint_offsets","rest_offsets")


def sided(p):
    """In the shared order up the spine crossed with the toes' forward points left."""
    hips = (p[:,1]+p[:,2])/2
    left = np.cross(p[:,9]-hips,p[:,10]-p[:,7]+p[:,11]-p[:,8])
    for i in (1,4,7,10,13,16,18,20):
        side = np.sum((p[:,i]-p[:,i+1])*left,1)
        good = side[np.isfinite(side)]
        if not len(good) or np.median(good)<=0: return False
    return True


def shared(data):
    """Name the joints of the shared body. True where it had turns alone and got the bones they turn."""
    poses = data.get("poses")
    if poses is None and "root_orient" in data and "pose_body" in data:
        poses = np.concatenate([np.asarray(data[k]).reshape(len(data[k]),-1) for k in ("root_orient","pose_body")],1)
    if poses is not None:
        poses = np.asarray(poses)
        if poses.ndim==2 and poses.shape[1] in (66,72,156,165): poses = poses.reshape(len(poses),poses.shape[1]//3,3)
        if poses.ndim!=3 or poses.shape[-1]!=3:
            raise ValueError("Give poses as rotation vectors [frames,joints,3] or 66, 72, 156 or 165 numbers per frame. For another body give joint_names and parents")
        data["local_rotvecs"] = poses
    if any(k in data for k in ("joint_names","names","parents","joint_parents","parent_indices")): return
    names, up, off = zip(*SHARED)
    known = False
    for k in POINTS+TURNS:
        if k not in data: continue
        v = np.asarray(data[k])
        if v.ndim<3 or v.shape[1] not in COUNTS: return
        if k in POINTS and v.shape[2:]==(3,) and not sided(v[:,:22].astype(float)): return
        data[k], known = v[:,:22], True
    if not known: return
    data.update(joint_names=np.array(names), parents=np.array(up))
    for k in REST+OFFSETS:
        if k in data and len(data[k]) in COUNTS: data[k] = data[k][:22]
    if any(k in data for k in POINTS+REST+OFFSETS): return
    data["joint_offsets"] = np.array(off,float)
    return True


POINTS = ("global_joint_positions", "joint_positions", "global_positions", "positions", "posed_joints", "keypoints3d", "joints", "joints_xyz", "arr_0")
TURNS = ("local_rotations", "local_joint_rotations", "local_rot_mats", "local_quaternions", "local_rotvecs",
         "global_rotations", "global_joint_rotations", "global_rot_mats", "global_quaternions", "global_rotvecs")


def fill(v, good):
    i,j = np.flatnonzero(good),np.flatnonzero(~good)
    v[j] = np.stack([np.interp(j,i,x[i]) for x in v.T],1)


def numpy_take(path):
    data = arrays(path)
    lone = shared(data)
    def get(*keys, default=None):
        return next((np.asarray(data[k]) for k in keys if k in data), default)
    points = get(*POINTS)
    local = get(*TURNS[:5])
    global_ = get(*TURNS[5:])
    values = local if local is not None else global_
    source = points if points is not None else values
    if source is None or source.ndim < 3:
        raise ValueError("Give positions [frames,joints,3], local_rotations or global_rotations. Found "+", ".join(data))
    frames, n = source.shape[:2]
    fps = get("fps", "frame_rate", "framerate", "mocap_framerate", "mocap_frame_rate")
    if fps is None or fps.size != 1:
        where = f'put {{"fps": 30}} in {path.stem}.json' if path.suffix.lower()==".npy" else "save fps=30 with the arrays in the NPZ"
        raise ValueError(f"Give the frame rate. For 30 frames per second {where}")
    fps = float(fps.item())
    bound(frames, n, fps)
    names, parents = get("joint_names", "names"), get("parents", "joint_parents", "parent_indices")
    if names is None and parents is None:
        raise ValueError(f"{n} joints have no identity. Give joint_names in column order and parents (-1 for root). For .npy put them in {path.stem}.json. A .bvh of the same move names its joints itself")
    if names is not None and (names.shape != (n,) or names.dtype.kind not in "SU" or names.nbytes > 1<<20): raise ValueError(f"Give {n} joint_names as strings")
    names = names.astype(str).tolist() if names is not None else [""]*n
    up = [-1]*n
    if parents is not None:
        if parents.shape != (n,) or parents.dtype.kind not in "iu": raise ValueError(f"Give {n} integer parents")
        up = parents.tolist()
        list(order(up))
    rest = get(*REST)
    if rest is not None and rest.shape != (n, 3): raise ValueError(f"Give rest_positions [{n},3]")
    if points is not None:
        if points.shape != (frames,n,3): raise ValueError("Give world positions [frames,joints,3]")
        points = points.astype(float)
        # Mend a marker before taking the first pose for rest or measuring a sole.
        for i in order(up):
            parent = points[:,up[i]] if up[i]>=0 else 0
            v = points[:,i]-parent
            good = ~np.isnan(v).any(1)
            if up[i]>=0: good &= np.any(v!=0,1)
            if good.any() and not good.all():
                fill(v,good)
                points[:,i] = parent+v
        return names, up, fps, points[0] if rest is None else rest, points, None
    if parents is None: up = named_tree(names)
    offsets = get(*OFFSETS)
    if offsets is None and rest is not None: offsets = rest-np.where(np.array(up)[:,None] < 0, 0, rest[up])
    if offsets is None or offsets.shape != (n,3): raise ValueError(f"Rotations need joint_offsets [{n},3] or rest_positions")
    if values.shape[2:] == (3,3):
        turns = values.astype(float)
        if not np.allclose(turns @ turns.swapaxes(-1,-2),np.eye(3),atol=.005) or (np.linalg.det(turns)<0).any():
            raise ValueError("Give orthogonal 3 by 3 rotation matrices")
    elif values.shape[2:] == (4,):
        layout = get("quaternion_order", "quat_order")
        if layout is None or layout.item() not in ("xyzw","wxyz"): raise ValueError("Give quaternion_order as xyzw or wxyz")
        turns = Rotation.from_quat(np.roll(values, -int(layout.item()=="wxyz"), -1).reshape(-1,4)).as_matrix().reshape(frames,n,3,3)
    elif values.shape[2:] == (3,) and {"local_rotvecs","global_rotvecs"} & data.keys():
        turns = Rotation.from_rotvec(values.reshape(-1,3)).as_matrix().reshape(frames,n,3,3)
    else: raise ValueError("Give rotation matrices, quaternions with quaternion_order, or local_rotvecs/global_rotvecs in radians")
    pos = np.tile(offsets.astype(float), (frames,1,1))
    root = get("root_translation", "root_positions", "translations", "trans")
    if root is not None:
        if root.shape != (frames,3): raise ValueError("Give root_translation [frames,3]")
        pos[:,np.array(up)<0] += root[:,None]
    rest, pos, turns = world(up, offsets.astype(float), pos, turns, local is not None)
    if lone:
        # The bones here stand along y. Where up is another way in the file, the first joint holds that turn all through.
        tall = np.median(turns[:,0,:,1],0)
        if (said := get("up_axis")) is not None:
            axis = said.astype(str).item().lower()
            if not re.fullmatch("[+-]?[xyz]",axis): raise ValueError("Give up_axis as x, y or z with an optional sign")
            tall = np.eye(3)["xyz".index(axis[-1])]*(-1 if axis.startswith("-") else 1)
        stand = align(np.eye(3)[1], np.eye(3)[abs(tall).argmax()]*np.sign(tall[abs(tall).argmax()]))
        rest, turns = rest @ stand.T, turns @ stand.T
    return names, up, fps, rest, pos, turns


def nodes_at(t, tree, base, clip):
    n = len(tree.above)
    v = base if t is None else clip.onto(base, t)
    rows = v[:9*n].reshape(n,9)
    return tree.stand(rows[:,:3], tree.turns(rows[:,3:6], v[-n:]), rows[:,6:])


def model_take(file, name):
    from .model import Tree, Clip
    names, up = file.nodes, file.tree["above"]
    c = next((q for q in file.clips if name is None or q["name"] == name), None)
    if not c: raise ValueError("Choose a motion clip from "+", ".join(q["name"] for q in file.clips) if file.clips else "This file has no animation clips")
    clip = Clip(c["name"], c["begin"], c["end"], c["channel"], c["layer"], c["start"], (c["t"], c["v"]), c["mode"], c["slopes"], c["heavy"], c["layers"])
    clip.nodes = len(names)
    frames = math.ceil(clip.length*60)+1
    fps = (frames-1)/clip.length
    bound(frames, len(names), fps)
    sample = partial(nodes_at, tree=Tree(**file.tree), base=file.base, clip=clip)
    rest = sample(None)
    W = np.stack(each(sample, np.linspace(0, clip.length, frames)))
    def axes(M): return M/np.maximum(np.linalg.norm(M, axis=-2, keepdims=True), 1e-10)
    return names, up, fps, rest[:,:3,3], W[:,:,:3,3], axes(W[:,:,:3,:3]) @ axes(rest[:,:3,:3]).transpose(0,2,1)


def read(path, name=None, inspect=False):
    if path.suffix.lower() not in KINDS: raise ValueError("Give a motion file ending in "+", ".join(KINDS))
    if path.stat().st_size > LIMIT: raise ValueError(LARGE)
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf", ".fbx"):
        from . import gltf, fbx
        file = (fbx if ext == ".fbx" else gltf).read(path.read_bytes(), path, motion=True)
        if inspect and (file.drawn or not file.clips): return
        return model_take(file, name), {q["name"]: q["end"]-q["begin"] for q in file.clips}
    if name: raise ValueError("clip selects a named animation in .glb, .gltf or .fbx")
    try: return (bvh if ext == ".bvh" else numpy_take)(path), {}
    except (BadZipFile, EOFError, IndexError, StopIteration, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Incomplete motion file {path.name}") from exc
