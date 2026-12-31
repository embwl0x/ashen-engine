"""Depth, a mask of things and a line drawing, written beside a film in NAME.passes/. What they are called and how they are coded is
here, so that every renderer writes the same files. The renderer only tells how far away each dot is and what is there."""
from hashlib import blake2b
import io
import json

import numpy as np
from PIL import Image

from .schema import Problem

NAMES = "depth", "things", "lines"
NEAR, FAR = .1, 10000.          # metres the grey of depth runs between, unless a range is given
HAIR = 1.5                      # strands are drawn at least this many dots wide, which closes most of the gaps between them
CREASE = 40                     # degrees between two neighbouring dots of one thing that draw a line
JUMP = .01                      # and a step in depth that does: this share of the distance more than its slope goes on
FORMULA = "distance = near × (far / near) ^ ((65535 − value) / 65534)"


def asked(args, size, frames):
    """What a request asks for beside the movie, and how large that can get. None if it asks for nothing."""
    names = [name for name in NAMES if name in args.get("passes", ())]
    if "depth_range" in args and "depth" not in names:
        raise Problem("depth_range", "Ask for passes with depth, or leave out depth_range")
    if not names:
        return None
    out = dict(list=names)
    if "depth" in names:
        near, far = args.get("depth_range", (NEAR, FAR))
        if not 0 < near < far < float("inf"):
            raise Problem("depth_range", "Give the near and the far end in metres, such as [0.5, 50]")
        out.update(near=near, far=far)
    large = size[0]*size[1]*frames*sum({"depth": 2, "things": 3, "lines": 1}[name] for name in names)
    out.update(frames=frames, megabytes_at_most=round(large/1e6, 1))             # before PNG packs them
    return out


def grey(metres, near, far):
    """16-bit grey for distances along the view: 65535 is near, 1 is far, both ends hold what lies beyond, and 0 is nothing."""
    out = np.zeros(metres.shape, "u2")
    there = metres > 0
    out[there] = np.rint(65535-65534*np.log(np.clip(metres[there], near, far)/near)/np.log(far/near))
    return out


def lines(metres, things, facing, strands):
    """255 where one thing ends before another or nothing, where it steps in depth and at a crease, else 0. A line lies on
    the nearer side. Within one thing a strand draws none, so there is no line between hair and head."""
    out = np.zeros(things.shape, bool)
    near = np.where(metres > 0, 1/np.maximum(metres, 1e-9), 0)              # even along a flat surface, unlike metres
    for axis in (0, 1):
        name, w, way, hair, mark = (np.moveaxis(a, axis, 0) for a in (things, near, facing, strands, out))
        slope = np.diff(w, axis=0)
        bend = np.abs(np.diff(slope, axis=0))
        edge = np.full((1, *slope.shape[1:]), np.inf)
        most = JUMP*np.maximum(w[:-1], w[1:])
        step = (np.minimum(np.concatenate((edge, bend)), np.concatenate((bend, edge))) > most) & (np.abs(slope) > most)
        crease = (way[:-1]*way[1:]).sum(-1) < np.cos(np.radians(CREASE))
        same = name[:-1] == name[1:]
        line = ~same | (step | crease) & (name[:-1] > 0) & ~hair[:-1] & ~hair[1:]
        first = w[:-1] >= w[1:]
        mark[:-1] |= line & first
        mark[1:] |= line & ~first
    return out.view("u1")*255


def png(pixels):
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG", compress_level=1)
    return out.getvalue()


def colour(name, turn=0):
    """The colour of a name comes from the name alone, so it is the same in every shot. `turn` gives further ones."""
    rgb = tuple(blake2b((f"{name}\0{turn}" if turn else name).encode(), digest_size=3).digest())
    return rgb if any(rgb) else colour(name, turn+1)                              # black is for nothing


def thing(one, shot, towns=()):
    """What something in a picture is called, as agent point names it, though a person is one thing with hair and clothes and
    so is a model with all its parts. Gives the name, or one for each of a crowd, or None for what is not solid: light,
    smoke and sparks. A town gives (its name, the runs of its blocks and streets). And whether it is water, which is
    never looked through."""
    whole = getattr(one, "thing", None)                                           # s.sculpt and s.model hand out parts
    base = whole or getattr(one, "owner", None) or getattr(one, "called", None) or getattr(one, "known_as", None) or "unnamed"
    part = getattr(one, "part", None)
    shape = shot.data.get("objects", {}).get(base, {}).get("shape") or getattr(one, "studio_primitive", (None,))[0]
    if getattr(one, "light", False) or hasattr(one.mesh, "smoke") or shape in ("sparks", "dust", "smoke"):
        return None, False
    water = part in ("water", "river") or shape in ("pool", "spray")
    if hasattr(one, "who"):
        return (f"{base}.person" if base in towns else [f"{base}.{k}" for k in one.who]), water
    if base in towns and not part:                                                # the town itself, or what drives in it
        street = f"{base} street"
        return ((street, blocks(one.mesh, base)) if hasattr(one.mesh, "lines") else street), water
    if whole or not part or shape in ("sculpture", "model") or base == getattr(one, "known_as", None):
        return base, water
    return f"{base}.{part}", water


def blocks(mesh, town):
    """The blocks and streets of a town, as agent point names them: (name, first triangle, how many) along its corners."""
    starts, lines, called = sorted(mesh.plots), mesh.lines or (), mesh.names
    names = [f"{town} street"]
    for block in map(mesh.plots.get, starts):
        names.append(names[0] if not block else f"{town} street {block}" if block in lines else f"{town} block {called.get(block, block)}")
    which = np.searchsorted(starts, np.asarray(mesh.corners).reshape(-1, 3)[:, 0]//4, "right")       # plots are counted in quads
    cuts = np.flatnonzero(np.diff(which))+1
    return [(names[which[a]], int(a), int(b-a)) for a, b in zip((0, *cuts), (*cuts, len(which)))]


class Folder:
    """The files of the passes of one film. Frames are added in order, by whoever writes the movie."""

    def __init__(self, path, plan, size, fps):
        self.path, self.plan, self.size, self.fps = path, plan, size, fps
        self.colours, self.moved, self.clear, self.frames = {}, {}, set(), []
        for name in plan["list"]:
            (path/name).mkdir(parents=True)

    def give(self, names):
        """A colour for each name. One that is already taken in this shot is moved, and passes.json says so."""
        for name in sorted(set(names)-self.colours.keys()):
            taken = {rgb: other for other, rgb in self.colours.items()}
            rgb, turn = colour(name), 0
            while rgb in taken:
                if not turn: self.moved[name] = dict(same_as=taken[rgb])
                turn += 1
                rgb = colour(name, turn)
            self.colours[name] = rgb
        return [self.colours[name] for name in names]

    def add(self, frame):
        file = f"{len(self.frames):06}.png"
        for name in ("depth", "lines"):
            if name in frame:
                (self.path/name/file).write_bytes(frame[name])
        if "things" in frame:
            colours = np.array([(0, 0, 0), *self.give(frame["names"])], "u1")
            (self.path/"things"/file).write_bytes(png(colours[frame["things"]]))
            self.clear.update(frame["clear"])
        self.frames.append(frame["camera"])

    def close(self):
        said = lambda rgb: "#%02x%02x%02x" % rgb
        out = dict(size=list(self.size), fps=self.fps, frames=len(self.frames), passes=self.plan["list"])
        if "depth" in self.plan["list"]:
            out.update(near=self.plan["near"], far=self.plan["far"], formula=FORMULA,
                       depth="metres from the camera plane. 65535 is near or closer, 1 is far or farther, 0 is nothing")
        if "lines" in self.plan["list"]:
            out.update(lines="white where a thing ends, steps in depth or creases, on black", crease_degrees=CREASE, depth_step_percent=100*JUMP)
        if "things" in self.plan["list"]:
            out.update(things={name: said(rgb) for name, rgb in sorted(self.colours.items())},
                       moved={name: dict(row, would_be=said(colour(name))) for name, row in sorted(self.moved.items())},
                       clear=sorted(self.clear-self.colours.keys()))
        out.update(hair_pixels=HAIR, camera="fov is up-down, in degrees. roll is in degrees, above zero it leans to the right",
                   each=self.frames)
        (self.path/"passes.json").write_text(json.dumps(out, indent=2)+"\n")
