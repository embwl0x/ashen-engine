"""How far away each dot of one pose is, and what is there. mac/studio/passes.py turns that into files."""
import moderngl as gl
import numpy as np

from .renderer import Renderer, _set


class Passes(Renderer):
    """A renderer of its own, so the movie is drawn as if nobody had asked. It lays out a pose as Renderer does and draws it
    with the same vertex stage, hooks and holes, one pinhole look without light."""
    extra = dict(ASHEN_PASSES=True)

    def __init__(self, width, height, *, source=None, lifelike=False):
        if source is not None and "ASHEN_PASSES" not in (source.decode() if isinstance(source, bytes) else source):
            raise ValueError("The core.glsl of this shot is older than passes. Bring its changes into today's linux/core.glsl")
        super().__init__(width, height, 64, 1, source=source, lifelike=lifelike)
        try:
            both = self._keep(self.ctx.texture((width, height), 4, dtype="f4"))
            self.both = self._keep(self.ctx.framebuffer([both], self._depth((width, height))))
        except BaseException:
            self.close()
            raise

    def look(self, scene, camera, thing, hair):
        """The distance along the view in metres at each dot, 0 where there is nothing, and which thing is there, from 1.
        thing(one) is studio.passes.thing for this shot. Gives also the names in that order, those that are clear,
        which way the surface at each dot faces and whether it is a strand."""
        self._thing, self._hair = thing, hair
        return self.still(scene, camera, shadows=False)()

    def _told(self, geometry, items, counts):
        geometry.items = [(item, n) for (item, _), n in zip(items, counts)]

    def _draw(self, geometry, main, reflected, i, total, sky_key, before=None):
        names, numbers, solid, glass = [], {}, set(), set()
        ids, water = np.zeros(len(geometry.starts), int), np.zeros(len(geometry.starts), bool)
        clear, start = geometry.glass, 0
        number = lambda own: numbers.get(own) or numbers.setdefault(own, names.append(own) or len(names))
        kept, runs = len(geometry.items)-len(geometry.batches), []       # the last items stay on the GPU
        for at, (item, n) in enumerate(geometry.items):
            if not n: continue
            name, wet = self._thing(item)
            if isinstance(name, tuple):                     # a town, drawn block by block while it stays on the GPU
                name, parts = name
                if at >= kept:
                    batch = geometry.batches[at-kept]
                    runs += [(batch, 3*first, 3*count, number(own)) for own, first, count in parts]
                    solid.update(own for own, _, _ in parts)
                    start += n
                    continue
            paint = getattr(item.mesh, "paint", None)
            thin = paint is not None and paint.veil > 1 and paint.numbers[3] < .5         # glass of a model
            for k in range(n):
                if name is None: continue
                own = name if isinstance(name, str) else name[k] if len(name) == n else name[0]
                ids[start+k], water[start+k] = number(own), wet
                (glass if not wet and (clear[start+k] or thin) else solid).add(own)
            start += n
        if len(names) > 65535:
            raise ValueError("The passes tell 65,535 things apart at most. Leave out things, or use fewer")
        ctx = self.ctx
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.view_buffer.write(main.tobytes())
        self.view_buffer.bind_to_uniform_block(0)
        if geometry.palette_keys:
            self._palette.bind_to_uniform_block(3)
        self.both.use()
        self.both.clear(0, 0, 0, 0, depth=1)
        nature = " nature" if main[-2, 2] > 0 else ""
        blocks = [(batch.drawn("surface city"+nature), first, count, k) for batch, first, count, k in runs]
        surfaces = [program for key, program in self.programs.items() if key.startswith("surface")]
        for program in surfaces:
            _set(program, "targetSize", self._size)
            _set(program, "passHair", float(self._hair))
        chosen = (ids > 0) & ~geometry.light & ~geometry.smoky
        for k, wet in sorted(set(zip(ids[chosen].tolist(), water[chosen].tolist()))):
            for program in surfaces:
                _set(program, "passThing", (float(k), float(wet)))
            self._render("surface"+nature, geometry, chosen & (ids == k) & (water == wet))
        for vao, first, count, k in blocks:
            _set(self.programs["surface city"+nature], "passThing", (float(k), 0.))
            vao.render(vertices=count, first=first)
        out = np.frombuffer(self.both.read(components=4, dtype="f4"), "f4").reshape(self.height, self.width, 4)[::-1]
        if (error := ctx.error) != "GL_NO_ERROR":
            raise RuntimeError(f"OpenGL could not draw the passes of this frame ({error}). Try a smaller size")
        metres, seen = out[..., 0].copy(), np.rint(out[..., 1]).astype("u4")
        strands, seen = seen >= 65536, (seen % 65536).astype("u2")
        there = np.flatnonzero(np.bincount(seen.ravel(), minlength=len(names)+1)[1:])+1      # names that show
        renumber = np.zeros(len(names)+1, "u2")
        renumber[there] = np.arange(1, len(there)+1)
        x, y = out[..., 2], out[..., 3]
        z = 1-np.abs(x)-np.abs(y)
        under = z < 0
        facing = np.stack((np.where(under, (1-np.abs(y))*np.copysign(1, x), x), np.where(under, (1-np.abs(x))*np.copysign(1, y), y), z), -1)
        facing /= np.linalg.norm(facing, axis=-1, keepdims=True)
        return metres, renumber[seen], [names[k-1] for k in there], sorted(glass-solid), facing, strands
