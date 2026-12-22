"""Connect Warp to Studio's shot loop without probing Metal on a headless worker."""
from functools import partial

from studio.quality import CODECS, OPTIONS
from studio.render import render
from studio.schema import choice
from backend import Renderer, device_for
from video import stream


class WarpStudio:
    name = "ashen-warp"
    codecs = {key: CODECS[key] for key in ("h264", "prores")}
    options = {key: OPTIONS[key] for key in ("geometry", "samples", "dry_run")}
    options["quality"] = choice("standard")

    def __init__(self, device):
        self.device = device
        self.render = partial(render, renderer_type=partial(Renderer, device=device),
                              writer=stream, resolve_settings=self.resolve)

    def capabilities(self):
        device = device_for(self.device)
        return dict(device=device.name, backend="CUDA" if device.is_cuda else "CPU",
                    codecs=self.codecs, samples=[1, 2, 4], presets=["standard"],
                    suggested_render={"quality": "standard", "codec": "h264"})

    @staticmethod
    def guide(base):
        guide = {k: v for k, v in base.items() if k != "film"}
        guide.update(example={"tool": "ashen_preview", "arguments": {"scene": "start", "at": 1.5}},
                     quality="Standard SDR at native resolution. Use 1, 2 or 4 samples. Export H.264 or ProRes.",
                     custom="Use python -I -B gpu shot FILE.py for trusted Python geometry without Metal hooks.")
        return guide

    def resolve(self, args, action, size, w, h, frames, fps):
        samples = args.get("samples", 1 if size == "draft" else 4)
        plan = dict(quality="standard", geometry=args.get("geometry", "auto"), lighting="direct",
                    scale="native", samples=samples, output=[w, h], internal=[w, h],
                    frames=frames, format="SDR preview")
        if action == "render":
            codec = args.get("codec", "h264")
            plan.update(fps=fps, codec=codec, format=self.codecs[codec])
        return plan, {"samples": samples}
