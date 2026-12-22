"""Connect Warp to Studio without probing Metal on a headless worker."""
from functools import partial

from studio.headless import HeadlessStudio
from backend import Renderer, device_for
from video import stream


class WarpStudio(HeadlessStudio):
    name = "ashen-warp"
    lighting = "direct"
    custom = "Use python -I -B gpu shot FILE.py for trusted Python geometry without Metal hooks."

    def __init__(self, device):
        self.device = device
        super().__init__(partial(Renderer, device=device), stream)

    def capabilities(self):
        device = device_for(self.device)
        return dict(super().capabilities(), device=device.name, backend="CUDA" if device.is_cuda else "CPU",
                    samples=[1, 2, 4])
