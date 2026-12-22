"""Ordered Metal pass API adapted from Ashen Core rc6 (Copyright 2026 Nick, Apache-2.0).

A native pack may batch all the sample stages into one Metal command buffer
using render_samples. Python packs can instead draw to host.display in order.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, asdict
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol

import numpy as np
from .output import save_png

VERSION = 1


@dataclass(frozen=True)
class Sample:
    seconds: float
    dx: float = 0
    dy: float = 0

    def __post_init__(self):
        if self.seconds < 0 or not all(map(isfinite, (self.seconds, self.dx, self.dy))):
            raise ValueError("Expected non-negative time and finite time and offsets")


@dataclass(frozen=True)
class Host:
    context: object
    display: np.ndarray
    keep: Callable


class Pack(Protocol):
    version: int
    prepare: tuple[Callable, ...]
    stages: tuple[Callable, ...]

    def bind(self, host: Host) -> None: ...
    def samples(self, frame: int) -> tuple[Sample, ...]: ...


def _save(path, rgb):
    started = perf_counter()
    save_png(path, rgb)
    return perf_counter() - started


def render(renderer, pack: Pack, jobs):
    """Render ordered (frame, new PNG) jobs with bounded asynchronous PNG writes."""
    if pack.version != VERSION:
        raise ValueError("Expected ordered pass version 1")
    batch = getattr(pack, "render_samples", None)
    stages = tuple(getattr(pack, "stages", ()))
    prepare = tuple(pack.prepare)
    names = [s.__name__ for s in prepare + stages]
    if not (batch or stages) or len(set(names)) != len(names):
        raise ValueError("Use unique, named stages and at least one sample stage")
    plan, paths = [], set()
    for k, path in jobs:
        path = Path(path).resolve()
        if type(k) is not int or k < 0 or path.suffix.lower() != ".png":
            raise ValueError("Expected a non-negative frame and PNG path")
        if path in paths or path.exists():
            raise FileExistsError(path)
        paths.add(path)
        samples = tuple(pack.samples(k))
        if not samples or not all(isinstance(s, Sample) for s in samples):
            raise ValueError("Expected a non-empty sequence of samples")
        plan.append((k, path, samples))
    if not plan:
        raise ValueError("No frames requested")
    trace = dict(device=renderer.device, setup={}, frames=[])
    display = np.zeros((renderer.height, renderer.width, 3), np.uint8)
    writes = deque()

    def finish_one():
        entry, future = writes.popleft()
        entry["save_s"] = future.result()

    with ExitStack() as stack, ThreadPoolExecutor(max_workers=4) as encoder:
        def keep(obj):
            stack.callback(obj.release)
            return obj

        pack.bind(Host(renderer, display, keep))
        for stage in prepare:
            start = perf_counter()
            stage()
            trace["setup"][stage.__name__] = perf_counter() - start
        for k, path, samples in plan:
            if len(writes) >= 6:
                finish_one()
            start = perf_counter()
            if batch:
                rgb = batch(samples)
            else:
                acc = np.zeros_like(display, dtype=np.float32)
                for sample in samples:
                    display.fill(0)
                    for stage in stages:
                        stage(sample)
                    acc += display
                rgb = (acc / len(samples) + .5).astype(np.uint8)
            entry = dict(frame=k, png=path.name, draw_s=perf_counter()-start,
                         gpu_s=getattr(renderer, "gpu_s", None), samples=[asdict(s) for s in samples])
            trace["frames"].append(entry)
            writes.append((entry, encoder.submit(_save, path, rgb)))
            if len(trace["frames"]) % 30 == 0 or len(plan) < 5:
                print(f"{len(trace['frames'])}/{len(plan)} · {path.name}", flush=True)
        while writes:
            finish_one()
    return trace
