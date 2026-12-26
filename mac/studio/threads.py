"""Threads for work that numpy, SciPy or the chip does in one long call, during which Python is free for the others.
Whatever runs in Python itself goes through crew.py. What a helper of the crew does stays on its own core."""
from concurrent.futures import ThreadPoolExecutor

from . import crew
from .machine import cores


def together(work, items):
    """What [work(i) for i in items] gives, side by side."""
    items = list(items)
    if len(items) < 2 or crew.inside: return [work(i) for i in items]
    with ThreadPoolExecutor(cores()) as pool: return list(pool.map(work, items))


def batches(n, size=50000):
    """n rows in pieces that keep a core busy for a while and stay near it."""
    return [slice(i, min(i+size, n)) for i in range(0, n, size)]
