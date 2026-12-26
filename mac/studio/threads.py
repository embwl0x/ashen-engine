"""Threads for work that numpy, SciPy or the chip does in one long call, during which Python is free for the others.
Whatever runs in Python itself goes through crew.py, which also says how many threads there may be."""
from concurrent.futures import ThreadPoolExecutor

from .crew import hands


def together(work, items, most=None):
    """What [work(i) for i in items] gives, side by side, `most` of them at once where each one holds much memory."""
    items = list(items); many = min(len(items), most or len(items), hands())
    if many < 2: return [work(i) for i in items]
    with ThreadPoolExecutor(many) as pool: return list(pool.map(work, items))


def batches(n, size=50000):
    """n rows in pieces that keep a core busy for a while and stay near it."""
    return [slice(i, min(i+size, n)) for i in range(0, n, size)]
