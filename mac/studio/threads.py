"""Threads for work that numpy, SciPy or the chip does in one long call, during which Python is free for the others.
Whatever runs in Python itself goes through crew.py. Each thread but the first holds a core that nobody has, as a helper does, so
threads that start threads, and other runs beside this one, share what is left."""
from concurrent.futures import ThreadPoolExecutor

from .machine import held


def together(work, items, most=None):
    """What [work(i) for i in items] gives, side by side, `most` of them at once where each one holds much memory."""
    items = list(items)
    with held(min(len(items), most or len(items))-1) as more:
        if not more: return [work(i) for i in items]
        with ThreadPoolExecutor(1+more) as pool: return list(pool.map(work, items))


def batches(n, size=50000):
    """n rows in pieces that keep a core busy for a while and stay near it."""
    return [slice(i, min(i+size, n)) for i in range(0, n, size)]
