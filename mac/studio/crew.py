"""Many of something, on every core this machine has to spare. Nothing else in Ashen starts processes or threads for speed.

    from .crew import each
    houses = each(build_house, rows)             # what [build_house(r) for r in rows] gives, in that order

Write the work on one item as a plain function of a module, or a functools.partial of one: arguments in, arrays out, its own
seed, nothing shared written. Do not think about cores, sizes or batches. The first items are made here and timed, and only
when the rest is worth it do other processes help. Arrays travel through shared memory. The first item that fails raises what
the plain loop raises. A call from inside a helper is the plain loop. `flow` gives the results one by one and holds few."""
from collections import deque
from contextlib import suppress
import ctypes as ct
from functools import cache
import mmap
import os
from pathlib import Path
import pickle
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from time import monotonic, process_time, thread_time

HEAD = struct.Struct("<QQ")                      # the length of the words, and how many arrays lie beside them
APART = 1 << 16                                  # an array of this many bytes travels by itself
inside = False                                   # whether this is a helper
hired, busy, spans, spent = [], threading.Lock(), [], [0., 0]    # the crew, who has it, when the chip worked, and what helpers spent and how many there were


class Unfit(Exception):
    """Somebody else cannot do this work and get the same."""


# What the machine has.

def told(name, kind=ct.c_uint64):
    value, size = kind(), ct.c_size_t(ct.sizeof(kind))
    if sys.platform != "darwin" or ct.CDLL(None).sysctlbyname(name.encode(), ct.byref(value), ct.byref(size), None, 0):
        return 0
    return value.value


@cache
def cores():
    """Real cores, fast and slow. Two threads of one core do not calculate twice as much."""
    if own := told("hw.physicalcpu", ct.c_int):
        return own
    here = os.sched_getaffinity(0)
    twins = {Path(f"/sys/devices/system/cpu/cpu{k}/topology/thread_siblings_list") for k in here}
    with suppress(OSError):
        return len({f.read_text() for f in twins})
    return len(here)


def memory():
    """All of it, and what can be had without pushing anything out."""
    if whole := told("hw.memsize"):
        return whole, whole*told("kern.memorystatus_level", ct.c_int)//100
    has = {k: int(v.split()[0])*1024 for k, v in (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())}
    return has["MemTotal"], has["MemAvailable"]


def weight():
    """What this process holds, on the chip too."""
    if sys.platform == "darwin":
        out = (ct.c_uint64*64)()
        ct.CDLL(None).proc_pid_rusage(os.getpid(), 0, out)
        return out[9]
    return int(Path("/proc/self/statm").read_text().split()[1])*mmap.PAGESIZE


@cache
def _doors():
    return [os.open(f"{tempfile.gettempdir()}/ashen-core-{os.getuid()}-{k}", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600) for k in range(cores()-1)]


def seat(taken):
    """A core nobody else in Ashen has now, or None. The system takes it back when this process ends, however it ends."""
    import fcntl
    for door in _doors():
        if door not in taken:
            with suppress(BlockingIOError):
                fcntl.flock(door, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return door


def leave(door):
    import fcntl
    fcntl.flock(door, fcntl.LOCK_UN)


# What two processes say to one another. Arrays lie in memory both see and that has no name, so none is ever left behind.

def _sheet(size):
    if hasattr(os, "memfd_create"):
        file = os.memfd_create("ashen")
    else:
        import _posixshmem
        name = "/ashen-"+os.urandom(8).hex()
        file = _posixshmem.shm_open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        _posixshmem.shm_unlink(name)
    os.ftruncate(file, size)
    return file


def _places(sizes):
    at = 0
    for size in sizes:
        yield slice(at, at+size)
        at += -(-size//64)*64


def pack(what):
    apart = []
    words = pickle.dumps(what, 5, buffer_callback=lambda b: b.raw().nbytes < APART or apart.append(b.raw()))
    if not apart and len(words) < APART:
        return HEAD.pack(len(words), 0)+words, None
    apart, words = [memoryview(words), *apart], b""              # so little goes through the socket that nobody ever waits to send
    sizes = [b.nbytes for b in apart]
    file, size = None, sum(-(-n//64)*64 for n in sizes)
    try:
        file = _sheet(size)
        with mmap.mmap(file, size, trackfd=False) as sheet:
            for place, b in zip(_places(sizes), apart):
                sheet[place] = b
    except BaseException:
        if file is not None: os.close(file)
        raise
    return HEAD.pack(0, len(sizes))+struct.pack(f"<{len(sizes)}Q", *sizes), file


def post(to, packed):
    words, file = packed
    socket.send_fds(to, [words[:HEAD.size]], [] if file is None else [file])
    to.sendall(memoryview(words)[HEAD.size:])


def say(to, *what):
    packed = pack(what)
    try:
        post(to, packed)
    finally:
        if packed[1] is not None: os.close(packed[1])


def _all(of, size):
    out = bytearray(size)
    view = memoryview(out)
    while size:
        if not (n := of.recv_into(view[-size:])):
            raise EOFError
        size -= n
    return out


def hear(of):
    first, files, _, _ = socket.recv_fds(of, HEAD.size, 1)
    if not first:
        raise EOFError
    size, count = HEAD.unpack(first+_all(of, HEAD.size-len(first)))
    if not count:
        return pickle.loads(_all(of, size))
    sizes = struct.unpack(f"<{count}Q", _all(of, 8*count))
    try:
        sheet = memoryview(mmap.mmap(files[0], sum(-(-n//64)*64 for n in sizes), trackfd=False))
    finally:
        os.close(files[0])
    words, *apart = (sheet[p] for p in _places(sizes))
    return pickle.loads(words, buffers=apart)


# A helper.

def serve(link, life):
    global inside
    inside, link = True, socket.socket(fileno=link)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.nice(10)                                                  # windows and whoever asked come first
    threading.Thread(target=lambda: (os.read(life, 1), os._exit(1)), daemon=True).start()     # who asked is gone
    import numpy  # noqa: F401  what every work wants, before there is any
    work, opened, cpu = None, 0, 0.

    def used():
        nonlocal cpu
        before, cpu = cpu, process_time()
        return cpu-before
    news = lambda: (work.chip() if hasattr(work, "chip") else (), work.tell() if hasattr(work, "tell") else None)
    while True:
        link.settimeout(None if opened else 60)                  # nobody needs one that waits this long
        try:
            word, job, *more = hear(link)
            link.settimeout(None)
            if word == "work":
                work, opened = pickle.loads(more[0]), job
                if hasattr(work, "open"): work.open()
                say(link, "ready", job, used(), weight())
            elif word == "do":
                numbers, items, told = more
                if told is not None: work.hear(told)
                held, size, since = [], 0, monotonic()
                for result in _run(work, items):
                    held.append(result)
                    size += getattr(result, "nbytes", 0)
                    if size >= 1 << 20 or monotonic()-since > .05:
                        say(link, "made", job, numbers, held, news())
                        numbers, held, size, since = numbers[len(held):], [], 0, monotonic()
                say(link, "made", job, numbers, held, news())
                say(link, "did", job, used(), weight())
            elif word == "end":
                if hasattr(work, "close"): work.close()
                work, opened = None, 0
        except (EOFError, ConnectionError, TimeoutError):
            return
        except Exception as wrong:                               # whoever asked does this one, and meets the reason first-hand
            return say(link, "failed", opened, isinstance(wrong, Unfit), f"{type(wrong).__name__}: {wrong}")


START = "import sys; sys.path[:] = {path!r}; 'gl' in {has!r} and __import__('gl').install(); from studio.crew import serve; serve({link}, {life})"


@cache
def _life():
    return os.pipe()


class Helper:
    door = told = None                           # the core it has, and the last work it was told about

    def __init__(self):
        self.size = 0
        self.link, theirs = socket.socketpair()
        one = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1")
        with theirs:
            code = START.format(path=sys.path, has=[k for k in ("gl",) if k in sys.modules], link=theirs.fileno(), life=_life()[0])
            self.process = subprocess.Popen([sys.executable, "-I", "-B", "-c", code], stdin=subprocess.DEVNULL, stdout=2,
                                            pass_fds=(theirs.fileno(), _life()[0]), env={**os.environ, **one})

    def rest(self, job):
        """Let the work go, and the core with it. It stays warm for the next."""
        leave(self.door)
        with suppress(OSError):
            say(self.link, "end", job)

    def go(self):
        hired.remove(self)
        leave(self.door)
        self.link.close()
        self.process.kill()
        self.process.wait()


# Whoever asks.

def _run(work, items):
    """The plain loop. A work that only starts an item, and gives back a call for the rest, has a few under way at once."""
    deep = getattr(work, "ahead", 0)
    begun = deque()
    for item in items:
        if deep and len(begun) == deep: yield begun.popleft()()
        if deep: begun.append(work(item))
        else: yield work(item)
    while begun: yield begun.popleft()()


def each(work, items):
    """[work(x) for x in items], only sooner."""
    items, out, began = list(items), [], monotonic()
    if inside or getattr(work, "ahead", 0):
        return list(flow(work, items))
    for item in items:
        out.append(work(item))
        if monotonic()-began > .05 and len(out) < len(items):
            took = monotonic()-began
            return out+list(_Job(work, items[len(out):], True, (len(out), took)).results())
    return out


def flow(work, items):
    """The same one by one, in order, for results too large to hold all of them."""
    items = list(items)
    if inside or len(items) < 2:
        yield from _noted(work, items)
    else:
        yield from _Job(work, items).results()


def _noted(work, items):
    for result in _run(work, items):
        if hasattr(work, "chip"): spans.extend(work.chip())
        yield result


class _Job:
    """One call. Numbers of items go out in runs, to whoever has nothing to do. This thread makes items as well. Another one
    hears what helpers have and hands out more, so that nobody waits for a long item here."""
    count = 0

    def __init__(self, work, items, whole=False, known=(0, 0.)):
        _Job.count += 1
        self.name, self.work, self.items, self.whole = _Job.count, work, items, whole
        self.at, self.front, self.room = 0, 0, len(items)        # the item wanted now, the first nobody has, and how far that may be ahead
        self.done, self.own, self.fed, self.lent, self.mine, self.wrong = {}, deque(), deque(), set(), None, None
        self.crew, self.packed, self.alone, self.looked, self.over = [], None, False, 0., False
        self.gate, self.ear = threading.Condition(), None
        self.grid, self.heavy, self.shares = getattr(work, "run", 1), hasattr(work, "open"), hasattr(work, "ahead")
        self.made, self.make = known                             # items made here, and the seconds of a core they took
        self.wait = self.expect = 0.                             # seconds of the chip they took, and what one will take as far as the work knows
        self.chip, self.bytes, self.begun = [], getattr(work, "bytes", 0), 0.
        self.came, self.most, self.last, self.rates, self.since, self.pause = 0, cores(), None, [], None, 1        # see weigh

    def left(self):
        return len(self.items)-self.front

    def cost(self):
        """Seconds of a core and seconds of the chip for one item."""
        return max(self.make/max(1, self.made), self.expect), self.wait/max(1, self.made)

    def full(self):
        """Whether the chip had no rest in the last second. Then one more helper makes nothing faster."""
        return union(self.chip, monotonic()-1) > .9 if self.chip else self.wait > 9*self.make

    def note(self, new):
        spans.extend(new)
        self.chip = [s for s in (*self.chip, *new) if s[1] > monotonic()-1]

    def take(self, mine=False):
        """The next run of items, or None."""
        if not self.left(): return self.spare()
        if self.front-self.at >= self.room: return None
        size = 1 if mine else max(1, min(self.left()//(4*len(self.crew)+4), int(.25/max(1e-9, self.cost()[0]))))
        first, self.front = self.front, min(len(self.items), (self.front//self.grid+1)*self.grid if self.grid > 1 else self.front+size)
        return range(first, self.front)

    def spare(self):
        """An item somebody else has not come to yet, once all are given out. Who has it first is right."""
        if self.wrong or getattr(self.work, "chained", False): return None
        if self.own: return (self.own.pop(),)
        runs = [[k for k in run if k >= self.at and k not in self.done and k not in self.lent] for h in self.crew for run in h.hands]
        if len(most := max(runs, key=len, default=())) < 2: return None
        self.lent.add(most[-1])
        return most[-1:]

    # Here.

    def feed(self):
        while True:
            with self.gate:
                if not self.own: self.own.extend(self.take(True) or ())
                if not self.own: return
                self.fed.append(k := self.own.popleft())
            yield self.items[k]

    def step(self):
        """One item, or False when there is none to make here."""
        if self.mine is None: self.mine = _run(self.work, self.feed())
        cpu, began = thread_time(), monotonic()
        try:
            result = next(self.mine, self)
        except Exception as wrong:                               # what helpers have of the items before it still comes out first
            with self.gate:
                self.wrong, self.mine, self.front = (self.fed[0] if self.fed else self.at, wrong), None, len(self.items)
                self.own, self.fed = deque(k for k in self.own if k < self.wrong[0]), deque()
            return True
        cpu, wall = thread_time()-cpu, monotonic()-began
        new = self.work.chip() if hasattr(self.work, "chip") else ()
        with self.gate:
            self.note(new)
            if result is self:
                self.mine = None
                return False
            self.came += 1
            if (k := self.fed.popleft()) >= self.at: self.done[k] = result
            if k or not self.heavy:                              # the first one of a film also builds the world
                self.made += 1
                self.make += cpu if self.shares else wall
                self.wait += sum(b-a for a, b in new) if new else max(0, wall-cpu)*self.shares
            else: self.begun = wall
            self.bytes = getattr(result, "nbytes", self.bytes)
            if not self.whole and self.bytes:                    # results wait for the ones before them, in an eighth of the free memory
                self.room = max(self.grid, memory()[1]//8//self.bytes)
        return True

    def hire(self):
        """More helpers, while what is left is worth their start and there are cores and memory that nobody uses."""
        if self.alone or not self.left() or monotonic()-self.looked < .25: return
        self.looked = monotonic()
        whole, free = memory()
        if self.crew and free < whole//10:                       # rather one less than a machine that swaps
            return self.crew[-1].link.shutdown(socket.SHUT_RDWR)
        make, wait = self.cost()
        new = [h for h in hired if h not in self.crew]
        start = getattr(self.work, "opening", 0)+self.begun+(.01 if new else .4)
        # What one takes, as they say themselves. Before that it is this process, which grows as well once it draws.
        size = max(h.size for h in self.crew) if self.crew else 0
        size = size or weight()*(1 if self.made else 4) if self.heavy else max(size, 1 << 27)
        room = (free-whole//10)//2//size-sum(h.state != "ready" for h in self.crew)
        most = min(self.left()//self.grid, self.room//self.grid-1, (cores()//2 if self.heavy else cores())-1)
        later = lambda n: start+max(0, self.left()-start/max(make, wait, 1e-9))*max(make/(n+1), wait)
        while len(self.crew) < min(most, self.most) and room > 0 and later(n := len(self.crew))-later(n+1) > start/10:
            if not self.ear and not busy.acquire(blocking=False):
                self.alone = True                                # the crew is at a larger work, and this is part of it
                return
            if not self.ear:
                self.ear = threading.Thread(target=self.listen, daemon=True)
                self.ear.start()
            try:
                self.packed = self.packed or pack(("work", self.name, pickle.dumps(self.work, 5)))
            except Exception:                                    # what cannot be sent is done here
                self.alone = True
                return
            if (door := seat([h.door for h in self.crew])) is None: return
            if new: h = new.pop()
            else: hired.append(h := Helper())
            h.door, h.state, h.hands, room = door, "opening", deque(), room-1
            with suppress(OSError):                              # one that is gone is noticed by who listens
                post(h.link, self.packed)
            with self.gate: self.crew.append(h)

    # There.

    def listen(self):
        while not self.over:
            for link in select.select([h.link for h in self.crew], [], [], .02)[0]:
                h = next(h for h in self.crew if h.link is link)
                try:
                    said = hear(link)
                except (EOFError, OSError):
                    said = "failed", self.name, False, "It is gone"
                with self.gate:
                    self.heard(h, *said)
                    self.gate.notify()
            with self.gate: self.hand()

    def heard(self, h, word, _, *more):
        if word == "made":
            self.done.update((k, result) for k, result in zip(*more[:2]) if k >= self.at)
            self.came += len(more[1])
            chip, news = more[2]
            self.note(chip)
            if news is not None: self.work.hear(news)
        elif word == "failed":                                   # what it had is done here
            self.alone |= more[0] or h.state == "opening"        # nobody else could either
            self.own = deque(sorted({*self.own, *(k for run in h.hands for k in run if k >= self.at)}))
            self.crew.remove(h)
            h.go()
        else:
            spent[0] += more[0]
            h.state, h.size = "ready", more[1]
            if word == "did": h.hands.popleft()

    def weigh(self):
        """Whether the last helper makes anything faster: a second with it, one without and one with it again. When less than
        half of its share was missed it goes, and the one before it is next. Otherwise that is asked again, ever later."""
        h, now = self.crew[-1] if self.crew else None, monotonic()
        if h is not self.last or any(o.state != "ready" for o in self.crew):
            self.last, self.rates, self.since = h, [], None      # somebody came or went
        if not h or not self.left() or len(self.rates) == 1 and h.hands: return
        self.since = self.since or (now, self.came)
        time, count = now-self.since[0], self.came-self.since[1]
        if time < (1 if self.rates else self.pause) or count < 2*self.grid*len(self.crew): return
        self.rates.append(count/time)
        self.since = None
        if len(self.rates) == 3:
            one, two, three = self.rates
            self.rates, self.pause = [], 2*self.pause
            if two > (one+three)/2*(1-.5/(len(self.crew)+1)):
                self.most, self.pause = len(self.crew)-1, 1

    def hand(self):
        """A run for everybody who has none, then one more to have ready."""
        self.weigh()
        if len(self.crew) > self.most and not self.crew[-1].hands: self.crew.pop().go()
        for deep in (1, 2):
            for h in self.crew[:min(self.most, len(self.crew)-(len(self.rates) == 1))]:
                if h.state != "ready" or len(h.hands) >= deep or deep == 2 and self.left() < 2*len(self.crew)*self.grid: continue
                if self.over or not self.made and self.heavy or self.full() or (run := self.take()) is None: return
                h.hands.append(run)
                news, h.told = self.work.tell() if h.told != self.name and hasattr(self.work, "tell") else None, self.name
                with suppress(OSError):
                    say(h.link, "do", self.name, run, [self.items[k] for k in run], news)
        spent[1] = max(spent[1], sum(bool(h.hands) for h in self.crew))

    def results(self):
        try:
            if hasattr(self.work, "expect"):
                self.expect = self.work.expect(self.items)
            for self.at in range(len(self.items)):
                while self.at not in self.done:
                    if self.wrong and self.wrong[0] <= self.at: raise self.wrong[1]
                    self.hire()
                    if self.at not in self.done and not self.step():
                        with self.gate:
                            if self.at not in self.done: self.gate.wait(.1)
                yield self.done.pop(self.at)
        finally:
            self.over = True
            if self.ear: self.ear.join()
            for h in self.crew:
                if h.hands or h.state != "ready": h.go()         # still at something nobody wants
                else: h.rest(self.name)
            if self.packed and self.packed[1] is not None: os.close(self.packed[1])
            if self.ear: busy.release()


# How it went.

def union(some, low=0., high=float("inf")):
    """Seconds in which at least one of some spans ran."""
    total = 0.
    for a, b in sorted(some):
        a, low = max(a, low), max(low, min(b, high))
        total += max(0., low-a)
    return total


class Machine:
    """What a job made of this machine: how many cores it kept at work, which part of the time the chip had something to do."""

    def __enter__(self):
        self.began, self.cpu = monotonic(), process_time()
        spans.clear()
        spent[:] = 0., 0
        return self

    def __exit__(self, *problem):
        pass

    def told(self):
        wall = monotonic()-self.began
        out = {"cores": round((process_time()-self.cpu+spent[0])/wall, 1), "helpers": spent[1]}
        return {**out, "chip": round(union(spans, self.began)/wall, 2)} if spans else out
