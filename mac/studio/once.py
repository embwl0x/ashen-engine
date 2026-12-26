"""Something that is costly to make and wanted again: a house, a tree, a coat. Made one time, whoever asks, in all processes.

    from .crew import every, once
    trunk = once(tree, "oak", 7.2)               # tree("oak", 7.2), or what that gave before
    houses = every(house, rows)                  # [once(house, r) for r in rows], on every core

Use it instead of lru_cache where making takes a millisecond or more. The function belongs to a module and all it needs comes
in as arguments, by which its result is found again. That result is everybody's, so its arrays cannot be written to. Whoever
tries finds out at once, and takes a copy. What cannot be pickled is made once in each process.
A number that each process hands out for itself, such as that of a material, is asked for with hangs().

While helpers draw a film, a result that took longer to make than to fetch lies in a file, which all of them read as one piece
of memory. When memory gets scarce the system drops it by itself. The files go with the process that asked for help, also when
it is killed. Two who want the same do not both make it: one waits, and takes over if the other dies."""
from collections import OrderedDict
from contextlib import contextmanager, suppress
import atexit
import fcntl
from functools import cache, partial, wraps
from hashlib import blake2b
import io
from itertools import pairwise
import os
from pathlib import Path
import shutil
from stat import S_ISDIR
import sys
import tempfile
import threading
from time import perf_counter
from types import FunctionType

from . import wire
from .machine import memory

OURS = (os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+os.sep, sys.base_prefix, sys.prefix)
folder = guard = None                        # where the files lie, and the open file whose bytes stand for what is being made
filing = False                               # whether others are at work who may want what is made here
least = 0.                                   # seconds to file and fetch something small, as measured here
kept, held, room = OrderedDict(), 0, 0       # what this process has, by name, its bytes, and the bytes it filed since it last tidied up
known = {}                                   # id of each kept value: the call that made it
trunks = []                                  # see packed()
walked = set()                               # lists of others that this process went through
shelf, making, trail = threading.RLock(), {}, threading.local()


class Kept:
    """A result, the call that makes it, the seconds that took and what it hangs on."""
    def __init__(self, call, value, took, asked, filed=False):
        self.call, self.value, self.took, self.asked, self.filed, self.packed, self.size = call, value, took, asked, filed, False, 0

    def told(self):
        return self.value, self.took, self.asked

    def seal(self):
        """Its parts for a file. From now on nobody writes to its arrays. Nothing if it cannot be pickled."""
        with suppress(Exception):
            raws, rest = parts = wire.words(self.told())
            for raw in raws: raw.obj.flags.writeable = False
            self.size = sum(raw.nbytes for raw in raws)+len(rest)
            return parts

    def right(self):
        return all(function(*args) == answer for (function, args), answer in self.asked.items())


class Namer(wire.Pickler):
    def reducer_override(self, thing):
        file = type(thing) in (FunctionType, type) and getattr(sys.modules.get(thing.__module__), "__file__", None)
        if file and not file.startswith(OURS):
            return str, (f"{thing.__qualname__} {file} {os.stat(file).st_mtime_ns}",)        # another shot may have one of the same name
        return known.get(id(thing), NotImplemented)


def name(function, args):
    """The same for the same call in every process, or for this process only, or None for what nobody could find again."""
    args = tuple(args)
    try:
        out = io.BytesIO()
        pickler = Namer(out, 5)
        pickler.fast = True                                      # equal things look equal, whether or not they are one
        pickler.dump((function, args))
        return blake2b(out.getbuffer(), digest_size=16).hexdigest()
    except Exception:
        with suppress(TypeError):
            hash((function, args))
            return function, args


def hangs(function, *args):
    """function(*args), when what is being made now is only right where that gives the same, such as a number each process
    hands out for itself. Whoever fetches the result asks again, and makes its own if the answer differs."""
    answer = function(*args)
    if getattr(trail, "asked", None): trail.asked[-1][function, args] = answer
    return answer


def reads(function):
    """For a function that opens files and has a cache of another kind. Whoever gets what it kept hangs on those files as well."""
    told = {}

    @wraps(function)
    def again(*args):
        trail.asked = [*getattr(trail, "asked", ()), {}]
        try:
            value = function(*args)
        finally:
            *trail.asked, asked = trail.asked
        told[args] = asked or told.get(args, {})
        for what, about in told[args]: hangs(what, *about)
        return value
    return again


@contextmanager
def alone(key, wait):
    """Nobody else makes this meanwhile. Gives False if somebody does and it was not to wait. The system frees the place of
    one that dies."""
    with shelf: mine = making.setdefault(key, threading.RLock())
    if not mine.acquire(blocking=wait):
        yield False
        return
    place = guard is not None and isinstance(key, str) and (1, int(key[:14], 16))
    free = True
    try:
        if place:
            try: fcntl.lockf(guard, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB), *place)
            except OSError: free, place = wait, False            # taken, or the system fears two would wait for one another
        yield free
    finally:
        if place: fcntl.lockf(guard, fcntl.LOCK_UN, *place)
        with shelf: making.pop(key, None)
        mine.release()


def once(function, *args):
    return find(name(function, args), function, args)


def find(key, function, args, wait=True, tell=True):
    """once(), when the name is known. Without waiting it gives nothing if somebody else is making it. What need not be told
    to the others is not filed."""
    if key is None: return function(*args)
    args = tuple(args)
    if not (one := kept.get(key)):
        with alone(key, wait) as free:
            if not free: return None
            call = once, (function, *args)
            one = kept.get(key) or keep(key, fetched(key, call) or made(key, call, tell))
    with shelf:
        if key in kept: kept.move_to_end(key)
    if getattr(trail, "asked", None): trail.asked[-1].update(one.asked)      # what holds this hangs on the same
    return one.value


def made(key, call, tell):
    trail.asked = [*getattr(trail, "asked", ()), {}]
    began = perf_counter()
    try:
        value = call[1][0](*call[1][1:])
    finally:
        *trail.asked, asked = trail.asked
    one = Kept(call, value, perf_counter()-began, asked)
    parts = one.seal()
    return parts and filing and tell and file(key, one, parts) and fetched(key, call) or one


def file(key, one, parts):
    """Put it where others find it, if that is quicker for them than to make it."""
    global room
    if not isinstance(key, str) or one.took <= least or one.size*8 > shutil.disk_usage(folder).free: return False
    part = f"{folder}/{key}.{os.getpid()}"
    try:
        wire.lay(*parts, lambda size: wire.whole(part))
        os.replace(part, f"{folder}/{key}")
    except OSError:
        with suppress(OSError): os.unlink(part)
        return False
    room += one.size
    if room > limit()/8:
        room, total = 0, 0
        for size, _, path in sorted(((s.st_size, s.st_mtime, e.path) for e in os.scandir(folder) if len(e.name) == 32 and (s := e.stat())), key=lambda f: -f[1]):
            total += size
            if total > limit():
                with suppress(OSError): os.unlink(path)          # whoever reads it keeps what he has
    return True


def fetched(key, call):
    """What another process made, if it is right here too."""
    if not folder or not isinstance(key, str): return None
    with suppress(FileNotFoundError), open(f"{folder}/{key}", "rb") as f:
        one = Kept(call, *wire.read(f.fileno()), filed=True)
        one.size = os.fstat(f.fileno()).st_size
        if one.right(): return one


def here(key):
    return key in kept or folder and isinstance(key, str) and os.path.exists(f"{folder}/{key}")


def offered(call):
    """Makes it, and gives whoever asked for it all there is to know. That goes with other answers, which is quicker than a file."""
    function, *args = call
    if function is not once: return function(*args)
    key = name(args[0], args[1:])
    find(key, args[0], args[1:], tell=False)
    one = kept.get(key)
    return one and not one.filed and one.told()


def accept(key, call, told):
    if told and key not in kept:
        one = Kept((once, tuple(call[1:])), *told)
        if one.seal() and one.right(): keep(key, one)


@cache
def limit():
    return memory()[0]//8


def keep(key, one):
    global held
    with shelf:
        if key in kept: return kept[key]
        kept[key] = one
        known[id(one.value)] = one.call
        if one.filed: wire.names[id(one.value)] = one.call
        held += one.size
        while held > limit() and len(kept) > 1:
            _, old = kept.popitem(last=False)
            held -= old.size
            known.pop(id(old.value), None), wire.names.pop(id(old.value), None)
        return one


def open_folder():
    """Where the files of this process lie, once it has helpers."""
    global least
    if not folder:
        ours = Path(tempfile.gettempdir(), f"ashen-once-{os.getuid()}")
        ours.mkdir(0o700, exist_ok=True)
        if (what := ours.lstat()).st_uid != os.getuid() or not S_ISDIR(what.st_mode): raise PermissionError(f"{ours} is not ours")
        sweep(ours)
        while True:
            new = tempfile.mkdtemp(dir=ours)
            owner = os.open(new, os.O_RDONLY)                    # stays open, and so locked, until this process ends
            fcntl.flock(owner, fcntl.LOCK_EX)
            if os.path.exists(new): break                        # nobody took it for a dead one's before it was locked
            os.close(owner)
        open(f"{new}/guard", "wb").close()
        os.mkdir(f"{new}/lists")
        join(new, 0.)
        atexit.register(clear)
        times, small = [perf_counter()], Kept(None, None, 1., {})
        for _ in range(3):                                       # the first file is always slow
            file("0", small, small.seal())
            fetched("0", None)
            times.append(perf_counter())
        least = min(b-a for a, b in pairwise(times))


def packed():
    """What this process has made, for helpers to take along: files, each with what came since the one before. A new helper
    takes all of them, a warm one those it lacks."""
    global trunks
    if sum(os.fstat(file).st_size for file in trunks) > limit():
        for file in trunks: os.close(file)
        trunks = []                                              # much of it is long gone here. Begin again
        for one in kept.values(): one.packed = False
    new = {key: one for key, one in list(kept.items())
           if one.size and one.took > least and isinstance(key, str) and not one.filed and not one.packed}
    if new: trunks.append(wire.pack(new, folder=folder))
    for one in new.values(): one.packed = True
    return trunks


def unpack(trunk):
    for key, one in trunk.items():
        if key not in kept and one.right(): keep(key, one)


def join(where, seconds):
    """Use the files that lie there, as a helper does all its life."""
    global folder, guard, least, filing
    folder, guard, least, filing = where, open(f"{where}/guard", "r+b"), seconds, True


def post(calls, seconds):
    """Lay out a list of calls with their names, for whoever has nothing to do, and say how long it may take one alone. The
    open file is locked as long as whoever wrote the list lives."""
    file, new = tempfile.mkstemp(dir=folder)
    fcntl.flock(file, fcntl.LOCK_EX)
    wire.lay(*wire.words(calls), lambda size: wire.whole(os.dup(file)))
    path = f"{folder}/lists/{os.path.basename(new)}-{round(seconds*1000)}"
    os.replace(new, path)
    return file, path


def tear(file, path, unwanted):
    """The list is done. Whoever still makes one that nobody wants twice sees that and takes it away himself."""
    with suppress(OSError): os.unlink(path)
    os.close(file)
    for key in unwanted: drop(key)


def posted():
    return os.listdir(f"{folder}/lists") if folder else []


def tidy():
    """Take down the lists of the dead."""
    for name in posted():
        with suppress(OSError), open(f"{folder}/lists/{name}", "rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            os.unlink(f.name)


def lend(stop, begin=lambda: None):
    """Go through the lists that others have posted, and make and file what nobody is at. Says whether there was one."""
    global walked
    names = set(posted())
    walked &= names
    if not (new := names-walked): return False
    begin()
    for file in new:
        there = partial(os.path.exists, path := f"{folder}/lists/{file}")
        with suppress(OSError):
            with open(path, "rb") as f: calls = wire.read(f.fileno())
            first = os.getpid() % len(calls)
            for key, function, args, wanted in calls[first:]+calls[:first]:
                if stop(): return True
                if not there(): break
                with suppress(Exception):                        # whoever asked meets the reason first-hand
                    if not here(key): find(key, function, args, wait=False) if wanted else leave(key, function, args)
                if not wanted and not there(): drop(key)
        walked.add(file)
    return True


def leave(key, function, args):
    """Make a piece that nobody wants twice, for whoever asked to pick up."""
    with alone(key, False) as free:
        if not free or here(key): return
        part = f"{folder}/{key}.{os.getpid()}"
        wire.lay(*wire.words(function(*args)), lambda size: wire.whole(part))
        os.replace(part, f"{folder}/{key}")


def begin(key, function, args):
    """The same for whoever asked, if nobody is at it: a list with the piece, or an empty one. An empty file tells the others."""
    with alone(key, False) as free:
        if not free or here(key): return []
        made = [function(*args)]
        open(f"{folder}/{key}", "xb").close()
        return made


def pick(key, function, args):
    """What somebody left, once he is done, to be written to as if it had been made here."""
    with alone(key, True):
        with suppress(OSError), open(f"{folder}/{key}", "r+b") as f: return wire.read(f.fileno(), change=True)
        return function(*args)


def drop(key):
    with suppress(OSError): os.unlink(f"{folder}/{key}")


def clear():
    """Only one can take the folder away, and then nobody finds it to put more in."""
    with suppress(OSError):
        os.rename(folder, folder+"-gone")
        shutil.rmtree(folder+"-gone", ignore_errors=True)


def sweep(ours):
    """Files whose process is dead."""
    for old in ours.iterdir():
        with suppress(OSError):
            owner = os.open(old, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(old, ignore_errors=True)
            finally:
                os.close(owner)
