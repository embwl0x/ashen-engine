"""What several runs of Ashen may touch at once.

A file is written beside its place and then put there whole, so a run that is ended halfway ruins nothing that was there.
What is read, changed and written again belongs to one run at a time. The system lets go of it when that run ends, however
it ends, so nothing is ever left locked."""
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from .schema import Problem

NEW = ".new-"
_mine = threading.local()


@contextmanager
def whole(path):
    """A name beside `path` to write to. What stands there at the end takes the place of `path`."""
    path = Path(path)
    new = path.with_name(f"{NEW}{os.urandom(6).hex()}-{path.name}")
    for old in path.parent.glob(NEW+"*"):                        # left by a run that was ended while it wrote
        with suppress(OSError):
            if time.time()-old.stat().st_mtime > 3600:
                old.unlink()
    try:
        yield new
        os.replace(new, path)
    except BaseException:
        new.unlink(missing_ok=True)
        raise


def put(path, what, **how):
    """Write text, bytes or a picture whole."""
    with whole(path) as new:
        if isinstance(what, str):
            new.write_text(what)
        elif isinstance(what, bytes):
            new.write_bytes(what)
        else:
            what.save(new, **how)


def read(path):
    """JSON that Ashen can make again. What is missing or broken counts as empty."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def said(path):
    """JSON that somebody wrote."""
    try:
        return json.loads(Path(path).read_text())
    except ValueError as exc:
        raise Problem(Path(path).name, f"{path} is not whole JSON. {exc}. Put it right, or delete it to begin again") from None


def hold(file, what, patience=600):
    """Take a lock file and give it open. It is let go when it is closed, or when the last process that has it ends."""
    import fcntl
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    lock, began, told = open(file, "ab+", buffering=0), time.time(), False
    try:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waited = time.time()-began
            who = f"Another run of Ashen, process {read(file).get('pid', 'unknown')}, is working on {what}."
            if waited > patience:
                raise Problem(what, f"{who} Nothing was changed here after waiting {waited:.0f} s. Run this again in a moment")
            if waited > 1 and not told:
                told = True
                print(who+" Waiting for it to finish.", file=sys.stderr, flush=True)
            time.sleep(.05)
        with suppress(OSError):                                  # a full disk only loses the name of who has it
            lock.truncate(0)
            lock.write(json.dumps({"pid": os.getpid()}).encode())
        return lock
    except BaseException:
        lock.close()
        raise


def taken(file):
    """Whether somebody has a lock file now."""
    import fcntl
    try:
        with open(file, "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


@contextmanager
def alone(thing, patience=600):
    """One run at a time may work on a file or a folder. Within that run it can be asked for again."""
    thing = Path(thing)
    file = thing.with_name(f".{thing.name}.lock")
    if file in vars(_mine):
        yield
        return
    with hold(file, thing.name, patience):
        vars(_mine)[file] = True
        try:
            yield
        finally:
            del vars(_mine)[file]


def copied(source, to, last, *leave):
    """Copy a folder that comes with Ashen. The file that says the thing is here goes last, so half a copy does not count."""
    shutil.copytree(source, to, dirs_exist_ok=True, ignore=shutil.ignore_patterns(last, *leave, "__pycache__", ".*"))
    put(Path(to)/last, (Path(source)/last).read_bytes())


def trim(folder, room):
    """Drop what was used longest ago once a folder holds more than `room` bytes. The newest always stays."""
    size = 0
    for k, old in enumerate(sorted(Path(folder).iterdir(), key=lambda q: -q.stat().st_mtime)):
        size += sum(q.stat().st_size for q in old.iterdir()) if old.is_dir() else old.stat().st_size
        if size > room and k:
            if old.is_dir():
                shutil.rmtree(old, ignore_errors=True)
            else:
                old.unlink(missing_ok=True)
