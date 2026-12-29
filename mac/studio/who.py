"""Who asked for a picture. Chat identifiers leave this process only as one-way addresses."""
from contextlib import contextmanager, suppress
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

FOLDER = Path(__file__).resolve().parents[2]/"takes/.live"
HERE = None


def digest(text):
    return sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def process(pid):
    """Parent, program and birth in microseconds. Never read command arguments."""
    import ctypes
    import struct
    info = struct.Struct("4xI8xI28x16s32s24xQQ")          # proc_bsdinfo, sys/proc_info.h
    buf = ctypes.create_string_buffer(info.size)
    if ctypes.CDLL(None).proc_pidinfo(pid, 3, 0, buf, info.size) != info.size: return None
    state, parent, short, name, sec, us = info.unpack(buf)
    if state == 5: return None                           # SZOMB
    return parent, (name.strip(b"\0") or short).partition(b"\0")[0].decode(errors="replace"), sec*1000000+us


def label(value):
    if isinstance(value, str) and re.fullmatch(r"[\w .()'-]{1,40}", value) and not re.search(r"[\w-]{24}|\d{8}", value):
        return value.strip()


def identity(client=None, name=None):
    ids, more, program = [], {}, ""
    if client is None:
        for key, word in (("CODEX_THREAD_ID", "Codex"), ("CLAUDE_CODE_SESSION_ID", "Claude")):
            if value := os.environ.get(key):
                ids.append(digest(key+"="+value))
                program = program or word
    if not ids:
        shells = {"sh", "run.sh"}
        with suppress(OSError):
            shells.update(Path(s).name for s in Path("/etc/shells").read_text().splitlines() if s.startswith("/"))
        pid = os.getpid() if client is not None else os.getppid()
        while pid > 1 and (p := process(pid)):
            parent, word, start = p
            if client is not None or word.lstrip("-") not in shells and not re.fullmatch(r"python[\d.]*", word, re.I):
                program = (label(client) or "MCP") if client is not None else label(word) or "Session"
                ids.append(digest(f"{pid}:{start}"))
                more = dict(pid=pid, began=start/1e6)
                break
            pid = parent
    if not ids: return None
    # Two chats in the same folder need names a person can tell apart.
    colors = "Amber Blue Bronze Coral Gold Green Grey Indigo Jade Lilac Red Rose Silver Sky Teal White".split()
    trees = "Ash Birch Cedar Elm Fir Hazel Holly Laurel Maple Oak Olive Palm Pine Plum Spruce Willow".split()
    a, b = (int(c, 16) for c in digest(" ".join(ids))[:2])
    alias = label(name) or label(os.getenv("ASHEN_AS"))
    return dict(ids=ids, name=alias or f"{program} · {colors[a]} {trees[b]}", **more)


def write(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_name(f".{os.urandom(8).hex()}.new")
    with new.open("x") as f: json.dump(data, f)
    os.replace(new, file)


def seen(*, client=None, name=None):
    """An ordinary command, a listener or the start of one MCP connection."""
    global HERE
    if sys.platform != "darwin" or os.getenv("ASHEN_NOTES") == "leave": return
    try:
        if HERE is None or client is not None or name:
            HERE = identity(client, name)
        if not HERE: return
        around = FOLDER/"around"
        write(around/digest(" ".join(HERE["ids"])), HERE)
        for file in (FOLDER/"listening").glob("*"):
            with suppress(OSError, ValueError, OverflowError):
                if file.name.isdecimal():
                    if not (p := process(int(file.name))) or p[2]/1e6 > file.stat().st_mtime+1: file.unlink(missing_ok=True)
                elif time.time()-file.stat().st_mtime > 600: file.unlink(missing_ok=True)
        for old in around.iterdir():
            with suppress(OSError):
                if time.time()-old.stat().st_mtime <= 600: continue
                with suppress(ValueError, KeyError, TypeError, OverflowError):
                    p = json.loads(old.read_text())
                    if (now := process(p["pid"])) and now[2]/1e6 == p["began"]: continue
                old.unlink(missing_ok=True)
    except Exception:                                    # a read-only folder must never stop the work
        pass


def current():
    if os.getenv("ASHEN_NOTES") == "leave": return None
    if HERE is None: seen()
    return HERE


@contextmanager
def listening(name):
    seen(name=name)
    file = FOLDER/"listening"/str(os.getpid())
    try:
        with suppress(OSError):
            if current(): write(file, HERE)
        yield
    finally:
        with suppress(OSError): file.unlink(missing_ok=True)
        seen()


def made(path):
    """One record per take, even if the same film is drawn many times."""
    try:
        if not path or not (who := current()): return
        folder = FOLDER/"made"
        key = digest(unicodedata.normalize("NFC", os.path.realpath(path)))
        write(folder/key, who)
        files = list(folder.iterdir())
        if len(files) > 600:
            for old in sorted(files, key=lambda f: f.stat().st_mtime)[:-550]:
                old.unlink(missing_ok=True)
    except Exception:
        pass
