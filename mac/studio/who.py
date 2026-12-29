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


def checkout():
    root = FOLDER.parents[1]
    return " · "+root.name if (root/".git").is_file() else ""


def identity(client=None):
    suffix = checkout()
    chats = {word: dict(id=digest(key+"="+value), name=word+suffix)
             for key, word in (("CODEX_THREAD_ID", "Codex"), ("CLAUDE_CODE_SESSION_ID", "Claude"))
             if client is None and (value := os.getenv(key))}
    if len(chats) == 1: return list(chats.values())
    pid = os.getpid() if client is not None else os.getppid()
    order = []
    with suppress(Exception):
        for _ in range(20):
            if pid <= 1 or not (p := process(pid)): break
            parent, word, start = p
            if chats:
                if word.title() in chats: order.append(word.title())
                if len(set(order)) == 2:
                    return [dict(chats[order[-1]], outer=True), chats[order[0]]]
            elif client is not None or not re.fullmatch(r"-?((ba|z|fi|da|k|tc|c)?sh|run.sh|python[\d.]*)", word, re.I):
                program = (label(client) or "MCP") if client is not None else label(word) or "Session"
                return [dict(id=digest(f"{pid}:{start}"), name=program+suffix, pid=pid, began=start/1e6, client=client is not None)]
            pid = parent
    return list(chats.values())


def write(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_name(f".{os.urandom(8).hex()}.new")
    try:
        with new.open("x") as f: json.dump(data, f)
        os.replace(new, file)
    finally:
        new.unlink(missing_ok=True)


def reads(people):
    return len(people) == 1 and (not people[0].get("pid") or bool(people[0].get("client")))


def number(name, address):
    """Keep the number with the name, even when only a waiting note still knows it."""
    import fcntl
    book = FOLDER/"numbers"/digest(name)
    book.parent.mkdir(parents=True, exist_ok=True)
    with book.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        n = 0
        for n, line in enumerate(f, 1):
            if line.strip() == address: return n
        f.write(address+"\n")
        return n+1


def seen(*, client=None, name=None, listen=False):
    global HERE
    HERE = []
    if sys.platform != "darwin" or os.getenv("ASHEN_NOTES") == "leave": return
    with suppress(Exception):
        HERE = identity(client)
        ordinary = reads(HERE)
        if not listen and not ordinary: return
        now = time.time()
        for one in HERE:
            # A name or a listener can change between two presence updates.
            named = FOLDER/"names"/one["id"]
            old = {}
            with suppress(OSError, ValueError):
                old = json.loads(named.read_text())
            changes = dict(last=now) if listen else {}
            if alias := label(name) or label(os.getenv("ASHEN_AS")):
                if alias != old.get("alias"): changes.update(alias=alias, named=now)
            alias = changes.get("alias") or label(old.get("alias"))
            word = alias+checkout() if alias else one["name"]
            if old.get("word") != word:
                changes.update(word=word, number=number(word, one["id"]))
            old.update(changes)
            if alias: one.update(alias=alias, named=old.get("named", 0))
            if old.get("last"): one["last"] = old["last"]
            one.update(word=word, number=old["number"])
            if changes: write(named, old)
            if ordinary:
                file = FOLDER/"around"/one["id"]
                if not file.exists(): write(file, one)
                elif now-file.stat().st_mtime >= 30: os.utime(file)


def current():
    if os.getenv("ASHEN_NOTES") == "leave": return []
    if HERE is None: seen()
    return HERE


@contextmanager
def listening(name):
    seen(name=name, listen=True)
    file = FOLDER/"listening"/str(os.getpid())
    try:
        with suppress(Exception):
            if HERE: write(file, dict(who=HERE))
        yield
    finally:
        with suppress(OSError): file.unlink(missing_ok=True)


def made(path):
    """The name may be used again by somebody else."""
    with suppress(Exception):
        if not path or not (who := current()): return
        path = os.path.realpath(path)
        key = digest(unicodedata.normalize("NFC", path))
        s = os.stat(path)
        write(FOLDER/"made"/key, dict(path=path, who=who, stamp=[s.st_size, s.st_mtime_ns, s.st_ino]))


def sweep():
    folder = FOLDER/"made"
    with suppress(OSError):
        last = folder/".swept"
        if last.exists() and time.time()-last.stat().st_mtime < 3600: return
        last.touch()
        for old in folder.iterdir():
            if old.name.startswith("."): continue
            with suppress(OSError, ValueError, KeyError, TypeError):
                source = json.loads(old.read_text())["path"]
                try: os.stat(source)
                except FileNotFoundError: old.unlink(missing_ok=True)
