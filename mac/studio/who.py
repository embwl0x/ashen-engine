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


def identity(client=None):
    root = FOLDER.parents[1]
    suffix = " · "+root.name if (root/".git").is_file() else ""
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


def seen(*, client=None, name=None, listen=False):
    global HERE
    HERE = []
    if sys.platform != "darwin" or os.getenv("ASHEN_NOTES") == "leave": return
    with suppress(Exception):
        HERE = identity(client)
        now = time.time()
        for one in HERE:
            file = FOLDER/"around"/one["id"]
            with suppress(OSError):
                if not file.exists(): write(file, dict(one, born=now))
                elif now-file.stat().st_mtime >= 30: os.utime(file)
                one["born"] = file.stat().st_birthtime
            # A name or a listener can change between two presence updates.
            named = FOLDER/"names"/one["id"]
            old = {}
            with suppress(OSError, ValueError):
                old = json.loads(named.read_text())
            changes = dict(last=now) if listen else {}
            if alias := label(name) or label(os.getenv("ASHEN_AS")):
                if alias != old.get("alias"): changes.update(alias=alias, named=now)
            old.update(changes)
            if alias := label(old.get("alias")): one.update(alias=alias, named=old.get("named", 0))
            if old.get("last"): one["last"] = old["last"]
            if changes: write(named, old)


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
    """Keep the maker as long as the picture. Check a few others each time."""
    with suppress(Exception):
        if not path or not (who := current()): return
        import random
        folder = FOLDER/"made"
        path = os.path.realpath(path)
        key = digest(unicodedata.normalize("NFC", path))
        write(folder/key, dict(path=path, who=who))
        names = os.listdir(folder)
        for name in random.sample(names, min(6, len(names))):
            if name == key or name.startswith("."): continue
            old = folder/name
            with suppress(OSError, ValueError, KeyError):
                source = json.loads(old.read_text())["path"]
                try: os.stat(source)
                except FileNotFoundError: old.unlink(missing_ok=True)
