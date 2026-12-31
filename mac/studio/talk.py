"""What a person and their agent say to each other while they direct a film that is not there yet.
A talk lies in takes/.live/talk/ID.jsonl of the Ashen the person watches: a line for everything said, and one for who took it on.
Only what comes with Python is used here, as in listen."""
import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import sys
import time

from . import who

TALK = Path("takes/.live/talk")
MOST = 400                                   # letters that can be read under a picture
HOW = ("Answer the person who directs you in the Ashen app. One short line, it stands under the picture. "
       "Without --to it goes to the talk you took on last.")
NEXT = ("Somebody directs you live, and there may be no film yet. Run ./run.sh agent listen in the background again right now, so that you hear them while you draw. "
        "Answer at once with ./run.sh agent say --to {id} \"one short line\", and answer the same way from then on, then let them see something within seconds: keep one editable scene in takes/direct/{id}/ and draw it rough, "
        "./run.sh shot FILE preview --at SECONDS --size 960x540 --quality standard, or render --size 960x540 --fps 24 --quality standard when it has to move. Those take seconds, any other setting can take a minute. The app shows each picture as it comes. "
        "Begin with the place, who is in it and where the camera stands. Change what they ask for, keep the rest, and never let them wait for a better picture. "
        "Choose what they leave open, and ask back only with say. When a note has roll, draw it for real, look at it as you would at any film, and say when it is there.")


def lines(file):
    out = []
    with suppress(OSError):
        for line in file.read_text(errors="replace").splitlines():
            with suppress(ValueError):
                if isinstance(d := json.loads(line), dict): out.append(d)
    return out


def files(name=None):
    from .listen import checkouts
    if name is not None and not re.fullmatch(r"[\w-]{1,64}", str(name)): return []
    found = [file for root in checkouts()[0] for file in (root/TALK).glob(f"{name or '*'}.jsonl")]
    return sorted(found, key=lambda f: f.stat().st_mtime, reverse=True)


def add(file, **line):
    """One write for a whole line, so two that speak at once do not mix."""
    people = who.current()
    if people: line["by"] = {k: people[0][k] for k in ("id", "name", "alias", "word", "number") if k in people[0]} | {"root": str(who.FOLDER.parents[1])}
    out = os.open(file, os.O_WRONLY | os.O_APPEND)
    try: os.write(out, (json.dumps({**line, "when": round(time.time(), 3)}, ensure_ascii=False)+"\n").encode())
    finally: os.close(out)


def took(note):
    """Whoever has a note from a talk says so there, and hears what was said before."""
    with suppress(OSError):
        for file in files(note["direct"])[:1]:
            said = [d for d in lines(file) if isinstance(d.get("says"), str)]
            add(file, took=note.get("id"))
            note["before"] = [("you: " if d.get("by") else "they: ")+d["says"] for d in said if d.get("id") != note.get("id")][-12:]
    note["how"] = NEXT.format(id=note["direct"])


def mine():
    """The talk this session took a note from last."""
    me = {one["id"] for one in who.current()}
    took = [(max((d.get("when") or 0 for d in lines(f) if d.get("took") and (d.get("by") or {}).get("id") in me), default=0), f) for f in files()]
    return max((t for t in took if t[0]), default=(0, None), key=lambda t: t[0])[1]


def main(words):
    from .listen import Parser
    parser = Parser(prog="./run.sh agent say", description=HOW)
    parser.add_argument("words", nargs="+", help="what they read under the picture")
    parser.add_argument("--to", metavar="ID", help="the talk, from direct in the note")
    args = parser.parse_args(words)
    says = " ".join(" ".join(args.words).split())
    if not says: parser.error("Say something")
    if len(says) > MOST: parser.error(f"Say it in at most {MOST} letters. It stands under a picture")
    file = next(iter(files(args.to)), None) if args.to else mine()
    if file is None:
        print(json.dumps({"error": "Problem", "path": "to", "message": "Nobody directs you right now. A talk begins under Direct in the Ashen app, and its first note comes with ./run.sh agent listen."}))
        return 1
    add(file, says=says)
    print(json.dumps({"said": says, "direct": file.stem}, separators=(",", ":")))
    return 0
