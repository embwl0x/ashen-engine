"""Open notes wait in takes/.live/said, addressed ones in takes/.live/for/ADDRESS.
An answer takes open notes from here, a listener from every checkout. Addressed notes follow the session.
A claimed note carries the number of that process until the answer is out. Should the process end before, the note waits again.
A command cannot know whether anybody reads what it prints. What it said lies in takes/.live/told/ADDRESS and is said again, until a listener takes it.
Only what comes with Python is used here, so that waiting costs next to nothing."""
import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import select
import signal
import stat
import sys
import time

from . import talk, who

ROOT = Path(__file__).resolve().parents[2]
SAID = Path("takes/.live/said")
DIRECT = SAID.parent/"direct"                   # what somebody who directs says to whoever is free. An Ashen that cannot answer does not look here
FIRST = 1                                    # seconds that a note is left to who works in the checkout it is about
TOLD = SAID.parent/"told"
AGAIN = 600                                  # seconds that answers go on repeating a note
HELD = []                                    # notes that this process has and has not given to anybody yet
SAYS = []                                    # those of them that are said in the answer of a command
WEEK = 7*86400                               # seconds that the pictures of a note stay after they were made
ENDS = {signal.SIGTERM, signal.SIGINT, *([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])}
HOW = ("When a person watches in the Ashen app, run ./run.sh agent listen in the background, while you work and after you are done. "
       "Notes about your pictures come to your session. Use --as NAME with the name the person knows you by. "
       "It gives their words, file, second and spot. Read on for what they pointed at and change for where it is written, or only_this for that one copy of a row. "
       "Where a note says that the scene did not answer in time, ask again with ./run.sh agent point TAKE X Y --at S. Do what they say first, then start it again.")


def checkouts():
    """This Ashen, the one it is a worktree of, and all other worktrees of that one, read from the files git keeps about them.
    With them the folders where git writes when another one comes."""
    git = ROOT/".git"
    try:
        link = Path(ROOT, git.read_text().removeprefix("gitdir:").strip())
        if link.parent.name == "worktrees":
            git = link.parent.parent
    except OSError:                          # a folder, or none in a downloaded Ashen
        pass
    all, books = [ROOT, git.parent], [git/"worktrees"] if git.is_dir() else []
    for book in git.glob("worktrees/*"):
        try:
            tree = Path(book, (book/"gitdir").read_text().strip()).parent
        except OSError:                      # git is still at it
            tree = None
        if tree and tree.is_dir():
            all.append(tree)
        elif book.is_dir():
            books.append(book)
    return list(dict.fromkeys(Path(os.path.abspath(p)) for p in all)), books


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def number(word):
    """The process a file is named after, or None."""
    return int(word) if word.isdecimal() and len(word) <= 10 and 1 < int(word) <= 2147483647 else None


def boxes(listening=False):
    """Where notes for this session lie. What somebody directs goes only to a session that is known, for the answer needs one."""
    people = who.current()
    if not listening and not who.reads(people):
        return [SAID]
    return [SAID, *(SAID.parent/"for"/one["id"] for one in people), *([DIRECT] if people else [])]


def mailboxes(roots):
    for root in roots:
        yield root/SAID
        if who.current():                        # there before the watch begins, or the first word wakes nobody
            with suppress(OSError): (root/DIRECT).mkdir(exist_ok=True)
            yield root/DIRECT
        folder = root/SAID.parent/"for"
        if not folder.is_dir():
            with suppress(OSError):
                if root == ROOT or b"takes/.live/for/" in (root/"mac/studio/listen.py").read_bytes():
                    folder.mkdir(parents=True, exist_ok=True)
            if not folder.is_dir(): continue
        for one in who.current(): yield folder/one["id"]


def waiting(folders=None):
    files = []
    if folders is None:
        said, *own = boxes()
        folders = [ROOT/said]
        if own:
            folders.extend(root/box for root in checkouts()[0] for box in own)
    for folder in folders:
        for file in folder.glob("*.[0-9]*"):
            if (pid := number(file.suffix[1:])) and (file not in HELD if pid == os.getpid() else not alive(pid)):      # a number is given out again
                back(file)
        files.extend(folder.glob("*.json"))
    return sorted(files, key=lambda f: f.name)


def back(mine):
    try:
        if not mine.with_suffix(".json").exists(): os.replace(mine, mine.with_suffix(".json"))
    except OSError:                          # somebody else put it back
        pass


def take(files):
    """The notes among these that nobody else got, each with the name it has now."""
    out = []
    for file in files:
        again = file.parent.parent.name == TOLD.name
        mine = file.with_suffix(f".{os.getpid()}")
        try:
            if mine.exists() or not stat.S_ISREG(file.lstat().st_mode): continue      # reading from a pipe could take for ever
            os.replace(file, mine)
            if again and any(one.stem == mine.stem for _, one in out):      # who had it ended between saying it and clearing it away
                mine.unlink(missing_ok=True)
                continue
        except OSError:
            continue
        try:
            note = json.loads(mine.read_text())
            if not isinstance(note, dict): raise ValueError
            note.pop("line", None)
            note.pop("recipient", None)
            if again: note["again"] = True
            out.append((note, mine))
            HELD.append(mine)
        except OSError:
            back(mine)
        except ValueError:
            with suppress(OSError): os.replace(mine, mine.with_suffix(".invalid"))
    return out


def understood(notes, seconds=1.8, *, local=False):
    """Only after a note arrives, ask in a process we can stop even in the middle of a Python shot. `seconds` is how long
    whoever reads the notes can wait. A whole city takes more than an answer to something else should."""
    if not notes:
        return []
    import subprocess
    notes = [note for note, *_ in notes]
    for note in notes:
        if "direct" in note: talk.took(note)
    code = f"import sys; sys.path[:] = {sys.path!r}; import ready; from studio.point import explain; explain(local={local!r})"
    try:
        with subprocess.Popen([sys.executable,"-I","-B","-X","thread_inherit_context=1","-c",code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, start_new_session=True) as child:
            try:
                out, _ = child.communicate(json.dumps(notes).encode(), timeout=seconds)
            except subprocess.TimeoutExpired as exc:
                os.killpg(child.pid, signal.SIGKILL)
                out = exc.output or b""
        for line in out.splitlines():
            i, result = json.loads(line)
            notes[i].pop("why", None)
            notes[i].update(result)
    except (OSError, ValueError):
        pass
    for note in notes:
        if "spot" in note and "on" not in note:
            note.update(on=[], why="The scene did not answer in time for the note")
    return notes


def tidy(folder):
    """Clear away the pictures of notes that were read, once they are a week old. One that nobody wrote a note to goes too."""
    try:
        files = list(folder.iterdir())
        waits = {f.name.partition(".")[0] for f in files if f.suffix not in (".jpg", ".new")}
        for file in files:
            if file.suffix == ".jpg" and re.match(r"\d*", file.name)[0] not in waits and time.time()-file.stat().st_mtime > WEEK: file.unlink(missing_ok=True)
    except OSError:
        pass


def told():
    """What answers already said to this session, with the seconds since then."""
    people = who.current()
    for root in checkouts()[0] if people else ():
        for one in people:
            for file in sorted((root/TOLD/one["id"]).glob("*.json")):
                with suppress(OSError, ValueError):
                    if not stat.S_ISREG(file.lstat().st_mode) or not isinstance(note := json.loads(file.read_text()), dict): continue
                    out = {k: note[k] for k in ("says", "file", "at", "spot", "seen", "direct", "roll") if k in note} | {"again": True}
                    if "direct" in out: out["how"] = talk.NEXT.format(id=out["direct"])
                    yield out, file, time.time()-file.stat().st_mtime


def heard(*, local=False):
    if os.environ.get("ASHEN_NOTES") == "leave": return []
    people = who.current()
    prints = who.reads(people) and not people[0].get("client")          # a connection's answer always reaches its agent
    new = take(waiting())
    fresh = {mine.stem for _, mine in new}
    before = [note for note, file, age in told() if age < AGAIN and file.stem not in fresh] if prints else []
    if prints: SAYS.extend(mine for _, mine in new)
    return understood(new, local=local)+before


def said_again(mine):
    """In one move, so that it never waits in two places."""
    live = mine.parent.parent if mine.parent.name in (SAID.name, DIRECT.name) else mine.parent.parent.parent
    for _ in range(3):                                                    # a sweep can clear the empty folder away meanwhile
        with suppress(OSError):
            box = live/TOLD.name/who.current()[0]["id"]
            box.mkdir(parents=True, exist_ok=True)
            os.utime(mine)
            os.replace(mine, box/(mine.stem+".json"))
            return True
    return False


def given():
    """The answer with the notes is out."""
    for mine in HELD:
        if mine in SAYS and not said_again(mine): back(mine)              # better twice than never
        else:
            with suppress(OSError): mine.unlink(missing_ok=True)
    for folder in {mine.parent for mine in HELD}: tidy(folder)
    HELD.clear()
    SAYS.clear()


def unsaid():
    """The answer went out without the notes, so they wait for the next."""
    for mine in HELD: back(mine)
    HELD.clear()
    SAYS.clear()


def near(path):
    while not path.is_dir():
        path = path.parent
    return path


class Watch:
    """Sleeps until something is put into one of these folders. One that is not there yet is awaited in the nearest that is."""
    def __init__(self, folders):
        self.queue, self.files = select.kqueue(), []
        there = {near(f) for f in folders}
        for folder in there:
            try:
                self.files.append(os.open(folder, os.O_EVTONLY))
            except OSError:
                continue
            self.queue.control([select.kevent(self.files[-1], select.KQ_FILTER_VNODE, select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                              select.KQ_NOTE_WRITE | select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME)], 0)
        self.moved = there != {near(f) for f in folders} or len(self.files) < len(there)

    def sleep(self, seconds):
        if not self.moved:
            self.queue.control([], 1, seconds)

    def close(self):
        self.queue.close()
        for file in self.files:
            os.close(file)


def wait(seconds=None):
    """The notes that are here or the first to come, or none when the time is over. What an answer said already comes too, for not every answer is read."""
    end = time.monotonic()+seconds if seconds is not None else None
    while True:
        all, books = checkouts()
        folders = [*mailboxes(all)]
        for root in all:
            if not (root/SAID.parent/"for").is_dir(): continue
            with suppress(OSError):                                       # there before the watch begins, or the first one to come would wake nobody
                (root/TOLD).mkdir(exist_ok=True)
                folders.extend(root/TOLD/one["id"] for one in who.current())
        watch = Watch(folders+books)      # before the look, so that nothing slips through
        try:
            if checkouts() != (all, books): continue                      # one came while the watch was set up
            left = None if end is None else max(0, end-time.monotonic())
            now, soon, due = time.time(), None, []
            if any(file for folder in folders for file in folder.glob("*.[0-9]*")): soon = 2      # whoever has it can end without a word
            for file in waiting(folders):
                try: age = now-file.stat().st_mtime
                except OSError: continue
                if file.parent == ROOT/SAID or file.parent.name != "said" or left == 0 or not 0 <= age < FIRST:
                    due.append(file)
                else:
                    soon = min(FIRST-age, FIRST if soon is None else soon)
            signal.pthread_sigmask(signal.SIG_BLOCK, ENDS)    # whoever ends this now gets the notes or leaves them to others
            if (got := take(due)) or left == 0:
                return got
            signal.pthread_sigmask(signal.SIG_UNBLOCK, ENDS)
            watch.sleep(min((s for s in (left, soon) if s is not None), default=None))
        finally:
            watch.close()


def send(text):
    """A note that could not be printed goes back for somebody else."""
    try:
        print(text, flush=True)
    except OSError:
        unsaid()
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
        return 1
    given()
    return 0


def hand(notes, **more):
    return send(json.dumps({"person_watching": understood(notes, 60, local=True), **more}, separators=(",", ":")))


class Parser(argparse.ArgumentParser):
    def error(self, message):
        print(json.dumps({"error": "Problem", "path": "arguments", "message": message}))
        raise SystemExit(1)


def main(words):
    parser = Parser(prog="./run.sh agent listen", description=HOW)
    parser.add_argument("--wait", type=float, help="seconds after which it ends when nobody says anything. Without it, it waits as long as it takes")
    parser.add_argument("--as", dest="name", help="a name the person will see")
    args = parser.parse_args(words)
    seconds = args.wait
    if seconds is not None and not 0 <= seconds <= 1e8:
        parser.error("Give wait in seconds, 0 or more")
    if sys.platform != "darwin":
        print(json.dumps({"error": "Problem", "path": "action", "message": "A person can point at a picture and say something only in the Ashen app on a Mac. There is nobody to listen to here."}))
        return 1
    for end in ENDS: signal.signal(end, lambda sig, _: sys.exit(128+sig))
    with who.listening(args.name): notes = wait(seconds)
    if any(note.get("again") for note, _ in notes):
        return hand(notes, next="The notes with again came with an earlier answer. Do what is still open, then run ./run.sh agent listen in the background again.")
    if notes:
        return hand(notes, next="Do what they say first. Then run ./run.sh agent listen in the background again to hear what they say next.")
    return hand([], waited=seconds, next="Nobody said anything in this time. Run it again to go on listening.")
