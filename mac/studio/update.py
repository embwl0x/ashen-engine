"""A newer Ashen. `./run.sh update` gets the newest release and exchanges what belongs to the engine. The Mac app uses the
same exchange. This file needs only Python itself, because it also runs while everything around it is being replaced.

.ashen-app   the version a release put here, which begins with its time
.ashen-files what that release put here, as `shasum` writes it. A file that differs from it was changed by somebody.
.ashen-next  a whole new engine on its way in. While it is there, every command first finishes the exchange.

The exchange holds to one law. Only what the list knows as Ashen's is ever replaced or removed. Everything else is
somebody's, and when it is in the way it goes to kept/ in one step. A step is a rename on the same disk and what is done is
no longer in .ashen-next, so it can be cut off anywhere and goes on from there. What cannot be done is undone.

Once a day at most, the answer of a render starts a look at the newest release in the background, and a later answer says
what it found. It sends nothing about the person or their work. `./run.sh update off` turns that off, here and in the app."""
from contextlib import contextmanager, nullcontext, suppress
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HOME = "https://github.com/embwl0x/ashen-engine"
FILES = os.environ.get("ASHEN_RELEASE") or HOME+"/releases/latest/download"          # another place to try a release from
NOTE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")/"ashen"/"update.json"
OFF = Path.home()/".config"/"ashen"/"updates-off"
APP, LIST, NEXT, NEW = ".ashen-app", ".ashen-files", ".ashen-next", ".ashen-new-"
MADE = (".python", ".venv-metal", ".build/ashen.dylib", ".build/compiler.key")     # what setup makes, and what the Mac app brings ready
FIRST = ("mac/studio/update.py", "run.sh")                   # they finish an exchange that was cut off
OURS = re.compile(r"(https?://([^/@]+@)?|(ssh://)?git@)github\.com[:/](embwl0x|nkieswetter)/ashen-engine(\.git)?/?", re.I)
DAY = 86400


class Stop(Exception):
    """Why nothing was changed, in words for the person."""


def read(file):
    try:
        found = json.loads(file.read_text())
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def git(folder, *words, **how):
    return subprocess.run(["git", "-C", str(folder), *words], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, **how)


def version(folder):
    try:
        return (folder/APP).read_text().strip()
    except OSError:
        return ""


def newer(newest):
    """Whether this folder lacks the release."""
    there = newest.get("version")
    if not isinstance(there, str):
        return False
    if here := version(ROOT):
        return here < there
    if not (ROOT/".git").exists():
        return False                                          # nobody can say how old this folder is
    try:
        return git(ROOT, "merge-base", "--is-ancestor", there.rpartition("-")[2], "HEAD", timeout=5).returncode != 0
    except (OSError, subprocess.SubprocessError):
        return False


def name(newest):
    return "Ashen "+str(newest.get("name") or newest["version"].partition("-")[0])


def fetch(what, to, *how, **more):
    return subprocess.run(["curl", "-fL", "-A", "Ashen", "--connect-timeout", "15", "--speed-limit", "1000", "--speed-time", "30", *how, "-o", str(to), f"{FILES}/{what}"], stdin=subprocess.DEVNULL, **more)


def look():
    """Read what the newest release says about itself, and keep it for the answers of the next day."""
    try:
        newest = json.loads(fetch("Ashen-Mac-App.json", "-", "-sS", "--max-time", "30", stdout=subprocess.PIPE).stdout)
    except ValueError:
        return None
    if isinstance(newest, dict) and isinstance(newest.get("version"), str):
        with suppress(OSError):                               # a full disk only means that it is asked again
            keep({"looked": time.time(), **newest})
        return newest


def keep(note):
    NOTE.parent.mkdir(parents=True, exist_ok=True)
    fresh = NOTE.with_suffix(f".{os.getpid()}")
    try:
        fresh.write_text(json.dumps(note))
        os.replace(fresh, NOTE)
    except OSError:
        fresh.unlink(missing_ok=True)
        raise


def notice():
    """One line for an agent when a newer Ashen is out, or None. It never waits for the network and never fails."""
    try:
        if OFF.exists():
            return None
        note = read(NOTE)
        if not 0 <= time.time()-note.get("looked", 0) < DAY:
            keep({**note, "looked": time.time()})             # first, so that a computer without internet tries once a day too
            subprocess.Popen([sys.executable, "-I", "-B", __file__, "--look"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        return f"{name(note)} is out: ./run.sh update" if newer(note) else None
    except Exception:
        return None


# Who works with the engine. The system lets go of these locks when a process ends, however it ends.

def lock(folder, name, shared=False, told=None):
    """An open lock file, and whether somebody else had it first."""
    import fcntl
    (folder/".build").mkdir(exist_ok=True)
    file, how = open(folder/".build"/name, "ab+"), fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    try:
        fcntl.flock(file, how | fcntl.LOCK_NB)
        return file, False
    except BlockingIOError:
        if told:
            print(told, file=sys.stderr, flush=True)
        fcntl.flock(file, how)
        return file, True


def use(words=None):
    """Hold on to the engine here until this is closed, so that nobody exchanges it meanwhile. A command that had to wait for
    an exchange starts again with the new engine."""
    try:
        file, waited = lock(ROOT, "engine.lock", shared=True)
    except (ImportError, OSError):                            # Windows, or a folder nobody can write to and so nobody updates
        return nullcontext()
    if waited and words is not None:
        os.execv(ROOT/"run.sh", ["run.sh", *words])
    return file


@contextmanager
def updating(folder, fresh=None):
    """One update of a folder at a time. It begins with what an earlier one left."""
    with lock(folder, "update.lock", told="Another update is at work in this folder. Waiting for it…")[0]:
        for old in folder.glob(".ashen-*"):                   # the app unpacks before it is here, so its folders get an hour
            if old != fresh and old.is_dir() and (old.name.startswith(NEW) or re.fullmatch(r"\.ashen-[0-9A-F]{8}", old.name) and time.time()-old.stat().st_mtime > 3600):
                shutil.rmtree(old, ignore_errors=True)
        yield finish(folder)


# Exchanging the engine.

def listed(folder):
    return {path: digest for digest, path in (line.split("  ", 1) for line in (folder/LIST).read_text().splitlines())}


def digest(file):
    if file.is_symlink() or not file.is_file():
        return None
    return hashlib.sha256(file.read_bytes()).hexdigest()


def whole(fresh):
    """A package holds what its list says, or it is not used."""
    with suppress(OSError, ValueError):
        new = listed(fresh)
        if version(fresh) and all(path in new for path in FIRST) and all(digest(fresh/path) == has for path, has in new.items()):
            return
    raise Stop("The new engine is damaged")


def put(fresh, folder):
    """Put a new engine where an older one is, with or without a list. Takes, own files and everything Ashen did not bring stay
    where they are. A file of Ashen that somebody changed stays as it is while the new release has the same one. Otherwise the
    new one takes its place and the changed one goes to kept/. For a `whole` engine and whoever has `updating`."""
    os.sync()                                                 # the new engine is on the disk before anything makes room for it
    with lock(folder, "engine.lock", told="Something is being drawn. The new engine goes in when that is done…")[0]:
        os.rename(fresh, folder/NEXT)
        return exchange(folder)


def finish(folder):
    if not (folder/NEXT).exists():
        return {"kept": [], "in": None, "changed": []}
    with lock(folder, "engine.lock", told="Something is being drawn. The new engine goes in when that is done…")[0]:
        return exchange(folder)


def same(one, other):
    """Two names of one file, which is how a step looks that was cut off in the middle."""
    return os.path.lexists(other) and os.path.samestat(os.lstat(one), os.lstat(other))


def exchange(folder):
    fresh = folder/NEXT
    was = fresh/".ashen-was"                                  # only what is Ashen's, so it can go with the rest
    resumed = was.exists()
    new = listed(fresh) if (fresh/LIST).exists() else {}      # the list goes in when all that is on it has
    old = {}
    with suppress(OSError, ValueError):
        old = listed(folder)
    where = folder/"kept"/(version(folder) or "before")
    kept, stay, undo = [], [], []

    def make(at):
        if not at.is_dir():
            make(at.parent)
            at.mkdir()
            undo.append(lambda: empty(at))

    def empty(at):
        with suppress(OSError):                               # only when nothing is left in it
            at.rmdir()
            return True

    def back(to, there):
        if os.path.lexists(to):
            os.unlink(to) if same(to, there) else os.replace(to, there)

    def away(there, to, last=False):
        make(to.parent)
        undo.append(lambda: back(to, there))
        try:
            if last or there.is_symlink() or there.is_dir():
                raise OSError
            os.link(there, to)                                # so that there is no moment without run.sh
        except OSError:
            os.rename(there, to)

    def spare(there, last=False):
        away(there, was/os.urandom(8).hex(), last)

    def save(path, last=False):
        there, to = folder/path, where/path
        while os.path.lexists(to) and not same(to, there):
            to = to.with_name(to.name+".older")
        away(there, to, last)
        kept.append(str(path))

    def come(path):
        there, coming = folder/path, fresh/path
        make(there.parent)
        undo.append(lambda: os.path.lexists(coming) or os.rename(there, coming))
        os.replace(coming, there)

    def linked(path):
        """The first folder on the way to a file that is a link or no folder. It is somebody's."""
        return next((at for at in reversed(Path(path).parents[:-1]) if (folder/at).is_symlink() or os.path.lexists(folder/at) and not (folder/at).is_dir()), None)

    def place(path):
        there = folder/path
        if not os.path.lexists(fresh/path):
            return                                            # it went in before the exchange was cut off
        if at := linked(path):
            save(at, last=True)
        if os.path.lexists(there):
            has = digest(there)
            if has == new[path]:
                return
            if has is not None and has == old.get(path):
                spare(there)
            elif old.get(path) == new[path]:
                stay.append(path)
                return
            else:
                save(path)
        come(path)

    try:
        was.mkdir(exist_ok=True)
        if new:
            for path in FIRST:
                place(path)
            gone = [path for path in old if path not in new and not linked(path) and digest(folder/path) == old[path]]
            for path in gone:                                 # the release has no such file any more
                spare(folder/path, last=True)
            if not old:                                       # nobody knows whose a file is, and one among the code can get in its way
                for code in ("mac", "linux"):
                    if (code+"/main.py") in new and not (folder/code).is_symlink():
                        for at, folders, files in os.walk(folder/code):
                            for path in (Path(at, f).relative_to(folder) for f in [*files, *(d for d in folders if Path(at, d).is_symlink())]):
                                if path.as_posix() not in new:
                                    save(path, last=True)
                                    gone.append(path)
            for at in sorted({at for path in gone for at in Path(path).parents[:-1]}, key=lambda at: -len(at.parts)):
                if empty(folder/at):
                    undo.append(lambda at=folder/at: at.mkdir(exist_ok=True))
            for path in new:
                place(path)
            for path in MADE:
                if os.path.lexists(fresh/path):
                    if os.path.lexists(folder/path):
                        spare(folder/path)
                    come(path)
        for path in (LIST, APP):                              # the version last. With it the exchange is done
            if os.path.lexists(fresh/path):
                if os.path.lexists(folder/path):
                    spare(folder/path)
                come(path)
    except BaseException:
        for step in reversed(undo):
            step()
        if not resumed:                                       # everything is as it was
            drop(fresh)
        raise
    drop(fresh)
    return {"kept": kept, "in": str(where) if kept else None, "changed": stay}


def drop(folder):
    """Half a new engine must never look like a whole one, so it gets another name first."""
    left = folder.with_name(NEW+os.urandom(4).hex())
    os.rename(folder, left)
    shutil.rmtree(left, ignore_errors=True)


def renew(fresh, folder):
    """The app, with an engine it carries, for any folder with an Ashen that is not in git."""
    fresh, folder = Path(fresh).resolve(), Path(folder).resolve()
    if (folder/".git").exists():
        raise Stop("This Ashen is a git checkout, which belongs to whoever works in it")
    if not (folder/"run.sh").is_file() or not (folder/"mac").is_dir():
        raise Stop("There is no Ashen in this folder")
    whole(fresh)
    with updating(folder, fresh) as done:
        if version(folder) < version(fresh):
            more = put(fresh, folder)
            done = {"kept": done["kept"]+more["kept"], "in": more["in"] or done["in"], "changed": more["changed"]}
        return done


def told(done):
    if done["kept"]:
        some = ", ".join(done["kept"][:3])+(f" and {len(done['kept'])-3} more" if len(done["kept"]) > 3 else "")
        print(f"You had changed {some}. The new release changed the same, so it is in place and yours is in {done['in']}.")
    if done["changed"]:
        print(f"What you changed in {', '.join(done['changed'][:3])}{' and more' if len(done['changed']) > 3 else ''} is still there.")


# The command.

def pull(folder, release):
    """A git checkout belongs to whoever works in it. It only moves forward to the release, and only when nothing is open."""
    folder = Path(folder).resolve()
    if not (folder/".git").exists():
        raise Stop("This folder is not a git checkout")

    def ask(*words, **how):
        done = git(folder, *words, **how)
        if done.returncode:
            said = done.stderr.strip().splitlines() or ["nothing"]
            at = next((k for k, line in enumerate(said) if line.startswith(("fatal:", "error:"))), -1)
            files = [line.strip() for line in said[at+1:] if line.startswith("\t")] if at >= 0 else []
            raise Stop("git could not do it and said: "+" ".join([re.sub("^(fatal|error): ", "", said[at]).rstrip("."), ", ".join(files[:4])]).strip())
        return done.stdout

    def has(one, other):
        return git(folder, "merge-base", "--is-ancestor", one, other).returncode == 0

    with updating(folder):
        if changed := [line[3:] for line in ask("status", "--porcelain", "--untracked-files=no").splitlines()]:
            raise Stop(f"There are changes in {', '.join(changed[:4])}{' and more' if len(changed) > 4 else ''} that are not committed")
        remote = git(folder, "config", f"branch.{git(folder, 'branch', '--show-current').stdout.strip()}.remote").stdout.strip() or "origin"
        if not OURS.fullmatch(git(folder, "config", f"remote.{remote}.url").stdout.strip()):
            raise Stop("This git checkout does not come from github.com/embwl0x/ashen-engine")
        commit = release.rpartition("-")[2]
        if not has(commit, "HEAD"):
            ask("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30", "fetch", "--no-tags", HOME, "main")
            if not has(commit, "FETCH_HEAD"):
                raise Stop("The release is not in the main branch on GitHub yet")
            if not has("HEAD", commit):
                raise Stop("This git checkout has commits of its own, so it cannot simply move forward")
            with lock(folder, "engine.lock", told="Something is being drawn. The new engine goes in when that is done…")[0]:
                # Its own hooks could start a render that waits for this one. And it is not cut off with whoever started it.
                ask("-c", "core.hooksPath=/dev/null", "merge", "--ff-only", "--no-overwrite-ignore", commit, start_new_session=True)
    return {"kept": [], "in": None, "changed": []}


def get(newest):
    """Fetch the release beside what is here and exchange the engine."""
    mac = sys.platform == "darwin"
    package = "Ashen-Mac-App.aar" if mac else "Ashen-Linux-Engine.tar.gz"
    with updating(ROOT) as done:
        if not newer(newest):                                 # somebody else was quicker
            return done
        sums = newest.get("sha256")
        if not isinstance(sums, dict) or not sums.get(package):
            raise Stop("The release has no engine for this computer yet")
        with tempfile.TemporaryDirectory(prefix=NEW, dir=ROOT, ignore_cleanup_errors=True) as work:
            work = Path(work)
            print(f"Getting {name(newest)}…", flush=True)
            if fetch(package, work/"package", "-#", "--retry", "2").returncode:
                raise Stop("The download did not come through"+room())
            with open(work/"package", "rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != sums[package]:
                    raise Stop("The download is not complete or not the release")
            if mac:                                           # with its own Python and the renderer already built
                steps = [["aa", "extract", "-i", work/"package", "-d", work/"app"], ["aa", "extract", "-i", work/"app"/"Ashen.app"/"Contents"/"Resources"/"Engine.aar", "-d", work/"ashen-engine"]]
            else:
                steps = [["tar", "-xzf", work/"package", "-C", work]]
            for step in steps:
                if "-d" in step:
                    step[-1].mkdir()
                if subprocess.run(step, stdin=subprocess.DEVNULL).returncode:
                    raise Stop("The download could not be opened"+room())
            fresh = work/"ashen-engine"
            if version(fresh) != newest["version"]:
                raise Stop("The download is another version than the release says")
            whole(fresh)
            return put(fresh, ROOT)


def room():
    free = shutil.disk_usage(ROOT).free//2**20
    return f". This disk has only {free} MB free" if free < 1000 else ""


def why(exc, folder):
    named = isinstance(exc, OSError) and exc.strerror and exc.filename
    return f"{exc.strerror}: {os.path.relpath(exc.filename, folder)}" if named else str(exc)


def main(words):
    if words[:1] == ["--look"]:
        look()
        return 0
    if words[:1] in (["--put"], ["--pull"]):                  # the app: --put ENGINE FOLDER, or --pull FOLDER for a git checkout
        try:
            print(json.dumps(renew(*words[1:3]) if words[0] == "--put" else pull(words[1], version(ROOT))))
            return 0
        except (Stop, OSError) as exc:
            print(json.dumps({"error": why(exc, words[-1])}))
            return 1
    if words == ["--finish"]:                                 # every command, when an exchange was cut off
        try:
            with updating(ROOT) as done:
                told(done)
            return 0
        except OSError as exc:
            print(f"An update of this folder was cut off and cannot be finished yet. {why(exc, ROOT)}. Put that right, then run the same command again.")
            return 1
    if words in (["off"], ["on"]):
        OFF.parent.mkdir(parents=True, exist_ok=True)
        OFF.touch() if words == ["off"] else OFF.unlink(missing_ok=True)
        print("Ashen no longer looks for a newer version by itself. ./run.sh update still does." if words == ["off"] else "Ashen looks for a newer version once a day.")
        return 0
    if words:
        print("Usage: ./run.sh update        Get the newest Ashen. Takes and your own files stay\n"
              "       ./run.sh update off    Do not look for a newer one once a day. on turns it back on")
        return words[0] not in ("-h", "--help", "help")
    checkout = (ROOT/".git").exists()
    if not checkout and not version(ROOT):
        print(f"This folder does not say which Ashen it is. Get the newest one as ONBOARDING.md says, from {HOME}/releases/latest. After that ./run.sh update works.")
        return 1
    if not shutil.which("curl"):
        print("Install curl first.")
        return 1
    try:
        with updating(ROOT) as done:                          # also clears away what a download that was cut off left
            told(done)
        newest = look()
        if not newest:
            print("Could not reach the newest release. Nothing was changed.")
            return 1
        if not newer(newest):
            print("This is the newest Ashen.")
            return 0
        told(pull(ROOT, newest["version"]) if checkout else get(newest))
    except (Stop, OSError) as exc:
        print(f"{why(exc, ROOT)}. "+("What is done so far is finished by the next command here." if (ROOT/NEXT).exists() else "Nothing was changed."))
        if checkout:
            print("Commit your work and extract the newest package over this folder. git then shows what is new." if version(ROOT) else f"To bring the release in yourself: git pull {HOME} main")
        return 1
    if not checkout and subprocess.run([str(ROOT/"run.sh"), "setup"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL).returncode:
        print("The new engine is in place, but setting it up did not finish. When what it says above is fixed, run ./run.sh setup.")
        return 1
    print(f"\n{name(newest)} is ready."+"".join(f"\n· {line}" for line in newest.get("news", []))+"\n\nIf your agent uses Ashen as MCP tools, restart it once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
