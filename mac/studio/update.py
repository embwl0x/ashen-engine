"""A newer Ashen. `./run.sh update` gets the newest release and exchanges what belongs to the engine. The Mac app uses the
same exchange. This file needs only Python itself, because it also runs while everything around it is being replaced.

.ashen-app   the version a release put here, which begins with its time
.ashen-files what that release put here, as `shasum` writes it. A file that differs from it was changed by somebody.

Once a day at most, the answer of a render starts a look at the newest release in the background, and a later answer says
what it found. It sends nothing about the person or their work. `./run.sh update off` turns that off, here and in the app."""
import hashlib
import json
import os
from pathlib import Path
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
OWN = (".ashen-app", ".ashen-files")
WHOLE = (".python", ".venv-metal")
DAY = 86400


def read(file):
    try:
        found = json.loads(file.read_text())
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def git(*words, **how):
    return subprocess.run(["git", "-C", str(ROOT), *words], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, **how)


def checkout():
    return not (ROOT/OWN[0]).exists() and (ROOT/".git").exists()


def newer(newest):
    """Whether this folder lacks the release."""
    version = newest.get("version")
    if not isinstance(version, str):
        return False
    if not checkout():
        try:
            return (ROOT/OWN[0]).read_text().strip() < version
        except OSError:
            return False                                      # nobody can say how old this folder is
    try:
        return git("merge-base", "--is-ancestor", version.rpartition("-")[2], "HEAD", timeout=5).returncode != 0
    except (OSError, subprocess.SubprocessError):
        return False


def name(newest):
    return "Ashen "+str(newest.get("name") or newest["version"].partition("-")[0])


def fetch(what, to, *how):
    return subprocess.run(["curl", "-fL", "-A", "Ashen", "--connect-timeout", "15", "--speed-limit", "1000", "--speed-time", "30", *how, "-o", str(to), f"{FILES}/{what}"], stdin=subprocess.DEVNULL).returncode == 0


def look():
    """Read what the newest release says about itself, and keep it for the answers of the next day."""
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"newest.json"
        newest = read(file) if fetch("Ashen-Mac-App.json", file, "-sS", "--max-time", "30") else {}
    if isinstance(newest.get("version"), str):
        keep({"looked": time.time(), **newest})
        return newest


def keep(note):
    NOTE.parent.mkdir(parents=True, exist_ok=True)
    fresh = NOTE.with_suffix(f".{os.getpid()}")
    fresh.write_text(json.dumps(note))
    os.replace(fresh, NOTE)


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


# Exchanging the engine.

def listed(folder):
    try:
        return {path: digest for digest, path in (line.split("  ", 1) for line in (folder/OWN[1]).read_text().splitlines())}
    except (OSError, ValueError):
        return {}


def digest(file):
    if file.is_symlink() or not file.is_file():
        return None
    return hashlib.sha256(file.read_bytes()).hexdigest()


def put(fresh, folder):
    """Put a new engine where an older one is. Takes, own files and everything Ashen did not bring stay where they are. A file
    of Ashen that somebody changed stays as it is while the new release has the same one. Otherwise the new one takes its
    place and the changed one goes to kept/. All of it happens or none."""
    fresh, folder = Path(fresh).resolve(), Path(folder).resolve()
    old, new = listed(folder), listed(fresh)
    try:
        version = (folder/OWN[0]).read_text().strip()
    except OSError:
        version = "before"
    before = folder/".ashen-before"
    shutil.rmtree(before, ignore_errors=True)
    before.mkdir()
    moves, kept, stay = [], [], []

    def move(a, b):
        b.parent.mkdir(parents=True, exist_ok=True)
        os.rename(a, b)
        moves.append((a, b))

    def exchange(path):
        if os.path.lexists(folder/path):
            move(folder/path, before/path)
        move(fresh/path, folder/path)

    files = sorted(str((Path(at)/f).relative_to(fresh)) for at, folders, found in os.walk(fresh)
                   for f in found if Path(at).relative_to(fresh).parts[:1] not in [(w,) for w in WHOLE])
    try:
        for path in files:
            there = folder/path
            if path in OWN:
                continue
            if os.path.lexists(there) and path in new:
                has = digest(there)
                if has == new[path]:
                    continue
                if has != old.get(path):
                    if old.get(path) == new[path]:
                        stay.append(path)
                        continue
                    kept.append(path)
            exchange(path)
        for path in old.keys()-new.keys():                    # the release has no such file any more
            if digest(folder/path) == old[path]:
                move(folder/path, before/path)
        for path in WHOLE:
            if (fresh/path).exists():
                exchange(path)
        where = folder/"kept"/version
        for path in kept:
            to = where/path
            while os.path.lexists(to):
                to = to.with_name(to.name+".older")
            move(before/path, to)
        for path in reversed(OWN):                            # the version last, so an update that was cut off is offered again
            if (fresh/path).exists():
                exchange(path)
    except BaseException:
        for a, b in reversed(moves):
            os.rename(b, a)
        shutil.rmtree(before, ignore_errors=True)
        raise
    for path in old.keys()-new.keys():
        for parent in list(Path(path).parents)[:-1]:
            try:
                (folder/parent).rmdir()                       # only when nothing is left in it
            except OSError:
                break
    shutil.rmtree(before, ignore_errors=True)
    shutil.rmtree(fresh, ignore_errors=True)
    return {"kept": kept, "in": str(where) if kept else None, "changed": stay}


def told(done):
    if done["kept"]:
        some = ", ".join(done["kept"][:3])+(f" and {len(done['kept'])-3} more" if len(done["kept"]) > 3 else "")
        print(f"You had changed {some}. The new release changed the same, so it is in place and yours is in {done['in']}.")
    if done["changed"]:
        print(f"What you changed in {', '.join(done['changed'][:3])}{' and more' if len(done['changed']) > 3 else ''} is still there.")


# The command.

def busy():
    """Whether something is being drawn in this folder."""
    for file in [*(ROOT/"takes"/".live").glob("*.json"), *(ROOT/"takes"/"films").glob("*/pieces/now.json")]:
        pid = read(file).get("pid")
        try:
            if pid and not os.kill(int(pid), 0):
                return True
        except (OSError, ValueError):
            pass
    return False


def pull(newest):
    """A git checkout belongs to whoever works in it. It only moves forward, and only when nothing is open."""
    changed = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").stdout.splitlines()]
    branch = git("branch", "--show-current").stdout.strip()
    by_hand = f"git pull {HOME} main"
    if changed:
        print(f"This is a git checkout with changes in {', '.join(changed[:4])}{' and more' if len(changed) > 4 else ''}, so nothing was touched.\n"
              f"Commit them or set them aside, then run ./run.sh update again. To join the release with your work yourself: {by_hand}")
        return 1
    if git("rev-parse", "--abbrev-ref", "@{upstream}").returncode:
        print(f"This is a git checkout on {'the branch '+branch if branch else 'no branch'}, which follows no other, so nothing was touched.\nTo bring the release in: {by_hand}")
        return 1
    done = git("pull", "--ff-only")
    if done.returncode:
        print(f"git could not simply move this checkout forward, so nothing was changed. It said: {(done.stderr.strip().splitlines() or ['nothing'])[-1]}\n"
              f"To join the release with your work: {by_hand}")
        return 1
    if newer(newest):
        print(f"This checkout follows {git('rev-parse', '--abbrev-ref', '@{upstream}').stdout.strip()}, which does not have the release yet.\nTo bring it in: {by_hand}")
        return 1
    return 0


def get(newest):
    """Fetch the release beside what is here and exchange the engine."""
    mac = sys.platform == "darwin"
    package = "Ashen-Mac-App.aar" if mac else "Ashen-Linux-Engine.tar.gz"
    with tempfile.TemporaryDirectory(prefix=".ashen-new-", dir=ROOT) as work:
        work = Path(work)
        print(f"Getting {name(newest)}…", flush=True)
        if not fetch(package, work/"package", "-#", "--retry", "2"):
            print("The download did not come through, so nothing was changed. Try again later.")
            return 1
        whole = newest.get("sha256", {}).get(package)
        if whole and hashlib.sha256((work/"package").read_bytes()).hexdigest() != whole:
            print("The download is not complete or not the release, so nothing was changed. Try again later.")
            return 1
        if mac:                                               # with its own Python and the renderer already built
            steps = [["aa", "extract", "-i", work/"package", "-d", work/"app"], ["aa", "extract", "-i", work/"app"/"Ashen.app"/"Contents"/"Resources"/"Engine.aar", "-d", work/"ashen-engine"]]
        else:
            steps = [["tar", "-xzf", work/"package", "-C", work]]
        for step in steps:
            if "-d" in step:
                step[-1].mkdir()
            if subprocess.run(step, stdin=subprocess.DEVNULL).returncode:
                print("The download could not be opened, so nothing was changed. Try again later.")
                return 1
        fresh = work/"ashen-engine"
        if not (fresh/OWN[0]).exists() or (fresh/OWN[0]).read_text().strip() <= ((ROOT/OWN[0]).read_text().strip()):
            print("The release has no newer engine for this computer yet, so nothing was changed.")
            return 1
        if busy():
            print("Something is being drawn. The new engine goes in when that is done…", flush=True)
            while busy():
                time.sleep(1)
        try:
            done = put(fresh, ROOT)
        except OSError as exc:
            print(f"The new engine could not be put in place, so everything is as it was. {exc.strerror}: {exc.filename}")
            return 1
        told(done)
    if subprocess.run([str(ROOT/"run.sh"), "setup"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL).returncode:
        print("The new engine is in place, but setting it up did not finish. When what it says above is fixed, run ./run.sh setup.")
        return 1
    return 0


def main(words):
    if words[:1] == ["--look"]:
        look()
        return 0
    if words[:1] == ["--put"]:                                # the app, with an engine it carries
        try:
            print(json.dumps(put(*words[1:3])))
            return 0
        except Exception as exc:
            named = isinstance(exc, OSError) and exc.strerror and exc.filename
            print(json.dumps({"error": f"{exc.strerror}: {os.path.relpath(exc.filename, words[2])}" if named else str(exc)}))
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
    if not checkout() and not (ROOT/OWN[0]).exists():
        print(f"This folder does not say which Ashen it is. Get the newest one as ONBOARDING.md says, from {HOME}/releases/latest. After that ./run.sh update works.")
        return 1
    if not shutil.which("curl"):
        print("Install curl first.")
        return 1
    newest = look()
    if not newest:
        print("Could not reach the newest release. Nothing was changed.")
        return 1
    if not newer(newest):
        print("This is the newest Ashen.")
        return 0
    if wrong := (pull if checkout() else get)(newest):
        return wrong
    print(f"\n{name(newest)} is ready."+"".join(f"\n· {line}" for line in newest.get("news", []))+"\n\nIf your agent uses Ashen as MCP tools, restart it once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
