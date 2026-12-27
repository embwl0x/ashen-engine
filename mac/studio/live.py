"""What is being drawn right now, for anyone who wants to watch. While it runs, a render keeps
takes/.live/PID.json with how far it is and PID.STAMP.jpg with its newest frame. Both go when it ends.
One that was killed leaves its number behind, and the next render clears it away.
A picture that was only drawn to look at once stays a while in takes/.live/past, so that a person can
go back to it. What a person who watches says about a picture waits in takes/.live/said, see listen.py.

A Python shot is a program. Drawing one from a shell is asking for it. Whoever only looks at a film, such as the Mac app, runs
only what somebody asked for before: exactly these bytes at exactly this place. takes/.live/allowed has a line for each, the
SHA-256 of the bytes and the real path."""
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time

import numpy as np

FOLDER = Path(__file__).resolve().parents[2]/"takes"/".live"
EVERY, SHARE, LONG = .4, .02, 1920           # seconds between two looks, the part of the time they may take, and the longer side of the picture
PAST = 300                                   # pictures that stay
ALLOWED = FOLDER/"allowed"
ASKED = "ASHEN_ASKED"                        # set in the environment where only what somebody asked for before may run
RAN = {}                                     # what every Python shot of this process says, and the file it is in


class NotAsked(ValueError):
    """Python that nobody on this Mac has asked for. `files` are the ones that want a yes."""
    def __init__(self, files):
        self.files = [str(f) for f in files]
        names = ", ".join(Path(f).name for f in self.files)
        super().__init__(f"{names} {'has' if len(self.files) == 1 else 'have'} not run on this Mac since {'it' if len(self.files) == 1 else 'they'} came here or changed")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def sweep():
    """Clear away what a killed render left."""
    try:
        shutil.rmtree(FOLDER/"ran", ignore_errors=True)            # what an older Ashen noted here says too little
        for file in FOLDER.iterdir():
            pid = file.name.partition(".")[0]
            if pid.isdigit() and not alive(int(pid)):
                file.unlink(missing_ok=True)
    except OSError:
        pass


def remember(picture, name):
    """Put a picture with the ones a person can go back to, and let the oldest go."""
    past = FOLDER/"past"
    past.mkdir(parents=True, exist_ok=True)
    word = re.sub(r"[^\w. -]+", "", name or "")[:60]
    os.replace(picture, past/f"{time.time_ns()//1000000}-{word or 'look'}.jpg")
    for old in sorted(past.glob("*.jpg"))[:-PAST]:
        old.unlink(missing_ok=True)


def show(file, name=None):
    """Any picture an agent looks at, for the person who watches."""
    from PIL import Image
    file = Path(file).expanduser().resolve(strict=True)
    with Image.open(file) as image:
        image = image.convert("RGB")
    image.thumbnail((3840, 3840))
    FOLDER.mkdir(parents=True, exist_ok=True)
    fresh = FOLDER/f"{os.getpid()}.show"
    image.save(fresh, "JPEG", quality=92)
    remember(fresh, name or file.stem)


def opened(file):
    """What a file holds and where it really lies, both from opening it once."""
    with open(file, "rb") as f:
        text = f.read()
        if hasattr(fcntl, "F_GETPATH"): return text, os.fsdecode(fcntl.fcntl(f.fileno(), fcntl.F_GETPATH, bytes(1024)).partition(b"\0")[0])
        return text, os.readlink(f"/proc/self/fd/{f.fileno()}")


def line(text, path):
    """The line that allows these bytes at this place, or nothing for a path that would be two lines."""
    return b"" if "\n" in path else f"{sha256(text).hexdigest()} ".encode()+os.fsencode(path)


def allowed(text, path):
    try:
        return bool(one := line(text, path)) and one in ALLOWED.read_bytes().split(b"\n")
    except OSError:
        return False


def allow(text, path):
    """Somebody asked for this program."""
    try:
        if allowed(text, path) or not (one := line(text, path)): return
        FOLDER.mkdir(parents=True, exist_ok=True)
        with open(ALLOWED, "ab", buffering=0) as file: file.write(one+b"\n")
    except OSError:
        pass


def asked(file):
    """What a Python shot says, read once, if somebody asked for just that before."""
    text, path = opened(file)
    if not allowed(text, path): raise NotAsked([path])
    return text


def script(file):
    """What a Python shot says, read once, by whoever is about to run it. Asking for it allows it, but where people only look
    it has to be allowed already."""
    if os.environ.get(ASKED): text = asked(file)
    else: allow(*(read := opened(file))); text = read[0]
    RAN.setdefault(sha256(text).digest(), file)
    return text


@contextmanager
def looking():
    """In here, and in every process that starts in here, nothing runs that nobody asked for."""
    before = os.environ.get(ASKED)
    os.environ[ASKED] = "1"
    try: yield
    finally:
        if before is None: del os.environ[ASKED]


def shown(pixels):
    """A frame small enough to look at, from RGB or from the P010 of an HDR film."""
    from PIL import Image
    if pixels.dtype == np.uint16:
        high = pixels.shape[0]*2//3
        k = max(2, max(high, pixels.shape[1])//LONG//2*2)
        y = (pixels[:high:k, ::k]/64-64)/876
        c = (pixels[high::k//2].reshape(-1, pixels.shape[1]//2, 2)[:, ::k//2]/64-512)/896
        y, b, r = y[:len(c), :c.shape[1]], c[:len(y), :y.shape[1], 0], c[:len(y), :y.shape[1], 1]
        pq = np.clip(np.stack((y+1.4746*r, y-.16455*b-.57135*r, y+1.8814*b), -1), 0, 1)**(1/78.84375)
        light = (np.maximum(pq-.8359375, 0)/(18.8515625-18.6875*pq))**(1/.1593017578125)*10000/203
        light = np.maximum(light @ np.array([[1.6605, -.1246, -.0182], [-.5876, 1.1329, -.1006], [-.0728, -.0083, 1.1187]]), 0)
        pixels = (np.clip(light/(1+light/4), 0, 1)**(1/2.2)*255).astype(np.uint8)
    image = Image.fromarray(pixels)
    image = image.reduce(max(1, max(image.size)//LONG))
    image.thumbnail((LONG, LONG), Image.Resampling.BOX)
    return image


class Live:
    """`with Live(frames=240) as live` and draw with `live(draw)`. Nothing that goes wrong in here reaches the render.
    One inside another, such as the preview a sculptor draws, shows its frames under the name of the whole."""
    now = None
    lock = threading.RLock()                         # one inside another, and the next one, write the same files

    def __init__(self, keep=False, **about):
        self.keep = keep                             # nobody else keeps this picture
        self.about = dict(pid=os.getpid(), began=round(time.time(), 3), frame=0, **{k: v for k, v in about.items() if v is not None})
        self.file, self.newest, self.first, self.next = FOLDER/f"{os.getpid()}.json", None, None, 0
        self.picture = None
        self.wake, self.over, self.gone, self.thread = threading.Event(), False, False, None

    def __enter__(self):
        self.outer, Live.now = Live.now, self
        if self.outer:
            self.about.update({k: self.outer.about[k] for k in ("doing", "name") if k in self.outer.about})
        try:
            (FOLDER/"said").mkdir(parents=True, exist_ok=True)      # who listens watches this one, and not every picture that passes
            sweep()
            self.write()
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        except Exception:
            self.thread = None
        return self

    def __exit__(self, *problem):
        self.over = True
        self.wake.set()
        if self.thread:
            self.thread.join(2)
        with Live.lock:                              # a picture that takes longer than that comes too late
            self.gone = True
            Live.now = self.outer
            try:
                if self.keep and not problem[0] and self.picture:
                    remember(self.picture, self.about.get("name"))
            except OSError:
                pass
            for file in (self.picture, self.file):
                if file is None: continue
                try:
                    if self.outer and file == self.file:
                        self.outer.write()
                    else:
                        file.unlink(missing_ok=True)
                except OSError:
                    pass

    def __call__(self, draw):
        """The same frames, noticed as they pass."""
        def start(t):
            frame = draw(t)
            def pixels():
                out = frame()
                self.notice(out)
                return out
            return pixels
        return start

    def notice(self, pixels):
        now = time.time()
        self.about["frame"] += 1
        if self.first is None:
            self.first = now
        elif (gone := self.about["frame"]-1) and "frames" in self.about:
            self.about["left"] = round((now-self.first)/gone*(self.about["frames"]-gone-1), 1)
        if self.thread and now >= self.next and not self.wake.is_set():
            self.newest = self.about["frame"]-1, pixels
            self.wake.set()

    def say(self, **more):
        """Something other than a frame happened, such as the sound."""
        self.about.update(more)
        self.newest = None
        self.wake.set()

    def run(self):
        while True:
            self.wake.wait()
            self.next = float("inf")                 # no other frame until this one is done
            self.wake.clear()                        # before anything is read, so that what comes meanwhile wakes it again
            start = time.time()
            index, pixels = self.newest or (None, None)
            self.newest = None
            if self.over and (pixels is None or not self.keep):
                return
            try:
                if pixels is not None:
                    fresh = self.file.with_suffix(f".{id(self)}.new")
                    shown(pixels).save(fresh, "JPEG", quality=82)
                with Live.lock:
                    if self.gone:
                        if pixels is not None:
                            fresh.unlink()
                        return
                    previous = self.picture
                    if pixels is not None:
                        # A decoder reading an older report can never open a newer frame under the same name.
                        stamp = time.time_ns()
                        picture = self.file.with_suffix(f".{stamp}.jpg")
                        os.replace(fresh, picture)
                        self.picture = picture
                        self.about.update(picture=stamp, index=index)
                    self.write()
                    if previous and previous != self.picture:
                        previous.unlink(missing_ok=True)
            except Exception:
                pass
            if self.over:
                return
            pixels = None
            self.next = start+max(EVERY, (time.time()-start)/SHARE)

    def write(self):
        with Live.lock:
            fresh = self.file.with_suffix(".json.new")
            fresh.write_text(json.dumps(self.about))
            os.replace(fresh, self.file)
