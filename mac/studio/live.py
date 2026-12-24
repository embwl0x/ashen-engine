"""What is being drawn right now, for anyone who wants to watch. While it runs, a render keeps
takes/.live/PID.json with how far it is and PID.jpg with its newest frame. Both go when it ends.
One that was killed leaves its number behind, and the next render clears it away."""
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

FOLDER = Path(__file__).resolve().parents[2]/"takes"/".live"
EVERY, SHARE, LONG = .5, .01, 1280           # seconds between two looks, the part of the time they may take, and the longer side of the picture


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
        for file in FOLDER.iterdir():
            pid = file.name.partition(".")[0]
            if pid.isdigit() and not alive(int(pid)):
                file.unlink(missing_ok=True)
    except OSError:
        pass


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

    def __init__(self, **about):
        self.about = dict(pid=os.getpid(), began=round(time.time(), 3), frame=0, **{k: v for k, v in about.items() if v is not None})
        self.file, self.newest, self.first, self.next = FOLDER/f"{os.getpid()}.json", None, None, 0
        self.wake, self.over, self.thread = threading.Event(), False, None

    def __enter__(self):
        self.outer, Live.now = Live.now, self
        if self.outer:
            self.about.update({k: self.outer.about[k] for k in ("doing", "name") if k in self.outer.about})
        try:
            FOLDER.mkdir(parents=True, exist_ok=True)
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
        Live.now = self.outer
        for file in (self.file.with_suffix(".jpg"), self.file):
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
            self.newest = pixels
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
            if self.over:
                return
            start = time.time()
            pixels, self.newest = self.newest, None
            try:
                if pixels is not None:
                    fresh = self.file.with_suffix(".jpg.new")
                    shown(pixels).save(fresh, "JPEG", quality=82)
                    os.replace(fresh, self.file.with_suffix(".jpg"))
                self.write()
            except Exception:
                pass
            pixels = None
            self.next = start+max(EVERY, (time.time()-start)/SHARE)

    def write(self):
        fresh = self.file.with_suffix(".json.new")
        fresh.write_text(json.dumps(self.about))
        os.replace(fresh, self.file)
