"""Authored contact frames shared by shot geometry, sound and movie review.

The timebase belongs to the author. A lower-rate draft keeps the same seconds.
A nearby transient is evidence to listen to, not proof of which object made it.
"""
from collections import Counter
from copy import deepcopy

import numpy as np

from .effects import SURFACES
from .orchestra import RATE
from .schema import Problem, XYZ, array, choice, number, record, validate


# Use the existing short surface sounds for hard contacts. Only footstep
# cues in Ashen's mixer accept the material field.
VOICES = {"plain": "impact", "metal": "tick", "glass": "chime", "crystal": "chime", "ice": "ice"}
EVENT = record(dict(name={"type": "string"}, frame=number(0, 3600*240, "integer"),
                    material=choice(*dict.fromkeys((*SURFACES, *VOICES))),
                    position=XYZ, strength=number(0, 3), pan=number(-1, 1)), "name", "frame")
TIMELINE = record(dict(fps=number(1, 240), events=array(EVENT, 0, 128)), "fps", "events")


class Timeline:
    """Give each event a unique name and a zero-based frame. Position is world XYZ in metres.

    Set pan explicitly for the intended camera. Use time(name) for placement
    and SOUNDTRACK = {"cues": EVENTS.cues()} for a shot with sound.
    """

    def __init__(self, fps, events):
        validate(dict(fps=fps, events=events), TIMELINE, "timeline")
        self.fps = fps
        rows = {}
        for i, event in enumerate(events):
            name = event["name"]
            if not name.strip() or len(name)>128 or not name.isprintable() or name in rows:
                raise Problem(f"timeline.events[{i}].name", "Give each event a unique printable name of 1 to 128 characters")
            if event["frame"] >= 3600*fps:
                raise Problem(f"timeline.events[{i}].frame", "Choose a frame before the one-hour sound limit")
            row = dict(material="plain", strength=1., pan=0.)
            row.update(event)
            if "position" in row:
                row["position"] = list(row["position"])
            rows[name] = row
        self._rows = dict(sorted(rows.items(), key=lambda item: item[1]["frame"]))

    @classmethod
    def from_dict(cls, obj):
        validate(obj, TIMELINE, "timeline")
        return cls(obj["fps"], obj["events"])

    @property
    def events(self):
        return deepcopy(list(self._rows.values()))

    def as_dict(self):
        return dict(fps=self.fps, events=self.events)

    def time(self, name):
        if name not in self._rows:
            raise Problem("timeline.events", f"No event named {name}")
        return self._rows[name]["frame"]/self.fps

    def check_duration(self, seconds):
        for name in self._rows:
            if self.time(name) >= seconds:
                raise Problem("timeline.events", f"Place {name} before the end of the shot at {seconds:g} seconds")

    def cues(self):
        """One deterministic attack per audible event. Strength is linear gain."""
        cues = []
        for name, row in self._rows.items():
            if not row["strength"]:
                continue
            material = row["material"]
            kind = VOICES.get(material, "footstep")
            cue = dict(at=self.time(name), kind=kind, gain=row["strength"], pan=row["pan"], attack=.001)
            if kind == "footstep":
                cue.update(material=material, duration=.18)
            elif kind == "impact":
                cue.update(duration=.48)
            cues.append(cue)
        return cues


# Millisecond bins. Search at most 90 ms on either side and never assign the
# same onset to neighbours. Very close contacts cannot be isolated reliably.
_RADIUS = 90
_HISTORY = 30
_STEP = RATE//1000


def _attack(samples, centre, left, right):
    """Locate a distinct attack of a short transient relative to its own bed."""
    lo, hi = max(0, centre-left), min(len(samples)//_STEP, centre+right)
    if hi <= lo or centre >= hi:
        return dict(status="unassessed", reason="outside audio")
    start = max(0, lo-_HISTORY)
    x = samples[start*_STEP:hi*_STEP]
    if not np.isfinite(x).all():
        return dict(status="unassessed", reason="invalid audio")
    # Analyse channels as energy, so out-of-phase effects do not cancel.
    # A difference emphasizes clacks while the full band retains low thuds.
    power = (x*x).reshape(-1, _STEP*2).mean(axis=1)
    if power[lo-start:].max() < 1.e-7:
        return dict(status="missing", reason="silent window")
    edge = np.diff(x, axis=0, prepend=x[:1])
    detail = (edge*edge).reshape(-1, _STEP*2).mean(axis=1)
    db = 10*np.log10(1.e-10 + power*.05 + detail)
    # Pad only for indexing. A short history at the start of the film
    # cannot be treated as thirty milliseconds of preceding silence.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(db, (_HISTORY, 0), mode="edge"), _HISTORY+1)
    rise = db - np.median(windows[:, :-2], axis=1)
    jump = db - windows[:, -5:-2].mean(axis=1)
    candidates = np.flatnonzero((rise >= 7) & (jump >= 4) & (db >= -55))
    candidates = candidates[candidates >= lo-start]
    if not len(candidates):
        return dict(status="unclear", reason="no distinct attack")
    # An onset may span several samples. Keep the sharpest millisecond of
    # each attack and avoid choosing between two comparable, distinct hits.
    weights = np.minimum(rise, 24) + .5*np.minimum(jump, 20) + .44*db
    best = int(candidates[weights[candidates].argmax()])
    rivals = candidates[np.abs(candidates-best) >= 24]
    if len(rivals) and weights[rivals].max() >= weights[best]-3:
        return dict(status="unclear", reason="competing attacks")
    # A small rise in a busy mix can be a background accent. Keep its
    # measured offset for listening, but don't call it an alignment or a miss.
    measured = dict(offset_ms=best+start-centre, rise_db=round(float(rise[best]), 1))
    if rise[best] < 10:
        measured.update(status="unclear", reason="weak contrast with surrounding audio")
    return measured


def _analyse(path, rows, tolerance):
    """Bound decoded memory even for scattered contacts in a long movie."""
    import media
    start, audio = 0, None
    results = []
    for at, left, right in rows:
        if min(left, right) < 7:
            results.append(dict(status="unclear", reason="overlapping contacts"))
            continue
        if audio is None or at+right > start + len(audio)//_STEP:
            start = max(0, at-left-_HISTORY)
            stop = min(start+30000, rows[-1][0]+_RADIUS+1)
            audio = media.sound(path, rate=RATE, start=start/1000, seconds=(stop-start)/1000)
        hit = _attack(audio, at-start, left, right)
        if "offset_ms" in hit and "status" not in hit:
            delta = hit["offset_ms"]
            hit["status"] = "early" if delta < -tolerance else "late" if delta > tolerance else "near"
        results.append(hit)
    return results


def review(movie, timeline, *, effects=None):
    """Compare declared contact times with attacks in the movie and optional aligned effects stem."""
    import media
    if not isinstance(timeline, Timeline):
        timeline = Timeline.from_dict(timeline)
    info = media.info(movie)
    tolerance = 1000/timeline.fps
    report = dict(fps=timeline.fps, movie_fps=info["fps"], tolerance_ms=round(tolerance, 3),
                  evidence="Transient timing against declared frames. Listen to confirm the source and balance.")
    result, audible = [], []
    for event in timeline.events:
        t = event["frame"]/timeline.fps
        row = dict(name=event["name"], frame=event["frame"], at=t)
        result.append(row)
        if not event["strength"]:
            row.update(status="unassessed", reason="muted event")
        elif t >= info["seconds"]:
            row.update(status="unassessed", reason="outside movie")
        elif not info["sound"]:
            row.update(status="unassessed", reason="movie has no sound")
        else:
            audible.append(row)
    if audible:
        times = [round(1000*e["at"]) for e in audible]
        windows = []
        for i, at in enumerate(times):
            left = min(_RADIUS, (at-times[i-1])//2) if i else _RADIUS
            right = min(_RADIUS, (times[i+1]-at+1)//2) if i+1 < len(times) else _RADIUS
            windows.append((at, left, right))
        for row, hit in zip(audible, _analyse(movie, windows, tolerance)):
            row.update(hit)
        if effects is not None:
            stem = media.info(effects)
            if not stem["sound"] or abs(stem["seconds"]-info["seconds"]) > 1/timeline.fps:
                raise Problem("effects", "Give an effects track aligned to the movie with the same duration")
            for row, hit in zip(audible, _analyse(effects, windows, tolerance)):
                row["effects"] = hit
                if hit["status"] == "near" and row["status"] in ("unclear", "missing", "early", "late"):
                    row.update(mix_status=row["status"], status="possibly_masked")
                elif row["status"] == "near" and hit["status"] in ("early", "late", "missing"):
                    # The downbeat of the score can appear to line up even
                    # though the isolated effect clearly does not.
                    row.update(mix_status="near", status="unclear", reason="effects disagree with mix")
    counts = dict(Counter(row["status"] for row in result))
    assessed = any(s != "unassessed" for s in counts)
    return dict(report, status="reviewed" if assessed else "unassessed", counts=counts, events=result)
