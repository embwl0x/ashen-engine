"""Local film authoring commands and the data-only review of a saved take."""
import json
from pathlib import Path
import re
import tempfile

from . import sound
from .events import Timeline, review
from .schema import Problem


def _read(path):
    from .agent import decode, LIMIT
    with Path(path).expanduser().open("rb") as file:
        return decode(file.read(LIMIT+1))


def _save(path, obj):
    with path.open("x") as file:
        json.dump(obj, file, indent=2, allow_nan=False)
        file.write("\n")
    return str(path)


def _folder(takes, prefix):
    if takes.is_symlink():
        raise Problem("takes", "Use a local, unlinked takes folder")
    takes.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(dir=takes, prefix=prefix+"-"))


def _movie(takes, value, local):
    if not local or re.fullmatch(sound.TAKE["pattern"], value):
        return sound.from_take(takes, value)
    return Path(value).expanduser().resolve(strict=True)


def save_events(result, timeline):
    """Write only into the fresh shot directory, never beside the source."""
    path = Path(result["file"]).with_suffix(".events.json")
    return _save(path, timeline.as_dict())


def picture_events(movie):
    sidecar = Path(movie).with_suffix(".events.json")
    if sidecar.is_file() and not sidecar.is_symlink():
        return Timeline.from_dict(_read(sidecar))


def check_events(movie, folder, events=None, stem=None, *, contacts=None):
    timing = Timeline.from_dict(_read(events)) if events is not None else picture_events(movie)
    if timing is None:
        if stem is not None:
            raise Problem("stem", "Give the matching event list with --events")
        return dict(status="unassessed", reason="No authored timeline supplied")
    result = review(movie, timing, effects=Path(stem).expanduser() if stem else None)
    result["timeline"] = _save(folder/"events.json", timing.as_dict())
    if contacts is not None:
        contacts.extend(result["events"])
    report = _save(folder/"event-review.json", result)
    others = [row for row in result["events"] if row["status"] != "near"]
    return {k:v for k,v in result.items() if k != "events"} | dict(report=report, inspect=others[:4])


def review_movie(takes, params, *, local):
    from .review import bundle
    movie = _movie(takes, params["movie"], local)
    reference = _movie(takes, params["reference"], local) if "reference" in params else None
    if ("shot" in params or "receipt" in params) and "against" not in params:
        raise Problem("against", "Choose an approval record to compare the shot or receipt")
    approval = None
    if "against" in params:
        from .approved import compare
        approval = compare(movie, _read(params["against"]), shot=params.get("shot"), receipt=params.get("receipt"))
    folder = _folder(takes, "review")
    contacts = []
    sync = check_events(movie, folder, params.get("events"), params.get("stem"), contacts=contacts)
    at = params.get("at")
    if isinstance(at, (int, float)):
        at = [at]
    views = bundle(movie, folder, at=at, reference=reference, crop=params.get("crop"), span=params.get("span"), contacts=contacts)
    answer = dict(movie=str(movie), event_sync=sync, look=views.get("comparison", views["sheet"]), **views)
    if approval is not None:
        answer["approval"] = approval
    answer["checks"] = dict(matched=reference is not None, detail="detail" in views, motion="motion" in views,
                            events=sync["status"], approval=approval is not None)
    answer["report"] = _save(folder/"review.json", answer)
    return answer


def approvals(argv, parser, launcher, takes):
    """Explicit local files only. No Python code in a referenced shot is run."""
    from . import approved
    action = argv[0]
    cli = parser(prog=f"{launcher} agent {action}", allow_abbrev=False)
    cli.add_argument("movie", help="Local movie or shot take ID")
    if action == "carry":
        cli.add_argument("--reference", required=True, help="Movie or take with the approved AAC track")
    else:
        cli.add_argument("--shot", type=Path, help="Python source for comparison without running it")
        cli.add_argument("--receipt", type=Path, help="Render receipt for picture settings")
        if action == "approve":
            cli.add_argument("--lock", help="Comma-separated Python names to lock instead of the entire shot")
        else:
            cli.add_argument("--against", required=True, help="Record made with agent approve")
    args = cli.parse_args(argv[1:])
    movie = _movie(takes, args.movie, True)
    if action == "check":
        return approved.compare(movie, _read(args.against), shot=args.shot, receipt=args.receipt)
    if action == "approve":
        names = [s.strip() for s in args.lock.split(",")] if args.lock is not None else None
        record = approved.record(movie, shot=args.shot, names=names, receipt=args.receipt)
        file = _save(_folder(takes, action)/"approved.json", record)
        return dict(file=file, timing=record["timing"], audio=bool(record["audio"]),
                    sections=list(record.get("sections", {})), look=list(record.get("look", {})))
    reference = _movie(takes, args.reference, True)
    folder = _folder(takes, action)
    events = picture_events(movie)
    out = approved.carry(movie, reference, folder/"scored.mp4")
    if events is not None:
        out["events"] = save_events(out, events)
    out["receipt"] = _save(folder/"receipt.json", dict(out, picture=str(movie)))
    return out


def boundaries(shot, timeline):
    """Build declared transitions in a trusted Python shot without drawing."""
    source = getattr(shot.build, "__globals__", {})
    edges = source.get("BOUNDARIES", {})
    end = shot.data["duration"]
    if not isinstance(edges, dict):
        raise Problem("BOUNDARIES", "Map part names to lists of transition times in seconds")
    moments = {}
    for name, times in edges.items():
        if (not isinstance(name, str) or not name or not isinstance(times, (list, tuple))
                or not all(type(t) in (int, float) and 0 <= t <= end for t in times)):
            raise Problem("BOUNDARIES", "Give named transitions with seconds inside the shot")
        for t in times:
            moments.setdefault(t, []).append(name)
    if isinstance(timeline, Timeline):
        for event in timeline.events:
            moments.setdefault(timeline.time(event["name"]), []).append(event["name"])
    if not 1 <= len(moments) <= 256:
        raise Problem("boundaries", "Declare 1 to 256 distinct times in BOUNDARIES or EVENTS")
    peak, when = 0, None
    for t, names in sorted(moments.items()):
        try:
            scene, _ = shot.frame(t)
        except Exception as exc:
            raise Problem("boundaries", f"At {t:.9g} s for {', '.join(names)}, {exc}") from exc
        volumes = len(getattr(scene, "_nature", {}).get("vols", ()))
        if volumes > peak:
            peak, when = volumes, t
    return dict(checked=len(moments), peak_volumes=peak, volume_limit=16, peak_at=when,
                scope="Built only declared transitions and contacts. No pictures drawn.")
