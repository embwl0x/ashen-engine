"""Compare selected parts of a take and carry an approved AAC mix without decoding it."""
import ast
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tokenize

from publish import publish
from .schema import Problem
from .shared import said


def _run(tool, *args):
    try:
        done = subprocess.run([tool, "-v", "error", "-protocol_whitelist", "file", *args],
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        raise Problem("movie", f"Install FFmpeg with {tool} to check or carry an approved track") from None
    errors = done.stderr.decode(errors="replace").strip()
    if done.returncode or errors:
        raise Problem("movie", f"{tool} could not finish. {errors[-300:]}")
    return done.stdout


def _read(movie, *, audio=True):
    """Only accept unambiguous, constant-rate pictures. Compare rational times exactly."""
    file = Path(movie).expanduser().absolute()
    if not file.is_file():
        raise Problem("movie", f"There is no movie at {file}")
    fields = ("codec_type,codec_name,avg_frame_rate,start_pts,duration_ts,time_base,"
              "nb_frames,sample_rate,channels,extradata_hash")
    raw = _run("ffprobe", "-show_entries", "stream="+fields, "-show_data_hash", "sha256", "-of", "json", file)
    streams = json.loads(raw).get("streams", [])
    video = [s for s in streams if s["codec_type"] == "video"]
    tracks = [s for s in streams if s["codec_type"] == "audio"]
    if len(video) != 1 or (audio and len(tracks) > 1):
        raise Problem("movie", f"Use one video stream and at most one approved sound track in {file.name}")
    v = video[0]
    try:
        fps, frames = Fraction(v["avg_frame_rate"]), int(v["nb_frames"])
        step = 1/(fps*Fraction(v["time_base"]))
        if (int(v["start_pts"]) != 0 or fps <= 0 or frames <= 0 or step.denominator != 1
                or int(v["duration_ts"]) != step*frames):
            raise ValueError
        # Average rate can hide dropped or shifted frames. Allow decode reordering.
        data = _run("ffprobe", "-select_streams", "v:0", "-show_entries", "packet=pts,duration:packet_side_data=",
                    "-of", "csv=p=0", file)
        ticks = int(step)
        if frames > len(data):
            raise ValueError
        seen = bytearray(frames)
        for row in data.splitlines():
            if not row: continue
            pts, duration = map(int, row.split(b",")[:2])
            frame, remainder = divmod(pts, ticks)
            if remainder or duration != ticks or not 0 <= frame < frames or seen[frame]:
                raise ValueError
            seen[frame] = 1
        if not all(seen):
            raise ValueError
    except (ValueError, KeyError, ZeroDivisionError, OverflowError):
        raise Problem("movie", f"{file.name} needs a complete, evenly spaced video track starting at zero") from None
    timing = dict(fps=str(fps), frames=frames, seconds=float(frames/fps))
    if not audio or not tracks:
        return timing, None

    sound = tracks[0]
    if sound.get("codec_name") != "aac":
        raise Problem("movie", f"Use a movie with approved AAC sound. {file.name} has {sound.get('codec_name','unknown audio')}")
    try:
        rate = int(sound["sample_rate"])
        length = int(sound["duration_ts"])*Fraction(sound["time_base"])
        if (rate <= 0 or int(sound["start_pts"]) != 0 or abs(length-frames/fps)*rate > 1
                or not sound.get("extradata_hash")):
            raise ValueError
        count = int(sound["nb_frames"])
    except (ValueError, KeyError, ZeroDivisionError):
        raise Problem("movie", f"The AAC track in {file.name} must start at zero and match picture length within one sample") from None

    # The first AAC packet may precede zero. Include priming, padding, every
    # packet's encoded bytes and timing, and the decoder configuration.
    packets = _run("ffprobe", "-select_streams", "a:0", "-show_data_hash", "sha256", "-show_entries",
                   "packet=pts,duration,size,data_hash:packet_side_data=skip_samples,discard_padding",
                   "-of", "compact", file)
    if count <= 0 or packets.count(b"data_hash=SHA256:") != count:
        raise Problem("movie", f"Could not verify all AAC packets in {file.name}")
    mix = dict(rate=rate, channels=sound["channels"], packets=count, time_base=sound["time_base"],
               duration=sound["duration_ts"], config=sound["extradata_hash"], sha256=sha256(packets).hexdigest())
    return timing, mix


def carry(movie, reference, dest):
    """Write a fresh MP4 only once the approved packets and display timing agree."""
    movie, reference, dest = (Path(f).expanduser().absolute() for f in (movie, reference, dest))
    timing, mix = _read(reference)
    if mix is None:
        raise Problem("reference", "Choose a movie with an approved AAC track")
    if _read(movie, audio=False)[0] != timing:
        raise Problem("movie", "The new picture must have the same frame rate, frame count and duration as the approved movie")

    def write(staging):
        _run("ffmpeg", "-nostdin", "-n", "-i", movie, "-protocol_whitelist", "file", "-i", reference,
             "-map", "0:v:0", "-map", "1:a:0", "-map_chapters", "-1", "-c", "copy",
             "-movflags", "+faststart", staging)
        if _read(staging) != (timing, mix):
            raise Problem("movie", "Remuxing changed picture timing or the approved AAC track. No movie was published")

    publish(dest, write, kinds=(".mp4",))
    return dict(file=str(dest), reference=str(reference), timing=timing, audio=mix, verified=True)


def _sections(shot, names):
    """Fingerprint the definitions themselves, without loading or running the shot."""
    try:
        with tokenize.open(str(Path(shot).expanduser())) as source:
            tree = ast.parse(source.read())
    except (OSError, SyntaxError, ValueError) as exc:
        raise Problem("shot", f"Could not read the Python shot. {exc}") from None
    if names is None:
        return {"*": sha256(ast.dump(tree).encode()).hexdigest()}
    parts = {name: [] for name in names}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assigned = [node.name]
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            assigned = [t.id for t in targets if isinstance(t, ast.Name)]
        else:
            continue
        for name in assigned:
            if name in parts:
                parts[name].append(ast.dump(node))
    return {key: sha256("\n".join(value).encode()).hexdigest() for key,value in parts.items() if value}


LOOK = ("quality", "geometry", "lighting", "scale", "exposure", "gi_samples", "samples", "subframes",
        "aperture", "focus", "bloom", "detail", "output", "internal", "shutter", "codec", "format")


def _look(receipt):
    data = said(Path(receipt).expanduser())
    plan = data.get("plan") if isinstance(data, dict) else None
    if not isinstance(plan, dict) or not any(k in plan for k in LOOK):
        raise Problem("receipt", "Choose an Ashen receipt with picture settings in its plan")
    return {k: plan[k] for k in LOOK if k in plan}


def record(movie, *, shot=None, names=None, receipt=None):
    """A JSON approval record. A Python lock is direct and does not follow dependencies."""
    source = Path(movie)
    result = {"version": 1, "reference": str(source.expanduser().resolve())}
    if names is not None:
        if shot is None:
            raise Problem("shot", "Supply a Python shot for the names to preserve")
        if (not isinstance(names, (tuple,list)) or not names
                or not all(isinstance(k,str) and k.isidentifier() for k in names) or len(names) != len(set(names))):
            raise Problem("names", "Use distinct top-level Python names")
    if shot is not None:
        result["sections"] = _sections(shot, names)
        missing = [k for k in names or () if k not in result["sections"]]
        if missing:
            raise Problem("names", "No top-level definition or simple assignment for "+", ".join(missing))
    if receipt is not None:
        result["look"] = _look(receipt)
    result["timing"], result["audio"] = _read(movie)
    return result


def compare(movie, approved, *, shot=None, receipt=None):
    """Report differences and absent evidence separately. A missing input never passes."""
    if (not isinstance(approved, dict) or approved.get("version") != 1 or "audio" not in approved
            or not isinstance(approved.get("timing"), dict)):
        raise Problem("approved", "Supply an Ashen approval record")
    timing, mix = _read(movie)
    changed, missing = [], []
    if timing != approved["timing"]: changed.append("timing")
    if mix != approved["audio"]: changed.append("audio")
    for key, file in (("sections",shot), ("look",receipt)):
        if key not in approved: continue
        wanted = approved[key]
        if not isinstance(wanted, dict) or not wanted or not all(isinstance(k,str) for k in wanted):
            raise Problem("approved", f"Invalid approval field {key}")
        if file is None or not Path(file).expanduser().is_file():
            missing.append("shot" if key == "sections" else "receipt")
            continue
        current = _look(file) if key == "look" else _sections(file, None if "*" in wanted else wanted)
        for name in wanted:
            if name not in current: missing.append(f"{key}.{name}")
            elif current[name] != wanted[name]: changed.append(f"{key}.{name}")
    return dict(match=not changed and not missing, changed=changed, missing=missing)
