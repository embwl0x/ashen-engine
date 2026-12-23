"""Render the Ashen Bridge flight on Apple Silicon.

Mac adaptation of Bridge 0.1.0rc6 by Nick (Copyright 2026 Nick, Apache-2.0).
"""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter
from frame_rates import BRIDGE_FPS

BASE = Path(__file__).resolve().parents[1]
CORE = BASE / "Ashen Core"
BRIDGE = BASE / "Ashen Bridge"
PACK = BRIDGE / "Bridge"
MANIFESTS = {
    CORE / "SOURCE.sha256": "509d57e097a1592ab73e073506407dfb40e8549590f1e5026e9066497c15fca3",
    BRIDGE / "KIT.sha256": "df760ef1e8ad9205cdfa35c04c81431127f096693dcaf3fa61e781a5f856d9c4",
}


def verify():
    def check(path, digest):
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Missing or linked file: {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed release file: {path}")

    for manifest, digest in MANIFESTS.items():
        check(manifest, digest)
        for line in manifest.read_text().splitlines():
            expected, name = line.split("  ", 1)
            check(manifest.parent / name, expected)
    pins = json.loads((PACK / "pins.json").read_text())
    for package, version in pins["runtime"].items():
        if package in ("pillow", "scipy", "numpy") and metadata.version(package) != version:
            raise RuntimeError(f"Expected {package} {version}")
    return pins


class RenderAudit:
    """Record actual resource reads and restrict file access during the draw."""
    def __init__(self, scene, out):
        self.out = out
        self.inputs = set(scene.paths.values())
        self.opened = set()
        self.denied = []
        self.active = True
        self.runtime = (Path(sys.prefix).resolve() / "lib", Path(sys.base_prefix).resolve() / "lib")
        sys.addaudithook(self.watch)

    def watch(self, event, args):
        if not self.active:
            return
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path == Path(os.devnull):
                return
            if (args[2] or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                if path == self.out or (path.parent == self.out and path.suffix == ".tmp"):
                    return
            elif path in self.inputs:
                self.opened.add(path)
                return
            elif path.suffix == ".pyc" and not path.exists():
                return
            elif any(path.is_relative_to(base) for base in self.runtime) and path.suffix.lower() not in (".png", ".tif", ".jpg", ".npy", ".npz", ".mov", ".mp4", ".bin", ".pickle"):
                return
            elif path.suffix == ".py" and path.parent == PACK / "reach":
                return
            event = f"Unexpected file: {path}"
        elif not (event.startswith("socket.") or event in (
                "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn")):
            return
        self.denied.append(event)
        raise PermissionError(event)


def settings_for(path):
    settings = json.loads(path.read_bytes())
    def vector(a, low, high):
        return (isinstance(a, list) and len(a) == 3
                and all(type(x) in (int,float) and low <= x <= high for x in a))
    if not (isinstance(settings, dict)
            and set(settings) == {"lower_metres","sun_xyz","stone_rgb","slate_blocks"}
            and type(settings["lower_metres"]) in (int,float) and 0 <= settings["lower_metres"] <= 3
            and vector(settings["sun_xyz"], -1, 1) and settings["sun_xyz"][2] > .05
            and vector(settings["stone_rgb"], 0, 2) and type(settings["slate_blocks"]) is bool):
        raise ValueError("Check the four Bridge scene controls in your settings JSON.")
    return settings


def main(argv):
    from compare import frame_plan
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("still","preview","photo","gate","crossing","full"))
    parser.add_argument("--fps", type=int, choices=BRIDGE_FPS, default=30,
                        help="Full-resolution output rate (draft preview is always 6 fps)")
    parser.add_argument("--format", choices=("mp4","webm","both","png"), default="mp4",
                        help="Movie format. Original PNGs are always kept.")
    parser.add_argument("--edit", type=Path, help="Bridge settings JSON, e.g. Lower.json or a prior settings.json")
    args = parser.parse_args(argv)
    if args.edit and args.mode == "gate":
        parser.error("The three reference frames use original settings only.")
    pins = verify()
    path = args.edit or PACK / "Original.json"
    if path == Path("Lower.json"):
        path = PACK / path
    settings = settings_for(path)
    draft = args.mode in ("still","preview")
    fps = 6 if draft else args.fps
    frames = frame_plan(args.mode, fps)
    size = (640,360) if draft else (1920,1080)
    sys.pycache_prefix = str(BASE / ".build/unused")
    from ashen_core.ordered_v1 import render
    from flight import Flight, FlightRenderer
    scene = Flight(settings, fps, draft)
    out = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{fps}fps-", dir=BASE / "takes"))
    paths = [out / f"F{k:03}.png" for k in frames]
    print(f"Take {out}", flush=True)
    start = perf_counter()
    audit = RenderAudit(scene, out)
    try:
        with FlightRenderer(size, 1 if draft else 8) as r:
            print(f"Metal · {r.device['name']} · {len(frames)} frames at {fps} fps", flush=True)
            trace = render(r, scene, zip(frames, paths))
    finally:
        audit.active = False
    if audit.denied or len(audit.inputs) != 9 or audit.inputs != audit.opened:
        raise RuntimeError(f"Incomplete resource audit: {audit.denied}, missing {audit.inputs-audit.opened}")
    elapsed = perf_counter() - start
    trace.update(mode=args.mode, fps=fps, scene=scene.report, kit=pins["kit"], backend="Metal",
                 manifest=pins["manifest"], pins_sha256=hashlib.sha256((PACK/"pins.json").read_bytes()).hexdigest(),
                 resources=sorted(scene.paths), denied=audit.denied, elapsed_s=elapsed,
                 gpu_frames_s=sum(entry["gpu_s"] for entry in trace["frames"]),
                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    (out / "receipt.json").write_text(json.dumps(trace, indent=2))
    print(f"Rendered in {elapsed:.2f}s including setup and PNGs · {trace['gpu_frames_s']:.2f}s on GPU for frames", flush=True)
    if args.mode in ("preview","full","crossing"):
        if args.format in ("mp4","both"):
            import encode
            start = perf_counter()
            print(encode.movie(out, paths, fps, size), flush=True)
            print(f"MP4 export took {perf_counter()-start:.2f}s", flush=True)
        if args.format in ("webm","both"):
            from watch import movie
            name = movie(out, [[p] for p in paths], fps, size)
            if not name:
                raise RuntimeError("WebM export failed. The PNGs are safe.")
            print(out / name)
    else:
        print(*paths, sep="\n")
