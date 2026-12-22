"""Create a QuickTime-compatible MP4 from one completed Ashen Bridge take."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import tempfile

LIBRARY = Path(__file__).resolve().parents[1] / ".build" / "ashen.dylib"


def _plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def movie(directory: Path, ordered_paths: list[Path], fps: int, size: tuple[int, int]) -> Path:
    """Encode ordered PNGs via VideoToolbox and atomically publish a new MP4."""
    directory = Path(directory).resolve(strict=True)
    width, height = size
    if type(fps) is not int or fps not in (6, 30, 60) or not ordered_paths:
        raise ValueError("Expected a nonempty 6, 30, or 60 fps take.")
    if any(type(x) is not int or x <= 0 or x % 2 for x in size):
        raise ValueError("H.264 requires positive even frame dimensions.")
    destination = directory / f"Bridge-{fps}fps.mp4"
    if os.path.lexists(destination):
        raise FileExistsError(f"Keeping existing movie at {destination}.")
    paths = [Path(path).absolute() for path in ordered_paths]
    for path in paths:
        if path.parent.resolve() != directory or path.suffix != ".png" or not _plain(path):
            raise ValueError(f"Expected an unlinked PNG inside the take: {path}")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate frame paths in this take.")
    encoder = ct.CDLL(str(LIBRARY)).ashen_video_movie
    encoder.argtypes = [ct.c_char_p, ct.POINTER(ct.c_char_p), ct.c_int, ct.c_int,
                        ct.c_int, ct.c_int, ct.POINTER(ct.c_char), ct.c_size_t]
    encoder.restype = ct.c_int
    names = (ct.c_char_p * len(paths))(*(os.fsencode(p) for p in paths))
    error = ct.create_string_buffer(2048)
    with tempfile.TemporaryDirectory(prefix=".mp4-", dir=directory) as staging:
        temp = Path(staging) / destination.name
        if encoder(os.fsencode(temp), names, len(paths), fps, width, height, error, len(error)):
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        if not temp.stat().st_size:
            raise RuntimeError("The MP4 writer returned an empty file.")
        # Same filesystem. An existing movie, even one created during encoding,
        # must never be replaced. TemporaryDirectory removes the staging link.
        os.link(temp, destination)
    return destination


def from_take(directory: Path) -> Path:
    """Allow an interrupted encode to be retried without repeating the render."""
    directory = directory.resolve(strict=True)
    receipt = directory / "receipt.json"
    if not _plain(receipt) or os.path.lexists(directory / "Incomplete.html"):
        raise ValueError("Choose a complete take with an unlinked receipt.json.")
    data = json.loads(receipt.read_bytes())
    if data.get("denied") != [] or not data.get("resources"):
        raise ValueError("Missing or failed resource audit.")
    mode, fps = data["mode"], data["fps"]
    if mode == "full" and fps in (30, 60):
        indices = range(8 * fps)
    elif mode == "crossing" and fps in (30, 60):
        indices = range(122 * fps // 30, 182 * fps // 30)
    elif mode == "preview" and fps == 6:
        indices = range(0, 240, 5)
    else:
        raise ValueError("Use a full, crossing, or preview take.")
    frames = data["frames"]
    paths = [directory / f"F{k:03}.png" for k in indices]
    if len(frames) != len(paths) or set(directory.glob("F*.png")) != set(paths):
        raise ValueError("Unexpected, missing, or extra frames.")
    for entry, index, path in zip(frames, indices, paths):
        if (entry["frame"] != index or entry["png"] != path.name
                or len(entry["samples"]) != (1 if mode == "preview" else 8)):
            raise ValueError(f"Receipt does not match the frame plan at {path.name}.")
    return movie(directory, paths, fps, (640, 360) if mode == "preview" else (1920, 1080))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A completed Bridge take containing receipt.json")
    args = parser.parse_args()
    try:
        print(from_take(args.directory))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"MP4 export failed: {exc}\n")
