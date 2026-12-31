"""Ray tracing on Linux: OpenGL draws what is seen, Vulkan follows the light from there.

SlangPy is optional and nothing here loads it until a shot asks for lighting=paths. The first such shot fetches the
version of linux/paths.lock into .build/, checked against its hashes. Without it, without Vulkan or on a card without
ray queries, `availability()` says why and the renderer draws as before.
"""
import ctypes.util
import importlib
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[4]
LOCK = ROOT / "linux" / "paths.lock"
_device = None


def folder():
    """Where the packages of this lock are kept: beside the other things Ashen builds for this folder."""
    return ROOT / ".build" / f"paths-{sha256(LOCK.read_bytes()).hexdigest()[:12]}-{platform.machine()}"


def installed():
    """Whether SlangPy is here already. Loads and fetches nothing."""
    return (folder() / "slangpy").is_dir() or importlib.util.find_spec("slangpy") is not None


def possible():
    """Whether this machine has a Vulkan loader to ask."""
    return sys.platform == "linux" and ctypes.util.find_library("vulkan") is not None


def _run(words):
    try:
        done = subprocess.run(words, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    except FileNotFoundError:
        raise RuntimeError("uv, which setup used, is not on PATH. See https://docs.astral.sh/uv/") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("the download of SlangPy did not finish within 15 minutes") from None
    if done.returncode:
        said = done.stderr.strip().splitlines() or ["nothing"]
        raise RuntimeError("SlangPy could not be downloaded. uv said: " + " ".join(said[-3:]))


def fetch():
    """Put SlangPy into folder() unless it is there, the way setup installs the locked packages."""
    import fcntl
    there = folder()
    if (there / "slangpy").is_dir():
        return there
    if not possible():
        raise RuntimeError("there is no Vulkan loader (libvulkan.so.1). Install it, on Debian or Ubuntu as libvulkan1")
    library, version = platform.libc_ver()
    if platform.machine() not in ("x86_64", "aarch64") or library != "glibc" \
            or tuple(map(int, version.split(".")[:2])) < (2, 34):
        raise RuntimeError("SlangPy needs x86_64 or ARM64 Linux with glibc 2.34 or newer")
    there.parent.mkdir(exist_ok=True)
    # Several renderers, such as the helpers of one film, may ask at once.
    with open(there.parent / "paths.wanted", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        if (there / "slangpy").is_dir():
            return there
        fresh = there.with_name(there.name + ".new")
        shutil.rmtree(fresh, ignore_errors=True)
        print("Ray tracing needs SlangPy. Getting it from pypi.org into " + there.parent.name + "/, about 90 MB to "
              "download and 286 MB on disk. It contains NVIDIA OptiX headers under NVIDIA's own license, which Ashen "
              "does not use.", file=sys.stderr, flush=True)
        words = ["uv", "tool", "run", "--from", "uv==0.14.0", "uv", "pip", "install", "--target", str(fresh),
                 "--python", sys.prefix, "--default-index", "https://pypi.org/simple", "--only-binary", ":all:",
                 "--require-hashes", "--no-deps", "-r", str(LOCK)]
        try:
            # What this computer already has is enough for a second folder, also without internet.
            try:
                _run([*words[:3], "--offline", *words[3:], "--offline"])
            except RuntimeError:
                shutil.rmtree(fresh, ignore_errors=True)
                _run(words)
            fresh.rename(there)         # whole or not at all
        finally:
            shutil.rmtree(fresh, ignore_errors=True)
    return there


def _slangpy():
    if importlib.util.find_spec("slangpy") is None:
        there = str(fetch())
        if there not in sys.path:
            sys.path.append(there)          # last, so the engine keeps its own NumPy
            importlib.invalidate_caches()
    try:
        return importlib.import_module("slangpy")
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"SlangPy does not load here ({exc})") from None


def device():
    """SlangPy and one Vulkan device for the process. Raises RuntimeError with the reason there is none."""
    global _device
    if _device is None:
        spy = _slangpy()
        try:
            made = spy.Device(type=spy.DeviceType.vulkan, enable_hot_reload=False, label="ashen-paths")
        except Exception as exc:
            raise RuntimeError(f"no Vulkan device for ray tracing: {exc}") from None
        missing = [name for name in ("acceleration_structure", "ray_query")
                   if not made.has_feature(getattr(spy.Feature, name))]
        if missing:
            name = made.info.adapter_name
            made.close()
            raise RuntimeError(f"{name} has no {', '.join(missing)}, so it cannot trace rays")
        _device = made
    return sys.modules["slangpy"], _device


def availability():
    """(True, device name) or (False, why not). Fetches SlangPy if it is not here."""
    try:
        _, made = device()
    except RuntimeError as exc:
        return False, str(exc)
    return True, made.info.adapter_name
