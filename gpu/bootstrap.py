"""Linux media and fonts for the launcher and its helpers."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def borrow(name, path):
    """Load a module of the Linux engine in place of the Mac's of that name."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "linux" / path)
    sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def install():
    borrow("media", "lib/media.py")
    if sys.platform != "darwin":
        borrow("studio.letters", "lib/studio/letters.py")
