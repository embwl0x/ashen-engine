"""Isolated entry point. Run python -I -B gpu [--device cuda:0] core doctor."""
import argparse
from functools import partial
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mac"))
import ready  # noqa: E402, F401  from here on Ashen's own code is kept ready to run


def borrow(name, path):
    """Load a module of the Linux engine in place of the Mac's of that name."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "linux" / path)
    sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


# Movies and sound go through FFmpeg here, as they do on any Linux machine, and titles use its fonts.
borrow("media", "lib/media.py")
if sys.platform != "darwin":
    borrow("studio.layout", "lib/studio/layout.py")
    borrow("studio.letters", "lib/studio/letters.py")


def main():
    parser = argparse.ArgumentParser(prog="python -I -B gpu", description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="cuda:N, or cpu for reference testing")
    parser.add_argument("command", choices=("core", "agent", "shot"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    from backend import Renderer
    renderer = partial(Renderer, device=args.device)
    if args.command == "core":
        from ashen_core.cli import main as core
        return core(args.args, renderer_type=renderer)

    try:
        borrow("linux_encode", "encode.py").ffmpeg()  # puts the one in ASHEN_FFMPEG or imageio-ffmpeg on PATH
    except (RuntimeError, OSError):
        pass
    from studio.agent import main as agent
    from studio.render import TAKES
    from studio_backend import WarpStudio
    TAKES.mkdir(exist_ok=True)
    return agent(args.args, script=args.command == "shot", launcher=parser.prog,
                 backend=WarpStudio(args.device))


if __name__ == "__main__":
    raise SystemExit(main())
