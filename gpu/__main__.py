"""Isolated entry point. Run python -I -B gpu [--device cuda:0] core doctor."""
import argparse
from functools import partial
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def main():
    parser = argparse.ArgumentParser(prog="python -I -B gpu", description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="cuda:N, or cpu for reference testing")
    parser.add_argument("command", choices=("core", "agent", "shot"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    words = [args.command, *args.args]
    update = load("studio.update", "mac/studio/update.py")
    engine = update.bootstrap(words, sys.orig_argv)
    sys.path.insert(0, str(ROOT / "mac"))
    import ready
    load("media", "linux/lib/media.py")
    if sys.platform != "darwin":
        load("studio.letters", "linux/lib/studio/letters.py")
    from backend import Renderer
    renderer = partial(Renderer, device=args.device)
    if args.command == "core":
        from ashen_core.cli import main as core
        return core(args.args, renderer_type=renderer)

    try:
        load("linux_encode", "linux/encode.py").ffmpeg()  # puts the one in ASHEN_FFMPEG or imageio-ffmpeg on PATH
    except (RuntimeError, OSError):
        pass
    from studio.agent import main as agent
    from studio.render import TAKES
    from studio_backend import WarpStudio
    TAKES.mkdir(exist_ok=True)
    if words == ["agent", "serve"]:
        engine.__exit__(None, None, None)  # Each request takes its own lock.
    return agent(args.args, script=args.command == "shot", launcher=parser.prog,
                 backend=WarpStudio(args.device))


if __name__ == "__main__":
    raise SystemExit(main())
