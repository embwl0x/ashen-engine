"""Isolated entry point. Run python -I -B gpu [--device cuda:0] core doctor."""
import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mac"))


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

    from studio.agent import main as agent
    from studio.render import render, TAKES
    from video import stream
    TAKES.mkdir(exist_ok=True)
    return agent(args.args, script=args.command == "shot", launcher=parser.prog,
                 server_name="ashen-warp", render_fn=partial(render, renderer_type=renderer, writer=stream))


if __name__ == "__main__":
    raise SystemExit(main())
