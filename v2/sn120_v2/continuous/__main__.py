"""Local-only run, sim, replay and status commands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ContinuousConfig
from .controller import Controller, parse_gpus, replay
from .isolation import assert_no_wallet
from .sim import load_inputs, simulate


def _write(value):
    print(json.dumps(value, sort_keys=True, indent=2))


def run(args):
    assert_no_wallet()
    from ..gpu.plan import BoxConfig
    from ..store import LocalStore
    from .live import LiveInputs, ProductionBackend
    config = ContinuousConfig.load(args.config)
    root = Path(args.state).resolve()
    production = Path(args.production_read_root).resolve()
    if production == root or root in production.parents:
        raise ValueError("local state must be separate from production reads")
    inputs = LiveInputs(LocalStore(production), LocalStore(root / "objects"), root).load(args.snapshot)
    backend = ProductionBackend(inputs, BoxConfig(root, args.image_digest), config.stream_seed)
    controller = Controller(root, config, parse_gpus(args.gpus), backend, inputs.task_source,
                            params=inputs.params, king_model="null", king_version=inputs.head.version_id)
    controller.queue(batch for _, _, batch in inputs.pending_batches())
    _write(controller.run(max_draws=args.max_draws, until_empty=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.continuous")
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run", help="local controller with read-only production inputs")
    live.add_argument("--config", required=True)
    live.add_argument("--state", required=True)
    live.add_argument("--production-read-root", required=True)
    live.add_argument("--snapshot", default="public/mining.json")
    live.add_argument("--image-digest", required=True)
    live.add_argument("--gpus", default="0-7")
    live.add_argument("--max-draws", type=int)
    sim = commands.add_parser("sim")
    sim.add_argument("--config", required=True)
    sim.add_argument("--inputs")
    sim.add_argument("--batches", type=int, default=12)
    sim.add_argument("--max-draws", type=int, default=8000)
    sim.add_argument("--seed", type=int, default=7)
    for name in ("replay", "status"):
        command = commands.add_parser(name)
        command.add_argument("state")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    if args.command == "sim":
        kwargs = load_inputs(args.inputs) if args.inputs else {}
        kwargs.setdefault("n_batches", args.batches)
        _write(simulate(ContinuousConfig.load(args.config), max_draws=args.max_draws, seed=args.seed, **kwargs))
    elif args.command == "replay":
        _write(replay(args.state))
    else:
        assert_no_wallet()
        path = Path(args.state) / "public_summary.json"
        if not path.is_file():
            raise FileNotFoundError("no completed local public summary")
        _write(json.loads(path.read_text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
