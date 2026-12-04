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


def _read_env_file(path):
    """KEY=VALUE lines. Values are never printed or logged."""
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def _production_store(args):
    from ..store import LocalStore
    from .isolation import ReadOnlyStore
    if args.production_r2_env:
        from ..r2 import R2Store
        env = _read_env_file(args.production_r2_env)
        store = R2Store(endpoint=env["R2_ENDPOINT"], bucket=env["R2_BUCKET"], access_key_id=env["R2_ACCESS_KEY_ID"],
                        secret_access_key=env["R2_SECRET_ACCESS_KEY"], prefix=env.get("R2_PREFIX", ""))
        return ReadOnlyStore(store)
    return ReadOnlyStore(LocalStore(Path(args.production_read_root).resolve()))


def _pin_params(params, image_digest, pin_local_install):
    """Refuse an unpinned install unless the operator asks for a local-only pin (REPLICATE.md, difference `install`)."""
    import dataclasses
    from ..gpu.plan import code_digest, install_digest
    if code_digest() != params.recipe.code_digest:
        raise SystemExit("code digest differs from the live recipe; refusing to run")
    actual = install_digest()
    if image_digest != actual:
        raise SystemExit("--image-digest must be this machine's install digest")
    if actual in params.recipe.image_digests:
        return params, False
    if not pin_local_install:
        raise SystemExit("this install digest is not in the live pinned set; pass --pin-local-install for a local test")
    recipe = dataclasses.replace(params.recipe, image_digests=tuple(params.recipe.image_digests) + (actual,))
    return dataclasses.replace(params, recipe=recipe), True


def run(args):
    assert_no_wallet()
    import datetime
    from ..gpu.plan import BoxConfig
    from ..journal import read_journal
    from ..store import LocalStore
    from .live import LiveInputs, ProductionBackend
    config = ContinuousConfig.load(args.config)
    root = Path(args.state).resolve()
    if args.production_read_root:
        production = Path(args.production_read_root).resolve()
        if production == root or root in production.parents:
            raise ValueError("local state must be separate from production reads")
    # Every (re)start is a new segment with its own journal and draw log; intake identities carry over.
    segments = root / "segments"
    segments.mkdir(parents=True, exist_ok=True)
    previous = sorted(path for path in segments.iterdir() if (path / "journal.jsonl").is_file())
    segment = segments / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    segment.mkdir()
    (root / "current").unlink(missing_ok=True)
    (root / "current").symlink_to(segment)
    inputs = LiveInputs(_production_store(args), LocalStore(root / "objects"), root).load(args.snapshot, irt_snapshot_id=args.irt_snapshot_id)
    inputs.params, local_pin = _pin_params(inputs.params, args.image_digest, args.pin_local_install)
    # One-hour rule: the train_cost (token-step) admission cap is replaced for continuous admission; every other rule stays.
    inputs.params, admission_override = config.admission_params(inputs.params)
    inputs.cont = config
    for path in previous:
        inputs.restore(read_journal(path / "journal.jsonl"))
    backend = ProductionBackend(inputs, BoxConfig(root, args.image_digest), config.stream_seed, cont_config=config)
    controller = Controller(segment, config, parse_gpus(args.gpus), backend, inputs.task_source,
                            params=inputs.params, king_model="null", king_version=inputs.head.version_id)
    controller.journal.append("cont_inputs", {"params_hash_live": inputs.snapshot["params_hash"], "local_install_pin": local_pin,
                                              "image_digest": args.image_digest, "head_version": inputs.head.version_id,
                                              "irt_snapshot_id": inputs.irt_snapshot_id, "irt_snapshot_id_live": inputs.snapshot["irt_snapshot_id"],
                                              "previous_segments": [path.name for path in previous],
                                              "admission_override": admission_override}, controller.clock())
    controller.refresh = inputs.refresh  # the first queue read happens on the intake thread
    controller.stop_file = root / "STOP"  # one operator stop file for every segment
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    try:
        _write(controller.run(max_draws=args.max_draws, until_empty=False, poll_s=config.poll_s))
    finally:
        controller._closing = True
        controller.close()  # stops local vLLM servers and training children


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.continuous")
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run", help="local controller with read-only production inputs")
    live.add_argument("--config", required=True)
    live.add_argument("--state", required=True)
    source = live.add_mutually_exclusive_group(required=True)
    source.add_argument("--production-read-root")
    source.add_argument("--production-r2-env", help="KEY=VALUE file with a read-only R2 token (never printed)")
    live.add_argument("--pin-local-install", action="store_true",
                      help="local test only: add this install digest to a local params copy")
    live.add_argument("--snapshot", default="public/mining.json")
    live.add_argument("--irt-snapshot-id", help="local test: fallback task table when the published one is not stored")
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
        path = Path(args.state) / "current" / "public_summary.json"
        if not path.is_file():
            path = Path(args.state) / "public_summary.json"
        if not path.is_file():
            raise FileNotFoundError("no completed local public summary")
        _write(json.loads(path.read_text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
