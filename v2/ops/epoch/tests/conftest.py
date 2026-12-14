import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

N = 4000
HEAD = "51f86a13" + "0" * 56
ANCHOR = 1797189900


def weights_for(seed: str) -> list[float]:
    return [1.0 + (i % 3) for i in range(N)]


def digest_for(seed: str) -> str:
    return hashlib.sha256(f"draw|{seed}".encode()).hexdigest()


def outcome(rate: float, n: int = N, offset: int = 0) -> str:
    return "".join("P" if (i + offset) % 100 < rate * 100 else "F" for i in range(n))


def write_tgz(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(record).encode()
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("./record.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))


class Runs:
    """Fake subprocess.run: prepare_cmd creates the seat; others return a fixed code."""

    def __init__(self, root: Path, codes=None):
        self.root, self.calls, self.codes = root, [], codes or {}

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        if argv[0] == "prep":
            uid, hotkey, batch, seat = argv[1:5]
            d = self.root / "seats" / seat
            d.mkdir(parents=True, exist_ok=True)
            (d / "job.template.json").write_text(json.dumps({"round_seed": "old", "king_bank_path": "x",
                                                             "decision": {"preset": "prod"}, "contract": {}}))
            (d / "seat.json").write_text(json.dumps({"seat": seat, "uid": int(uid), "hotkey": hotkey,
                                                     "batch_sha256": batch}))
        return SimpleNamespace(returncode=self.codes.get(argv[0], 0), stdout="", stderr="")


@pytest.fixture
def hooks_factory():
    from sn120_epoch.open_epoch import Hooks

    def make(root, seeds=("seedfresh2",), codes=None):
        seeds = list(seeds)
        runs = Runs(root, codes)
        hooks = Hooks(draw=lambda seed, cfg: (weights_for(seed), digest_for(seed)),
                      new_seed=lambda: seeds.pop(0), run=runs,
                      check=lambda *a, **k: {"ok": True, "checks": []}, now=lambda: "2026-12-14T17:00:00Z")
        return hooks, runs
    return make
