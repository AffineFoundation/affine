"""eligibility.py (AV epoch/eligibility.py): exit codes on a scratch root with a tiny king bank."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from sn120_epoch import state as st

ELIG = Path(__file__).resolve().parents[2] / "eligibility.py"
HEAD = "51f86a13" + "0" * 56
KING_TEXT = ("king completion " * 40).strip()  # > 200 chars


@pytest.fixture
def elig():
    import sys
    sys.path.insert(0, "/home/operator/sn120-liquid")
    pytest.importorskip("decontam", reason="needs AV decontam.py")
    spec = importlib.util.spec_from_file_location("eligibility", ELIG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def batch(hotkey, prompts, outputs):
    return json.dumps({"version": 1, "hotkey": hotkey, "stages": [{"groups": [
        {"prompt": p, "rollouts": [{"output": o, "reward": 1} for o in outputs]} for p in prompts]}]}).encode()


def setup(root, batches):
    (root / "kingbank" / "51f86a13-s4000-k8").mkdir(parents=True)
    bank = root / "kingbank" / "51f86a13-s4000-k8"
    (bank / "PUSHED").write_text("")
    (bank / "requests.jsonl").write_text("".join(json.dumps({"i": i, "s": 0, "body": {"messages": [
        {"role": "user", "content": f"bank task number {i} " + "alpha beta gamma delta epsilon zeta eta theta " * 3}]}}) + "\n" for i in range(30)))
    (bank / "out.jsonl").write_text(json.dumps({"i": 0, "s": 0, "text": KING_TEXT}) + "\n")
    cohort = []
    for pos, (name, hotkey, data) in enumerate(batches, 1):
        sha = hashlib.sha256(data).hexdigest()
        seat = f"{pos}-{hotkey[:8]}-{sha[:8]}-e0001"
        d = root / "seats" / seat
        d.mkdir(parents=True)
        (d / "batch.json").write_bytes(data)
        (d / "seat.json").write_text(json.dumps({"seat": seat, "batch_sha256": sha}))
        cohort.append({"queue_pos": pos, "seat": seat, "uid": pos, "hotkey": hotkey, "batch_sha256": sha, "status": "running"})
    state = st.new_state(1, head_version_id=HEAD, king={"uid": 1}, draw={"seed_commit": "c", "seed": None, "digest": "d", "n_tasks": 4000},
                         king_bank={"name": "51f86a13-s4000-k8", "ready": True}, config={}, now="2026-12-14T17:00:00Z")
    state["cohort"] = cohort
    st.save(root, state)
    (root / "disqualified_seats.json").write_text(json.dumps({"seats": {}}))
    return [c["seat"] for c in cohort]


def test_verdicts(tmp_path, elig):
    clean = batch("HOTKEYAAAAAA", ["a totally unrelated prompt about cooking"], ["short"])
    copier = batch("HOTKEYBBBBBB", ["unrelated prompt two"], [KING_TEXT] * 3)   # 3 exact king completions
    twin = clean.replace(b"HOTKEYAAAAAA", b"HOTKEYCCCCCC")                       # same batch, other hotkey
    seats = setup(tmp_path, [("clean", "HOTKEYAAAAAA", clean), ("copier", "HOTKEYBBBBBB", copier), ("twin", "HOTKEYCCCCCC", twin)])
    codes = {n: elig.check(tmp_path, 1, s)[0] for n, s in zip(("clean", "copier", "twin"), seats)}
    assert codes == {"clean": 0, "copier": 1, "twin": 1}
    code, rec = elig.check(tmp_path, 1, seats[2], duplicates="flag")
    assert code == 0 and rec["duplicate_of_earlier"] == 1
    code, rec = elig.check(tmp_path, 1, seats[1])
    assert "king completions" in rec["reason"] and "king_copies" in rec["counts"] and KING_TEXT not in json.dumps(rec)
    log = (tmp_path / "state" / "epochs" / "epoch-0001.eligibility.jsonl").read_text().splitlines()
    assert len(log) >= 5


def test_disqualified_and_pin_and_missing(tmp_path, elig):
    a = batch("HOTKEYAAAAAA", ["cooking prompt"], ["short"])
    b = batch("HOTKEYBBBBBB", ["gardening prompt"], ["short"])
    seats = setup(tmp_path, [("a", "HOTKEYAAAAAA", a), ("b", "HOTKEYBBBBBB", b)])
    (tmp_path / "disqualified_seats.json").write_text(json.dumps({"seats": {seats[0].rsplit("-e", 1)[0] + "-r1": {}}}))
    assert elig.check(tmp_path, 1, seats[0])[0] == 1
    # a later commit that rewrites the seat's batch is an error, not a verdict
    (tmp_path / "seats" / seats[1] / "batch.json").write_bytes(batch("HOTKEYBBBBBB", ["a newer commit"], ["x"]))
    code, rec = elig.check(tmp_path, 1, seats[1])
    assert code == 2 and "pin mismatch" in rec["reason"]
    assert elig.check(tmp_path, 1, "9-NOPE-e0001")[0] == 2
