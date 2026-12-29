import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_king_batches as kb


def candidate(queue, name):
    data = json.dumps({"version": "affine-batch-v3", "hotkey": name + "x" * 12,
                       "train": {}, "groups": [{"prompt": name}]}).encode()
    sha = hashlib.sha256(data).hexdigest()
    c = {"hotkey": name + "x" * 12, "batch_sha256": sha, "job_dir": "/work/intake/" + name}
    c["model_id"] = f"cand_{c['hotkey'][:10]}_{sha[:10]}"
    (queue / name).mkdir(parents=True)
    (queue / name / "batch.json").write_bytes(data)
    return c, data


def test_publishes_only_promoted_winners_and_preserves_index(tmp_path, monkeypatch):
    public, queue = tmp_path / "public", tmp_path / "queue"
    (public / "kings").mkdir(parents=True)
    db = tmp_path / "db.sqlite"
    con = sqlite3.connect(db)
    con.execute("create table rounds(round_id text, status text, started_at int, report_json text)")
    con.commit()

    def add(n, promoted=True, status="completed", mode="live_folded", corrupt=False):
        rid = f"sync_{n:04d}"
        win, wb = candidate(queue, f"winner{n}")
        lose, _ = candidate(queue, f"loser{n}")
        vid = f"{n:064x}"
        report = {
            "intake": {"accepted": [lose, win]},
            "scoring": {"promoted": promoted, "winner": {"model_id": win["model_id"], "hotkey": win["hotkey"]}},
            "promotion": {"mode": mode, "new_head_version_id": vid, "winner_model_id": win["model_id"],
                          "winner_hotkey": win["hotkey"], "round_id": rid},
        }
        if corrupt:
            (queue / f"winner{n}" / "batch.json").write_bytes((queue / f"loser{n}" / "batch.json").read_bytes())
        con.execute("insert into rounds values (?,?,?,?)", (rid, status, n, json.dumps(report)))
        con.commit()
        return vid, wb

    v1, b1 = add(1)
    v2, _ = add(2, promoted=False)
    v3, _ = add(3, status="evaluating")
    v4, _ = add(4, mode="shadow_folded")
    v5, _ = add(5, corrupt=True)
    index = {"kings": [{"head_version_id": v, "links": "keep"} for v in (v1, v2, v3, v4, v5)]}
    (public / "kings" / "index.json").write_text(json.dumps(index))
    monkeypatch.setattr(kb.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout=b"", stderr=b""))
    args = SimpleNamespace(db=str(db), work="/work", pod_ssh="pod", queue=str(queue),
                           public=str(public), state=str(tmp_path / "state.json"),
                           lock=str(tmp_path / "lock"), refresh_kings=False, verbose=False)
    assert kb.run(args) == 1  # mismatched winning batch is rejected

    def files():
        return {p.relative_to(public).as_posix(): p.read_bytes() for p in public.glob("kings/*/batch.json")}

    assert files() == {f"kings/{v1}/batch.json": b1}
    rows = json.loads((public / "kings" / "index.json").read_text())["kings"]
    assert rows[0] == {"head_version_id": v1, "links": "keep",
                       "batch": f"https://affine.io/public/kings/{v1}/batch.json", "sync_round": "sync_0001"}
    assert all("batch" not in row for row in rows[1:])

    v6, b6 = add(6)
    index = json.loads((public / "kings" / "index.json").read_text())
    index["kings"].append({"head_version_id": v6})
    (public / "kings" / "index.json").write_text(json.dumps(index))
    kb.run(args)
    assert files() == {f"kings/{v1}/batch.json": b1, f"kings/{v6}/batch.json": b6}
    assert json.loads((public / "kings" / "index.json").read_text())["kings"][-1]["sync_round"] == "sync_0006"
    con.close()
