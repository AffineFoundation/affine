import json
import subprocess
from pathlib import Path
import pytest

from sn120_epoch import dispatch_gate, open_epoch, state as st

REFJOB = Path("/home/const/sn120-liquid/epoch/refjob-run2-genesis-4894835e.json")


def _real_snapshot():
    rj = json.loads(REFJOB.read_text())
    if rj.get("irt_snapshot"):
        return rj["irt_snapshot"]
    sp = Path(rj["irt_snapshot_path"])
    if not sp.is_absolute():
        sp = REFJOB.parent / sp
    return json.loads(sp.read_text())


def _make_epoch_env(tmp_path: Path, n_tasks: int = 1000, stale_stop: int = 4000):
    root = tmp_path / "liq"
    (root / "state" / "epochs").mkdir(parents=True)
    (root / "state" / "seeds").mkdir(parents=True)
    seat_id = "100-5TestHotk-deadbeef-e0006"
    seat_dir = root / "seats" / seat_id
    seat_dir.mkdir(parents=True)

    snap = _real_snapshot()
    (seat_dir / "irt.json").write_text(json.dumps(snap))
    seed = "a" * 64
    st.seed_path(root, 6).write_text(seed + "\n")

    tmp_job = {"round_seed": seed, "task_start": 0, "task_stop": n_tasks, "irt_snapshot": snap}
    digest_1000, _, _ = dispatch_gate.compute_job_draw_digest(tmp_job, seat_dir)

    state = {
        "schema": st.SCHEMA, "epoch_id": 6,
        "status": "open",
        "draw": {"n_tasks": n_tasks, "digest": digest_1000},
        "king_bank": {"name": "4894835e-e0006-s1000-k4"},
        "config": {"concurrent": True},
        "cohort": [],
    }
    st.save(root, state)

    template = {
        "round_seed": "0" * 64,
        "task_start": 0,
        "task_stop": stale_stop,
        "irt_snapshot_path": "WORK/irt.json",
        "king_bank_path": "/root/liq/kingbank/old.json",
        "contract": {"params": {"n_tasks": stale_stop}},
    }
    (seat_dir / "job.template.json").write_text(json.dumps(template))
    (seat_dir / "seat.json").write_text(json.dumps({"irt_snapshot_id": snap["snapshot_id"]}))

    cfg = {"paths": {"liquid_root": str(root)}, "pod_king_bank_dir": "/root/liq/kingbank"}
    return root, seat_dir, seat_id, state, cfg, seed, digest_1000


def test_patch_seat_sets_task_start_and_task_stop_in_job_template(tmp_path):
    root, seat_dir, seat_id, state, cfg, seed, digest_1000 = _make_epoch_env(tmp_path, n_tasks=1000, stale_stop=4000)
    open_epoch.patch_seat(seat_dir, state, cfg)

    tpl = json.loads((seat_dir / "job.template.json").read_text())
    assert tpl["round_seed"] == seed
    assert tpl["task_start"] == 0
    assert tpl["task_stop"] == 1000
    seat = json.loads((seat_dir / "seat.json").read_text())
    assert seat["task_range"] == [0, 1000]
    assert seat["epoch"] == 6

    ok, msg = dispatch_gate.check_seat_draw(root, seat_id, seat_dir / "job.template.json")
    assert ok, msg
    assert digest_1000[:12] in msg


def test_check_seat_draw_refuses_stale_task_stop_4000_vs_1000(tmp_path):
    root, seat_dir, seat_id, state, cfg, seed, _ = _make_epoch_env(tmp_path, n_tasks=1000, stale_stop=4000)
    tpl = json.loads((seat_dir / "job.template.json").read_text())
    tpl["round_seed"] = seed
    (seat_dir / "job.json").write_text(json.dumps(tpl))
    (seat_dir / "seat.json").write_text(json.dumps({"epoch": 6, "irt_snapshot_id": "test"}))

    ok, msg = dispatch_gate.check_seat_draw(root, seat_id, seat_dir / "job.json")
    assert not ok
    assert "draw digest mismatch" in msg
    assert "task_stop=4000" in msg

    rc = dispatch_gate.main(["--root", str(root), "check-draw", "--seat", seat_id, "--job", str(seat_dir / "job.json")])
    assert rc == 10


def test_check_seat_draw_refuses_wrong_seed(tmp_path):
    root, seat_dir, seat_id, state, cfg, _, _ = _make_epoch_env(tmp_path, n_tasks=1000, stale_stop=4000)
    open_epoch.patch_seat(seat_dir, state, cfg)
    tpl = json.loads((seat_dir / "job.template.json").read_text())
    tpl["round_seed"] = "b" * 64
    (seat_dir / "job.json").write_text(json.dumps(tpl))

    ok, msg = dispatch_gate.check_seat_draw(root, seat_id, seat_dir / "job.json")
    assert not ok
    assert "draw digest mismatch" in msg


def test_dispatch_sh_syntax_and_guard_present():
    r = subprocess.run(["bash", "-n", "/home/const/sn120-liquid/dispatch.sh"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "check-draw" in Path("/home/const/sn120-liquid/dispatch.sh").read_text()
