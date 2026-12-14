# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
"""Pure-python test for crownfreeze.py on a temp R dir (ssh kill step stubbed). Run: python3 test_crownfreeze.py"""
import fcntl, io, json, os, subprocess, sys, tarfile, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; CF = HERE / "crownfreeze.py"
H8 = "aaaaaaaa"


def tgz(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        if record is not None:
            b = json.dumps(record).encode(); ti = tarfile.TarInfo("./record.json"); ti.size = len(b); tf.addfile(ti, io.BytesIO(b))


def seq_rec(status, head, verdict="win", **kw):
    return dict(status=status, head_version_id=head + "0" * 56, n=1024, sequential={"verdict": verdict, "L": 0.766}, **kw)


def build(R):
    (R / "kingbank").mkdir(parents=True); (R / "kingbank" / "CURRENT").write_text(H8 + "\n")
    (R / "state").mkdir()
    (R / "allowed_endpoints.txt").write_text("nodeA:22\nnodeB:22\n")
    A = [dict(seat="1-w-w", host="nodeA", port=22, gpu=0, started_utc="2026-12-13T10:00:00Z"),
         dict(seat="2-r-r", host="nodeA", port=22, gpu=1, started_utc="2026-12-13T10:00:01Z"),
         dict(seat="c3-c-c", host="nodeB", port=22, gpu=0, started_utc="2026-12-13T10:00:02Z"),
         dict(seat="4-s-s", host="nodeC", port=22, gpu=0, started_utc="2026-12-13T10:00:03Z"),  # stale endpoint: not running
         dict(seat="5-f-f", host="nodeB", port=22, gpu=1, started_utc="2026-12-13T10:00:04Z"),
         dict(event="seat_finished", seat="5-f-f"),
         dict(seat="6-x-x", host="nodeB", port=22, gpu=1, started_utc="2026-12-13T10:00:05Z"),
         dict(seat="7-a-a", host="nodeB", port=22, gpu=2, started_utc="2026-12-13T09:00:00Z"),
         dict(event="seat_finished", seat="7-a-a"),
         dict(event="seat_finished", seat="1-w-w")]
    (R / "assignments.jsonl").write_text("".join(json.dumps(d) + "\n" for d in A))
    for s in ("1-w-w", "2-r-r", "c3-c-c", "4-s-s", "5-f-f", "6-x-x", "7-a-a", "8-u-u", "9-v-v", "c10-u-u"):
        (R / "seats" / s).mkdir(parents=True)
    tgz(R / "results" / "1-w-w" / "seat.tgz", seq_rec("win", H8, finished_at="2026-12-13T11:22:33.123456+00:00"))
    tgz(R / "results" / "7-a-a" / "seat.tgz", seq_rec("win", H8))           # also crossed on H8
    tgz(R / "results" / "5-f-f" / "seat.tgz", seq_rec("lost", H8, verdict="drop"))
    tgz(R / "results" / "9-v-v" / "seat.tgz", seq_rec("win", "bbbbbbbb"))   # win on another head; also "has a result" -> not aborted
    tgz(R / "results" / "11-o-o" / "seat.tgz", seq_rec("win", "bbbbbbbb"))


def run(R, *args, **env):
    e = dict(os.environ, CROWNFREEZE_R=str(R), CROWNFREEZE_NO_SSH="1", **env)
    return subprocess.run([sys.executable, str(CF), *args], capture_output=True, text=True, env=e, timeout=60)


def main():
    with tempfile.TemporaryDirectory() as td:
        R = Path(td) / "R"; build(R)
        p = run(R, "freeze", H8, "1-w-w"); assert p.returncode == 2 and not (R / "DISPATCH_FROZEN").exists(), p.stderr
        (R / "CROWNFREEZE_ENABLED").write_text("")
        p = run(R, "freeze", "bbbbbbbb", "9-v-v"); assert p.returncode == 3, p.stderr
        p = run(R, "freeze", H8, "5-f-f"); assert p.returncode == 4, p.stderr
        p = run(R, "freeze", H8, "11-o-o"); assert p.returncode == 4, p.stderr
        p = run(R, "freeze", H8, "1;rm"); assert p.returncode == 1
        assert not (R / "DISPATCH_FROZEN").exists()
        # lock held by refill/dispatch -> refused after the wait, DISPATCH_FROZEN rolled back
        with open(R / ".dispatch.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            p = run(R, "freeze", H8, "1-w-w", CROWNFREEZE_LOCK_WAIT="1"); assert p.returncode == 5 and not (R / "DISPATCH_FROZEN").exists(), p.stderr
        # the freeze
        p = run(R, "freeze", H8, "1-w-w"); assert p.returncode == 0, p.stderr
        assert p.stdout.startswith("FROZEN ")
        fz = json.loads((R / "state" / f"frozen-{H8}.json").read_text())
        assert fz["head8"] == H8 and fz["winner"] == "1-w-w" and fz["winner_finished_at"] == "2026-12-13T11:22:33Z", fz
        assert fz["killed"] == ["2-r-r", "6-x-x", "c3-c-c"], fz["killed"]
        assert fz["also_crossed"] == ["7-a-a"], fz["also_crossed"]
        assert fz["kill_endpoints_ok"] == 2 and fz["kill_endpoints_failed"] == 0
        assert (R / "DISPATCH_FROZEN").read_text().startswith(f"{H8} 1-w-w {fz['frozen_at']}")
        assert sorted(x.name for x in (R / "killed").iterdir()) == ["2-r-r", "6-x-x", "c3-c-c"]
        assert "crown freeze aaaaaaaa: 1-w-w crossed" in json.loads((R / "killed" / "2-r-r").read_text())["reason"]
        ab = json.loads((R / "state" / f"aborted-at-freeze-{H8}.json").read_text())
        assert ab == ["2-r-r", "3-c-c", "6-x-x", "8-u-u"], ab  # killed (c stripped) + undispatched non-c without result
        ev = [json.loads(l) for l in (R / "assignments.jsonl").read_text().splitlines()][-1]
        assert ev["event"] == "crown_freeze" and ev["winner"] == "1-w-w" and ev["killed"] == 3 and "seat" not in ev, ev
        # idempotent
        n_lines = len((R / "assignments.jsonl").read_text().splitlines())
        p = run(R, "freeze", H8, "1-w-w"); assert p.returncode == 0 and json.loads(p.stdout[7:])["frozen_at"] == fz["frozen_at"]
        p = run(R, "freeze", H8, "7-a-a"); assert p.returncode == 0 and json.loads(p.stdout[7:])["winner"] == "1-w-w"  # the first freeze stands
        assert len((R / "assignments.jsonl").read_text().splitlines()) == n_lines
        # status
        p = run(R, "status"); st = json.loads(p.stdout[7:])
        assert p.returncode == 0 and st["dispatch_frozen"].startswith(H8) and st["freezes"][0]["winner"] == "1-w-w" and st["freezes"][0]["killed"] == 3
        # unfreeze: wrong head refused; then DISPATCH_FROZEN removed, json kept with unfrozen_at
        p = run(R, "unfreeze", "bbbbbbbb", "--reason", "x"); assert p.returncode == 6
        p = run(R, "unfreeze", H8, "--reason", "golive abandoned"); assert p.returncode == 0, p.stderr
        assert not (R / "DISPATCH_FROZEN").exists()
        fz2 = json.loads((R / "state" / f"frozen-{H8}.json").read_text())
        assert fz2["unfrozen_reason"] == "golive abandoned" and fz2["unfrozen_at"] and fz2["killed"] == fz["killed"]
        # a later freeze on the same head works again (old freeze archived)
        p = run(R, "freeze", H8, "7-a-a"); assert p.returncode == 0, p.stderr
        assert json.loads((R / "state" / f"frozen-{H8}.json").read_text())["winner"] == "7-a-a"
        assert len(list((R / "state").glob(f"frozen-{H8}.unfrozen-*.json"))) == 1
        # after a go-live (head moved, swap_seats removed DISPATCH_FROZEN) a stale freeze call never re-creates DISPATCH_FROZEN
        (R / "DISPATCH_FROZEN").unlink(); (R / "kingbank" / "CURRENT").write_text("cccccccc\n")
        p = run(R, "freeze", H8, "7-a-a"); assert p.returncode == 0 and not (R / "DISPATCH_FROZEN").exists()
    print("test_crownfreeze PASS")


if __name__ == "__main__":
    main()
