"""exempt_snapshot.py (AV): freeze the eval-fee exempt set at the cutover. Read-only on prod state.
Exempt = every row of the queue line in state/public-queue-refresh.json, plus prepared seats in seats/ that have
no result yet, keyed by (uid, hotkey, registration_block). Each exempt registration gets ONE free evaluation.
usage: exempt_snapshot.py [--out PATH] [--force]   (refuses to overwrite an existing snapshot without --force)
"""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalfee as ef

R = Path(os.environ.get("SN120_LIQUID", "/home/operator/sn120-liquid"))


def build(queue_path: Path, seats_dir: Path, results_dir: Path) -> dict:
    q = json.loads(queue_path.read_text())
    keys, rows = set(), []
    for s in q["queue"]["line"]:
        if s.get("hotkey") is None or s.get("registration_block") is None:
            continue
        k = ef.exempt_key(s["uid"], s["hotkey"], s["registration_block"])
        if k not in keys:
            keys.add(k); rows.append({"uid": s["uid"], "hotkey": s["hotkey"], "registration_block": s["registration_block"], "source": "line"})
    done = {p.name for p in results_dir.iterdir()} if results_dir.is_dir() else set()
    for d in sorted(seats_dir.iterdir()) if seats_dir.is_dir() else []:
        sj = d / "seat.json"
        if d.name in done or not sj.exists():
            continue
        s = json.loads(sj.read_text())
        k = ef.exempt_key(s["uid"], s["hotkey"], s["registration_block"])
        if k not in keys:
            keys.add(k); rows.append({"uid": s["uid"], "hotkey": s["hotkey"], "registration_block": s["registration_block"], "source": "prepared_seat"})
    return {"taken_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "queue_refreshed_at": q.get("refreshed_at"),
            "queue_files_checked_at": q.get("files_checked_at"), "count": len(keys), "keys": sorted(keys), "rows": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ef.paths()["exempt"]))
    ap.add_argument("--queue", default=str(R / "state" / "public-queue-refresh.json"))
    ap.add_argument("--seats", default=str(R / "seats"))
    ap.add_argument("--results", default=str(R / "results"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        sys.exit(f"{out} exists; the exempt set is frozen once (use --force only to redo a botched cutover)")
    doc = build(Path(a.queue), Path(a.seats), Path(a.results))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(doc, indent=1) + "\n"); os.replace(tmp, out)
    print(json.dumps({"exempt": doc["count"], "from_line": sum(r["source"] == "line" for r in doc["rows"]),
                      "from_prepared_seats": sum(r["source"] == "prepared_seat" for r in doc["rows"]), "out": str(out)}))
