#!/usr/bin/env python3
"""eligibility.py --seat SEAT --epoch N [--root R] [--head8 H] [--duplicates reject|flag]   (AV; the epoch close's eligibility_cmd; Validator 2026-12-14)
       eligibility.py --epoch N --all                       (every cohort seat in one process: the king bank loads once, warms decontam's cache)

The same screens the old pipeline ran before any crown (cw_scan.py -> decontam.py v3), applied to one epoch seat, plus two epoch checks:
  0. pin: the seat's batch.json and seat.json still hash to the batch frozen in the epoch cohort at open (a later commit by the same hotkey
     can never change what an epoch seat scores); a mismatch is an error (exit 2), never a verdict.
  1. seat (or its base batch) is not in disqualified_seats.json;
  2. decontam.scan_seat: copies of published king completions (king_copies >= 3) or eval-task overlap concentrated in the draw prefix
     (binomial z >= 5), against the king bank of the epoch head;
  3. duplicates (epoch rule): a batch byte-identical to an earlier-queued cohort batch apart from the hotkey field is ineligible (the earliest
     keeps competing). Submitting the same batch under several hotkeys would otherwise buy extra noisy draws of the same score.
Exit 0 eligible, 1 ineligible (reason printed), 2 could not decide (missing batch/bank, pin mismatch, error): the close then aborts, it never guesses.
Aggregate counts only are printed and appended to state/epochs/epoch-NNNN.eligibility.jsonl; never batch text or other miners' ids. It does not
edit disqualified_seats.json (a flagged seat is for the owner to review)."""
import argparse, hashlib, json, re, sys, time
from pathlib import Path

ROOT = Path("/home/operator/sn120-liquid")
COUNT_KEYS = ("rows", "eval_rows", "eval_tasks", "pre256", "pre1024", "z_pre256", "z_pre1024", "king_copies", "frac", "bank")


def base(seat):
    return re.sub(r"-r\d+$", "", re.sub(r"-e\d{4}$", "", seat))


def fingerprints(root, state):
    """seat -> sha256 of batch.json with the hotkey string blanked; cached by size+mtime."""
    cache_p = root / "state" / "epochs" / ("epoch-%04d.fingerprints.json" % state["epoch_id"])
    try: cache = json.loads(cache_p.read_text())
    except Exception: cache = {}
    out, dirty = {}, False
    for e in state["cohort"]:
        p = root / "seats" / e["seat"] / "batch.json"
        if not p.exists(): continue
        st = p.stat(); key = "%d:%d" % (st.st_size, st.st_mtime_ns)
        c = cache.get(e["seat"])
        if not c or c["key"] != key:
            c = {"key": key, "fp": hashlib.sha256(p.read_bytes().replace(e["hotkey"].encode(), b"<hotkey>")).hexdigest()}
            cache[e["seat"]] = c; dirty = True
        out[e["seat"]] = c["fp"]
    if dirty:
        tmp = cache_p.with_suffix(".tmp"); tmp.write_text(json.dumps(cache)); tmp.replace(cache_p)
    return out


def check(root, epoch, seat, head8=None, duplicates="reject"):
    """-> (exit code, record). Never raises."""
    root = Path(root)
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seat": seat, "epoch": epoch}
    code = 2
    try:
        sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(root / "epoch" / "pkg"))
        import decontam as dc
        from sn120_epoch import state as st
        if root != ROOT:  # scratch root (tests)
            dc.R = root; dc.D = root / "state" / "decontam"; dc.D.mkdir(parents=True, exist_ok=True)
            dc.CACHE = dc.D / "cache.json"; dc.DQ = root / "disqualified_seats.json"; dc._cache = None; dc._banks.clear()
        state = st.load(root, epoch)
        entry = next((e for e in state["cohort"] if e["seat"] == seat), None)
        head8 = head8 or state["head_version_id"][:8]
        seat_json = json.loads((root / "seats" / seat / "seat.json").read_text())
        batch_path = root / "seats" / seat / "batch.json"
        if entry is None:
            rec.update(verdict="error", reason="seat is not in the epoch cohort")
        elif seat_json.get("batch_sha256") != entry["batch_sha256"] or hashlib.sha256(batch_path.read_bytes()).hexdigest() != entry["batch_sha256"]:
            rec.update(verdict="error", reason="pin mismatch: seat batch is not the batch frozen at epoch open")
        elif base(seat) in {base(s) for s in (dc.load_dq().get("seats") or {})}:
            rec.update(verdict="ineligible", reason="disqualified_seats.json")
            code = 1
        else:
            fps = fingerprints(root, state)
            earlier = [e for e in state["cohort"] if e["queue_pos"] < entry["queue_pos"] and fps.get(e["seat"]) and fps.get(e["seat"]) == fps.get(seat)]
            rec["duplicate_of_earlier"] = len(earlier)
            if earlier and duplicates == "reject":
                rec.update(verdict="ineligible", reason="batch is byte-identical (apart from the hotkey) to %d earlier-queued cohort batch(es)" % len(earlier))
                code = 1
            else:
                r = dc.scan_seat(seat, head8)
                counts = {k: r.get(k) for k in COUNT_KEYS if r and k in r}
                if r is None:
                    rec.update(verdict="error", reason="batch.json or king bank missing for head " + head8)
                elif r.get("unscannable"):
                    rec.update(verdict="ineligible", reason="unscannable batch format (fail closed)", counts=counts); code = 1
                elif r.get("contaminated"):
                    why = []
                    if r.get("king_copies", 0) >= dc.MIN_KING: why.append("copies of king completions: %d (>= %d)" % (r["king_copies"], dc.MIN_KING))
                    if r.get("eval_tasks", 0) >= dc.MIN_ROWS and max(r.get("z_pre256", 0), r.get("z_pre1024", 0)) >= dc.PREFIX_Z: why.append("eval-task overlap concentrated in the draw prefix")
                    rec.update(verdict="ineligible", reason="; ".join(why) or "contaminated", counts=counts); code = 1
                else:
                    rec.update(verdict="eligible", counts=counts); code = 0
    except Exception as e:  # noqa: BLE001
        rec.update(verdict="error", reason="%s: %s" % (type(e).__name__, str(e)[:200])); code = 2
    rec["exit"] = code
    try:
        d = root / "state" / "epochs"; d.mkdir(parents=True, exist_ok=True)
        with open(d / ("epoch-%04d.eligibility.jsonl" % epoch), "a") as f: f.write(json.dumps(rec) + "\n")
    except Exception: pass
    return code, rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seat")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--head8")
    ap.add_argument("--duplicates", choices=("reject", "flag"), default="reject")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.all:
        sys.path.insert(0, str(root / "epoch" / "pkg"))
        from sn120_epoch import state as st
        seats = [e["seat"] for e in sorted(st.load(root, a.epoch)["cohort"], key=lambda e: e["queue_pos"])]
    elif a.seat:
        seats = [a.seat]
    else:
        ap.error("--seat or --all")
    worst = 0
    for s in seats:
        code, rec = check(root, a.epoch, s, a.head8, a.duplicates)
        print(json.dumps(rec)); worst = max(worst, code)
    return worst


if __name__ == "__main__":
    sys.exit(main())
