"""Merge the live publisher's state (checkpoints, live rollout files) into the public feeds. Used by live_evals.py (patch in place,
every cycle) and by publish_evals.py build_and_write (so a full rebuild never drops live data)."""
import json, os, time, fcntl, re
from pathlib import Path
from seq_params import seq_params, not_sequential, HISTORY

SCHEMA_LIVE = "sn120-liquid-live-evals-1"
FLAT = ("n", "delta", "se", "z", "ln_lambda", "ln_fut", "pass_rate", "king_pass_rate")

def live_view(ss, row):
    """public live block of one in-flight seat from its live state."""
    sp = (ss or {}).get("sp") or seq_params(row.get("started_at"))
    cps = list((ss or {}).get("checkpoints") or [])
    partial = (ss or {}).get("partial")
    head = partial or (cps[-1] if cps else None)
    stage = "scoring" if (ss or {}).get("n_scored") else ("training" if not (ss or {}).get("rows") else "scoring")
    blk = {"stage": stage, "updated_at": (ss or {}).get("updated_at"), "n_scored": (ss or {}).get("n_scored", 0), "n_prefix": (ss or {}).get("n_prefix", 0),
           "n_total": 4000, "looks_evaluated": len(cps), "crossed": (ss or {}).get("crossed"),
           "seq": {k: v for k, v in sp.items()}}
    if head:
        blk["latest"] = dict(head, partial=bool(partial))
    if (ss or {}).get("matched"):
        blk["scored_set"] = ss["matched"]
    if (ss or {}).get("estimate"):
        blk["estimate"] = ss["estimate"]
    return blk, cps, partial, head, sp

def apply(doc, idx, st, urlbase="https://affine.io/public"):
    sts = (st or {}).get("seats") or {}
    n_cp = rows_total = 0
    for row in doc.get("in_flight", []):
        if row.get("phase") != "sequential":
            continue
        ss = sts.get(row["seat"])
        blk, cps, partial, head, sp = live_view(ss, row)
        row.update(sp)
        row["stage"] = blk["stage"]
        row["live"] = blk
        if ss and ss.get("rows"):
            row["live_rollouts"] = {"url": f"{urlbase}/evals/rollouts/seats/{row['seat']}.jsonl.gz", "rows": ss["rows"], "bytes": ss["bytes"],
                                    "updated_at": ss.get("rollouts_updated_at"), "append_only_gzip_members": True}
            rows_total += ss["rows"]
        row["checkpoints"] = cps
        row["checkpoints_updated_at"] = blk["updated_at"]
        row["sequential"] = {"preset": "seq_balanced", "L": sp["seq_l"], "theta_a": sp["seq_theta_a"], "alpha_target": sp["seq_alpha"], "tau": sp["seq_tau"],
                             "K": sp["seq_k"], "chunk": sp["seq_chunk"], "n_min": sp["seq_n_min"], "max_n": sp["seq_max_n"], "n_draw": 4000,
                             "looks_evaluated": len(cps), "verdict": "running", "trajectory": cps}
        if head:
            row.update({k: head.get(k) for k in FLAT})
            row["n_scored"], row["n_prefix"] = blk["n_scored"], blk["n_prefix"]
        if cps: n_cp += 1
    doc["live"] = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "refresh_s": 40, "update_interval_s": 40, "max_staleness_s": 90, "series_feed": f"{urlbase}/evals/live-series.json", "in_flight_with_checkpoints": n_cp,
                   "in_flight": len(doc.get("in_flight", [])), "live_rollout_rows": rows_total, "feed": f"{urlbase}/evals/live.json",
                   "note": ("in_flight[].checkpoints = one point per complete 128-task prefix scored so far (n, delta, se, z, ln_lambda, ln_fut, pass rates, status) "
                            "computed with that run's own cutoff seq_l / seq_theta_a / seq_alpha; in_flight[].live.latest adds the current partial point. "
                            "Candidate rollouts are published as they are scored (append-only gzip files listed in rollouts/index.json with live=true).")}
    doc.setdefault("rules", {})["sequential_params_history"] = HISTORY
    if idx is not None:
        main = [e for e in idx.get("seats", []) if not e.get("live")]
        have = {e["seat"] for e in main}
        livee = []
        for sid, ss in sorted(sts.items()):
            if sid in have or not ss.get("rows"): continue
            f = Path("/home/const/subnet120/affine/website/public/evals/rollouts/seats") / f"{sid}.jsonl.gz"
            if not f.exists(): continue
            sp = ss.get("sp") or {}
            livee.append({"seat": sid, "phase": "sequential", "uid": None, "hotkey": None, "head_version_id": None, "status": "finished-pending" if ss.get("done") else "running",
                          "path": f"evals/rollouts/seats/{sid}.jsonl.gz", "url": f"{urlbase}/evals/rollouts/seats/{sid}.jsonl.gz", "rows": ss["rows"],
                          "bytes": ss["bytes"], "sha256": ss["sha256"], "live": True, "updated_at": ss.get("rollouts_updated_at"), "seq_l": sp.get("seq_l")})
        by_seat = {r["seat"]: r for r in doc.get("in_flight", [])}
        evals_by = {e["seat"]: e for e in doc.get("evals", [])}
        for e in livee:
            r = by_seat.get(e["seat"]) or evals_by.get(e["seat"]) or {}
            e["uid"], e["hotkey"], e["head_version_id"] = r.get("uid"), r.get("hotkey"), r.get("head_version_id")
        idx["seats"] = main + livee
    return doc, idx

def _iso(ts): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))

def series_doc(doc, st):
    """compact per-seat chart series: official checkpoints (with their own cutoff) + the all-scored-tasks estimate over time."""
    sts = (st or {}).get("seats") or {}
    items = []
    for row in doc.get("in_flight", []):
        if row.get("phase") != "sequential": continue
        ss = sts.get(row["seat"]) or {}
        sp = ss.get("sp") or {}
        off = [[c.get("at"), c["n"], c.get("ln_lambda"), c.get("ln_fut"), c.get("z"), c.get("status")] for c in (ss.get("checkpoints") or [])]
        est = [[_iso(p[0]), p[1], p[2], p[3], p[4]] for p in (ss.get("est_series") or [])]
        items.append({"seat": row["seat"], "uid": row.get("uid"), "started_at": row.get("started_at"), "stage": row.get("stage"),
                      "seq_l": sp.get("seq_l"), "seq_ln_k": sp.get("seq_ln_k"), "seq_theta_a": sp.get("seq_theta_a"), "seq_alpha": sp.get("seq_alpha"),
                      "n_total": 4000, "n_scored": ss.get("n_scored", 0), "n_prefix": ss.get("n_prefix", 0), "updated_at": ss.get("updated_at"),
                      "official": {"fields": ["at", "n", "ln_lambda", "ln_fut", "z", "status"], "points": off},
                      "estimate": {"official": False, "fields": ["at", "n_scored", "ln_lambda", "ln_fut", "z"], "points": est, "latest": ss.get("estimate")}})
    return {"schema": "sn120-liquid-live-series-1", "generated_at": doc["live"]["generated_at"], "update_interval_s": 40, "max_staleness_s": 90,
            "head": (doc.get("head") or {}).get("version_id"), "sequential_params_history": HISTORY, "in_flight": items}

def _read(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None

def _write(path, obj):
    path = Path(path); tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(json.dumps(obj, indent=1, ensure_ascii=False).encode()); os.chmod(tmp, 0o644); os.replace(tmp, path)

def lock():
    f = open("/home/const/sn120-liquid-publish/state/.evals_json.lock", "w"); fcntl.flock(f, fcntl.LOCK_EX); return f

def patch_public(st, P):
    """read-modify-write of public/evals.json, rollouts/index.json and evals/live.json under the shared lock."""
    pub = P.PUB
    f = lock()
    try:
        doc, idx = _read(pub / "evals.json"), _read(pub / "evals/rollouts/index.json")
        if not doc: return
        apply(doc, idx, st)
        # AFF-237 privacy (Dec 22 2026): keep the public copy filtered on every live patch.
        try:
            import privacy_filter as _pf
            _pf.enforce_evals(doc)
            if idx is not None: _pf.enforce_index(idx)
        except Exception:
            doc["waiting_count"] = doc.get("waiting_count", len(doc.get("waiting") or [])); doc["waiting"] = []
        for name, obj in (("evals.json", doc), ("evals/rollouts/index.json", idx)):
            if obj is None: continue
            P.scrub_check(obj)
            if re.search(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])", json.dumps(obj)): raise ValueError(name + ": IPv4-looking text, refusing")
            _write(pub / name, obj)
        livedoc = {"schema": SCHEMA_LIVE, "generated_at": doc["live"]["generated_at"], "head": (doc.get("head") or {}).get("version_id"),
                   "sequential_params_history": HISTORY, "live": doc["live"],
                   "in_flight": [r for r in doc["in_flight"] if r.get("phase") == "sequential"]}
        sd = series_doc(doc, st)
        try:
            import privacy_filter as _pf
            _pf.enforce_live(livedoc); _pf.enforce_live(sd)
        except Exception:
            pass
        P.scrub_check(livedoc); _write(pub / "evals/live.json", livedoc)
        P.scrub_check(sd); _write(pub / "evals/live-series.json", sd)
    finally:
        f.close()
