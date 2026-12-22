#!/usr/bin/env python3
"""Same-origin /api/live for affine.io (Caddy cutover). Python port of functions/_lib/sanitize.js:
reads the public dashboard files that already sit in the live website dir, keeps only what the Live page draws,
and writes <out>/api/live.json atomically. Nothing is passed through by default: every field is listed.
Never included: the queue, waiting line, losing submissions, hotkeys, batch hashes, per-miner results.
Usage: live_api.py <website_dir> <out_dir> [--once]   (default: loop every 30 s)"""
import json, math, os, sys, time

def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

def sanitize(site, cost, now=None):
    now = int(time.time()) if now is None else now
    out = {"built_at": now, "site_at": num(site.get("generated_at")), "phase": str(site.get("phase") or ""), "z_bar": num(site.get("z_bar"))}
    r0 = site.get("round")
    out["round"] = {"round_id": str(r0.get("id") or ""), "seats": num(r0.get("seats")), "cap": num(r0.get("cap")), "tasks": num(r0.get("tasks")), "opened_at": num(r0.get("opened_at"))} if r0 else None
    rounds = []
    for r in site.get("rounds") or []:
        ph = r.get("phases")
        applied = r.get("outcome") == "applied"
        rounds.append({
            "round_id": r.get("round_id"), "outcome": r.get("outcome"), "seats": num(r.get("seats")), "with_z": num(r.get("with_z")), "tasks": num(r.get("tasks")),
            "null_pass": num(r.get("null_pass")), "winner_pass": num(r.get("winner_pass")), "best_z": num(r.get("best_z")), "reverted": r.get("reverted") is True,
            "winner_uid": num(r.get("winner_uid")) if applied else None, "opened_at": num(r.get("opened_at")), "at": num(r.get("at")),
            "phases": {k: num(ph.get(k)) for k in ("training", "evaluation", "promote", "fold", "other", "total")} if ph else None,
            "lora_lr": num((r.get("train") or {}).get("lora_lr")) if applied and r.get("train") else None,
            "winner_has_train": bool(applied and r.get("train")),
        })
    out["rounds"] = rounds
    lr = next((x for x in site.get("train_settable") or [] if x.get("key") == "lora_lr"), None)
    out["lora_lr"] = {"default": num(lr.get("default")), "low": num(lr.get("low")), "high": num(lr.get("high"))} if lr else None
    out["kings"] = [{"rank": num(k.get("rank")), "uid": num(k.get("uid")), "round_id": k.get("round_id"), "at": num(k.get("at")), "z": num(k.get("z")), "delta": num(k.get("delta")), "se": num(k.get("se"))} for k in site.get("kings") or []]
    b = site.get("bench") or {}
    cols = b.get("columns") or []
    out["bench"] = {
        "updated_at": num(b.get("updated_at")),
        "columns": [{"id": c.get("id"), "label": c.get("label"), "in_avg": bool(c.get("in_avg"))} for c in cols],
        "rows": [{
            "label": r.get("label"), "kind": r.get("kind"), "round_id": r.get("round_id") or None, "at": num(r.get("at")), "avg": num(r.get("avg")), "avg_partial": bool(r.get("avg_partial")),
            "cells": {c["id"]: {"score": num(r["cells"][c["id"]].get("score")), "partial": bool(r["cells"][c["id"]].get("partial"))} for c in cols if r.get("cells") and r["cells"].get(c["id"])},
        } for r in b.get("rows") or [] if r.get("kind") in ("king", "genesis", "reference")],
    }
    s = cost and cost.get("sn120")
    if s and isinstance(s.get("points"), list) and s.get("current"):
        f = s.get("point_fields") or []
        T, C, HI, LO = (f.index(k) if k in f else -1 for k in ("hour_start_unix", "close_tao", "high_tao", "low_tao"))
        as_of = num(s["current"].get("as_of")) or num(cost.get("generated_at")) or now
        frm = as_of - 7 * 86400
        before = [p for p in s["points"] if p[T] < frm]
        out["cost"] = {"generated_at": num(cost.get("generated_at")), "as_of": as_of, "tao": num(s["current"].get("tao")), "block": num(s["current"].get("block")),
                       "before": {"v": before[-1][C]} if before else None,
                       "points": [{"t": p[T], "v": p[C], "hi": p[HI], "lo": p[LO]} for p in s["points"] if frm <= p[T] <= as_of]}
    else:
        out["cost"] = None
    return out


# ---------------------------------------------------------------- benchmarks by suite (public/benchmarks.json)
# Every enabled, visible benchmark appears under its suite automatically (math today; science/code/instruction/swe as
# they land). One row per model entity: kings prefer the king profile (pp0) run, reference/genesis keep their own.
KING_PROFILE_PREF = ("qwen3.5-family-pp0",)

def suites_view(bj):
    if not bj or not isinstance(bj.get("benchmarks"), list): return None
    benches = [b for b in bj["benchmarks"] if b.get("enabled") and not b.get("hide_column")]
    order = [x for x in (bj.get("suites") or []) if isinstance(x, str)]
    for b in sorted(benches, key=lambda b: (num(b.get("order")) or 0)):
        if b.get("suite") and b["suite"] not in order: order.append(b["suite"])
    best = {}  # (model_id, benchmark_id) -> newest result, complete runs first
    for r in bj.get("results") or []:
        k = (r.get("model_id"), r.get("benchmark_id")); cur = best.get(k)
        key = (bool(r.get("complete")), num(r.get("run_at")) or 0)
        if cur is None or key > (bool(cur.get("complete")), num(cur.get("run_at")) or 0): best[k] = r
    ents = {}
    for m in bj.get("models") or []:
        kind = m.get("kind"); ent = (kind, m.get("round_id") if kind == "king" else m.get("label"))
        ents.setdefault(ent, []).append(m)
    out = []
    for suite in order:
        cols = sorted([b for b in benches if b.get("suite") == suite], key=lambda b: (num(b.get("order")) or 0, str(b.get("id"))))
        if not cols: continue
        rows = []
        for (kind, _), ms in ents.items():
            if kind not in ("king", "reference", "genesis", "v1-king"): continue
            def cells_of(m):
                c = {}
                for b in cols:
                    r = best.get((m.get("model_id"), b["id"]))
                    if r and num(r.get("score")) is not None:
                        c[b["id"]] = {"score": num(r.get("score")), "se": num(r.get("se")), "partial": not r.get("complete")}
                return c
            cand = [(m, cells_of(m)) for m in ms]
            cand.sort(key=lambda mc: (len(mc[1]) > 0, mc[0].get("profile") in KING_PROFILE_PREF, len(mc[1])), reverse=True)
            m, cells = cand[0]
            if not cells and m.get("status") not in ("queued", "evaluating"): continue
            inavg = [b["id"] for b in cols if b.get("in_avg")] or [b["id"] for b in cols]
            got = [cells[i]["score"] for i in inavg if i in cells]
            rows.append({"label": str(m.get("label") or ""), "kind": kind, "round_id": m.get("round_id") if kind == "king" else None,
                         "uid": num(m.get("uid")) if kind == "king" else None, "at": num(m.get("crowned_at")),
                         "profile": str(m.get("profile") or ""), "status": str(m.get("status") or ""),
                         "avg": sum(got) / len(got) if got else None, "avg_partial": len(got) < len(inavg) or any(cells[i]["partial"] for i in inavg if i in cells),
                         "cells": cells})
        rank = {"reference": 0, "king": 1, "v1-king": 2, "genesis": 3}
        rows.sort(key=lambda r: (rank.get(r["kind"], 9), -(r["at"] or 0)))
        out.append({"id": suite, "columns": [{"id": b["id"], "label": str(b.get("label") or b["id"]), "in_avg": bool(b.get("in_avg"))} for b in cols], "rows": rows})
    return {"updated_at": num(bj.get("updated_at")), "suites": out}

# ---------------------------------------------------------------- evals (public/evals.json)
# Legacy gate/confirm rows and SEQ-Balanced sequential rows: listed scalar fields only, plus any sequential-test
# scalar (ln_lambda, seq_*, llr*, look*, ...) so new fields show up without a code change. No hotkeys, batch hashes,
# train reports or per-task strings; reason text is scrubbed of anything that looks like an address.
import re
_SCALARS = ("seat", "phase", "uid", "status", "z", "se", "delta", "n", "pass_rate", "king_pass_rate", "started_at", "prepared_at",
            "finished_at", "wall_s", "gpu_name", "stop_reason", "stopped_at_look", "test", "mode", "decision")
_SEQ_KEY = re.compile(r"^(ln_|seq|llr|lambda|look|tasks_|n_eval|max_n|n_min|tau|alpha|futility|boundary|sprt)", re.I)
_ADDR = re.compile(r"(\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b|\b5[1-9A-HJ-NP-Za-km-z]{47}\b|/home/\S+|/root/\S+|https?://(?!affine\.io)\S+)")

def _sc(v): return v if isinstance(v, (str, bool)) or num(v) is not None or v is None else None

def eval_row(r):
    o = {k: _sc(r.get(k)) for k in _SCALARS if k in r and _sc(r.get(k)) is not None}
    for k, v in r.items():
        if _SEQ_KEY.match(k) and k not in o:
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    if _sc(v2) is not None and not isinstance(v2, str) or isinstance(v2, str) and len(v2) < 40: o[f"{k}.{k2}"] = v2
            elif _sc(v) is not None and (not isinstance(v, str) or len(v) < 40): o[k] = v
    if isinstance(r.get("reason"), str): o["reason"] = _ADDR.sub("[redacted]", r["reason"])[:200]
    if isinstance(o.get("seat"), str): o["seat"] = o["seat"][:48]
    hv = r.get("head_version_id")
    if isinstance(hv, str): o["head"] = hv[:8]
    ro = r.get("rollouts")
    if isinstance(ro, dict) and str(ro.get("url", "")).startswith("https://affine.io/public/evals/rollouts/"):
        o["rollouts"] = {"url": ro["url"], "rows": num(ro.get("rows"))}
    return o

def evals_view(ej, keep=80):
    if not ej or not isinstance(ej.get("evals"), list): return None
    w = ej.get("weights") or {}
    return {"generated_at": ej.get("generated_at") if isinstance(ej.get("generated_at"), str) else None,
            "rules": {k: v for k, v in (ej.get("rules") or {}).items() if isinstance(v, str)},
            "counts": {k: num(v) for k, v in (ej.get("counts") or {}).items() if num(v) is not None},
            "head": str(((ej.get("head") or {}).get("version_id") or ""))[:8],
            "weights": {"block": num(w.get("block")), "computed_at": w.get("computed_at") if isinstance(w.get("computed_at"), str) else None,
                        "rule": w.get("rule") if isinstance(w.get("rule"), str) else None,
                        "weights": {str(k): num(v) for k, v in (w.get("weights") or {}).items() if num(v) is not None}},
            "in_flight": [eval_row(r) for r in ej.get("in_flight") or []],
            "waiting": [eval_row(r) for r in ej.get("waiting") or []],
            "finished": [eval_row(r) for r in (ej.get("evals") or [])[:keep]],
            "rollouts_index": "https://affine.io/public/evals/rollouts/index.json"}

def payout_from_mining(m):
    if not m or not isinstance(m.get("paid_kings"), list): return None
    return {"paid": len(m["paid_kings"]), "at": num(m.get("generated_at")), "budget_usd_per_hour": num((m.get("params") or {}).get("budget_usd_per_hour"))}

def load(path, required=True):
    try:
        with open(path) as fh: return json.load(fh)
    except Exception:
        if required: raise
        return None

def once(web, out_dir):
    out = sanitize(load(os.path.join(web, "site-data.json")), load(os.path.join(web, "reg-cost-recent.json"), False))
    p = payout_from_mining(load(os.path.join(web, "mining.json"), False))
    if p: out["payout"] = p
    sv = suites_view(load(os.path.join(web, "public", "benchmarks.json"), False))
    if sv: out["suites"] = sv
    ev = evals_view(load(os.path.join(web, "public", "evals.json"), False))
    if ev: out["evals"] = ev
    # AFF-237 privacy (Dec 22 2026): waiting and failed Run 2 rows as counts only.
    try:
        import sys as _sys
        if "/home/operator/sn120-liquid-publish" not in _sys.path: _sys.path.insert(0, "/home/operator/sn120-liquid-publish")
        import privacy_filter as _pf
        _pf.enforce_api_live(out)
        if isinstance(out.get("evals"), dict) and not out["evals"].get("waiting_count"):
            _src = load(os.path.join(web, "public", "evals.json"), False) or {}
            _wc = _src.get("waiting_count")
            if _wc is None and isinstance(_src.get("counts"), dict): _wc = _src["counts"].get("waiting")
            if _wc is not None: out["evals"]["waiting_count"] = _wc
    except Exception:
        if isinstance(out.get("evals"), dict):
            _w = out["evals"].get("waiting")
            if isinstance(_w, list): out["evals"]["waiting_count"] = len(_w)
            out["evals"]["waiting"] = []
            out["evals"]["finished"] = [r for r in out["evals"].get("finished") or [] if not (isinstance(r, dict) and r.get("status") in ("infra", "invalid", "interrupted", "timed_out", "failed"))]
    dst = os.path.join(out_dir, "api"); os.makedirs(dst, exist_ok=True)
    tmp = os.path.join(dst, ".live.json.tmp")
    with open(tmp, "w") as fh: json.dump(out, fh, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, os.path.join(dst, "live.json"))

if __name__ == "__main__":
    web, out_dir = sys.argv[1], sys.argv[2]
    if "--once" in sys.argv: once(web, out_dir); sys.exit(0)
    while True:
        try: once(web, out_dir)
        except Exception as e: print("live_api:", type(e).__name__, e, file=sys.stderr, flush=True)  # keep the last good file
        time.sleep(30)
