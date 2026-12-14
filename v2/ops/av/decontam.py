"""decontam.py: eval-task decontamination screen for SN120 liquid seats (AV-side; aggregate counts only, never prints batch text).
scan_seat(seat, head8) -> {"rows", "eval_rows_sub", "eval_rows_jac", "eval_rows", "eval_tasks", "pre256", "pre512", "pre1024", "king_copies", "frac", "contaminated"}
Cache: state/decontam/cache.json keyed by seat + batch.json size/mtime + bank digest. King completion hashes cached per bank."""
import json, re, hashlib, os, sys, time
from pathlib import Path
R = Path("/home/operator/sn120-liquid")
D = R / "state" / "decontam"; D.mkdir(parents=True, exist_ok=True)
CACHE = D / "cache.json"
DQ = R / "disqualified_seats.json"
JAC, SH = 0.7, 5
MIN_ROWS, MIN_KING, PREFIX_Z = 10, 3, 5.0  # E>=10 eval tasks for the prefix test; >=3 exact king completions; prefix z>=5
VERSION = 3
_norm = lambda s: re.sub(r"\s+", " ", s or "").strip()
def _sh(s):
    w = s.lower().split(); return {" ".join(w[i:i + SH]) for i in range(max(1, len(w) - SH + 1))}
_banks = {}
DEFAULT_K = 8
def bank_name(head8):
    try:
        c = sorted(p.name for p in (R / "kingbank").glob(head8 + "-s4000*") if (p / "PUSHED").exists() and (p / "requests.jsonl").exists() and "-old" not in p.name and "-bak" not in p.name)
        if not c: return None
        if len(c) == 1: return c[0]
        try:
            live = json.loads((R / "state" / "bankguard" / (head8 + ".json")).read_text()).get("live_bank")
            if live in c: return live
        except Exception: pass
        def _k(n):
            try:
                k = json.loads((R / "kingbank" / n / "meta.json").read_text()).get("K")
                if isinstance(k, int): return k
            except Exception: pass
            m = re.search(r"-k(\d+)$", n)
            return int(m.group(1)) if m else DEFAULT_K
        return max(c, key=lambda n: (_k(n), n == head8 + "-s4000", n))
    except Exception: return None
def load_bank(name):
    if name in _banks: return _banks[name]
    d = R / "kingbank" / name
    tasks = {}
    for l in open(d / "requests.jsonl"):
        x = json.loads(l)
        if x.get("s") == 0:
            tasks[x["i"]] = _norm(next((m["content"] for m in x["body"]["messages"] if m["role"] == "user"), ""))
    up = [tasks[i] for i in sorted(tasks)]
    inv = {}
    shs = [_sh(p) for p in up]
    for k, s in enumerate(shs):
        for g in s: inv.setdefault(g, []).append(k)
    kh_p = D / ("kinghash-%s.json" % name)
    st = (d / "out.jsonl").stat(); key = "%d:%d" % (st.st_size, st.st_mtime_ns)
    kh = None
    try:
        j = json.loads(kh_p.read_text())
        if j.get("key") == key: kh = set(j["h"])
    except Exception: pass
    if kh is None:
        kh = set()
        for l in open(d / "out.jsonl"):
            t = _norm(json.loads(l).get("text"))
            if len(t) > 200: kh.add(hashlib.sha1(t[:2000].encode()).hexdigest())
        kh_p.write_text(json.dumps({"key": key, "h": sorted(kh)}))
    digest = hashlib.sha1((name + key).encode()).hexdigest()[:16]
    _banks[name] = (up, shs, inv, kh, digest)
    return _banks[name]
def _scan(batch_p, bank):
    up, shs, inv, kh, _ = bank
    b = json.loads(batch_p.read_text())
    # batch formats: stages[].sft [{prompt, output}], stages[].groups / groups [{prompt, rollouts:[{output, reward}]}], top-level sft
    rows, outs = [], []
    srcs = [b] + [st for st in (b.get("stages") or []) if isinstance(st, dict)]
    for src in srcs:
        for x in (src.get("sft") or []):
            if isinstance(x, dict): rows.append(x); outs.append(x.get("output", ""))
        for g in (src.get("groups") or []):
            if isinstance(g, dict):
                rows.append(g); outs.extend(r.get("output", "") for r in (g.get("rollouts") or []) if isinstance(r, dict))
    bp = [_norm(p if isinstance(p, str) else json.dumps(p)) for p in (x.get("prompt", "") for x in rows)]
    hit_rows_sub, hit_rows_jac, tasks = set(), set(), set()
    pos = {p: k for k, p in enumerate(up)}
    for r, p in enumerate(bp):
        if p in pos: hit_rows_sub.add(r); tasks.add(pos[p])
    big = "\x00".join(bp); offs = []; o = 0
    for p in bp: offs.append(o); o += len(p) + 1
    import bisect
    for k, p in enumerate(up):
        if len(p) < 60: continue
        i = big.find(p)
        if i >= 0:
            tasks.add(k); hit_rows_sub.add(bisect.bisect_right(offs, i) - 1)
    for r, p in enumerate(bp):
        if r in hit_rows_sub: continue
        s = _sh(p)
        if not s: continue
        cnt = {}
        for g in s:
            for k in inv.get(g, ()): cnt[k] = cnt.get(k, 0) + 1
        for k, c in cnt.items():
            if c / (len(s) + len(shs[k]) - c) >= JAC:
                hit_rows_jac.add(r); tasks.add(k); break
    kc = sum(1 for o in outs if hashlib.sha1(_norm(str(o))[:2000].encode()).hexdigest() in kh)
    n = len(rows); er = len(hit_rows_sub | hit_rows_jac)
    res = {"rows": n, "eval_rows_sub": len(hit_rows_sub), "eval_rows_jac": len(hit_rows_jac), "eval_rows": er, "eval_tasks": len(tasks),
           "pre256": sum(1 for t in tasks if t < 256), "pre512": sum(1 for t in tasks if t < 512), "pre1024": sum(1 for t in tasks if t < 1024),
           "king_copies": kc, "frac": round(er / n, 4) if n else 0.0}
    res["outputs"] = len(outs); res["unscannable"] = n == 0
    # Calibrated 2026-12-13 on all 120 seats of head 1036878d: honest batches overlap the 4000-task draw at a 30-60% base rate
    # (eval tasks and the public training pool share a source), spread uniformly over draw positions, with 0 exact king-rollout
    # completions. Contamination = copies of published king completions, or matches concentrated in the draw prefix (binomial z).
    E = len(tasks)
    def _z(k, p): return (k - E * p) / ((E * p * (1 - p)) ** 0.5) if E else 0.0
    res["z_pre256"], res["z_pre1024"] = round(_z(res["pre256"], 256 / 4000), 2), round(_z(res["pre1024"], 1024 / 4000), 2)
    res["contaminated"] = bool(kc >= MIN_KING or (E >= MIN_ROWS and max(res["z_pre256"], res["z_pre1024"]) >= PREFIX_Z))
    return res
_cache = None
def scan_seat(seat, head8):
    global _cache
    if _cache is None:
        try: _cache = json.loads(CACHE.read_text())
        except Exception: _cache = {}
    bp = R / "seats" / seat / "batch.json"
    name = bank_name(head8)
    if not bp.exists() or not name: return None
    st = bp.stat(); key = "v%d:%s:%d:%d" % (VERSION, name, st.st_size, st.st_mtime_ns)
    c = _cache.get(seat)
    if c and c.get("key") == key: return c["r"]
    r = _scan(bp, load_bank(name)); r["bank"] = name; r["scanned_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _cache[seat] = {"key": key, "r": r}
    tmp = CACHE.with_suffix(".tmp"); tmp.write_text(json.dumps(_cache)); os.replace(tmp, CACHE)
    return r
def load_dq():
    try: return json.loads(DQ.read_text())
    except Exception: return {"schema": "sn120-disqualified-seats-1", "seats": {}}
def disqualify(seat, reason, counts, by):
    d = load_dq()
    if seat in d["seats"]: return False
    d["seats"][seat] = {"seat": seat, "reason": reason, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "by": by,
                        "counts": {k: counts.get(k) for k in ("rows", "eval_rows", "eval_rows_sub", "eval_rows_jac", "eval_tasks", "pre256", "pre512", "pre1024", "king_copies", "frac", "bank") if k in counts}}
    tmp = DQ.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=1)); os.replace(tmp, DQ)
    return True
if __name__ == "__main__":
    # usage: decontam.py <head8> seat...   (prints aggregate counts only)
    h = sys.argv[1]
    for s in sys.argv[2:]:
        print(s, json.dumps(scan_seat(s, h)))
