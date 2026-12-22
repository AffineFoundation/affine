#!/usr/bin/env python3
"""Scan public site files for private identifiers of failed/queued/carried Run 2 batches. Prints counts only."""
import json, os, re, sys, gzip
from collections import Counter, defaultdict
from pathlib import Path
W = Path("/home/const/subnet120/affine/website")
E = Path("/home/const/sn120-liquid/state/epochs")
PRIV_STATUS = {"infra", "infra_final", "invalid", "interrupted", "timed_out", "failed", "disqualified", "waiting", "queued", "carried", "trimmed"}
priv = {"uid": set(), "hotkey": set(), "batch": set(), "seat": set()}
priv_by_status = defaultdict(Counter)
run2_epochs = []
for p in sorted(E.glob("epoch-*.json")):
    m = re.fullmatch(r"epoch-(\d{4})\.json", p.name)
    if not m or int(m.group(1)) < 4: continue
    st = json.loads(p.read_text())
    run2_epochs.append((int(m.group(1)), st.get("status")))
    groups = [("cohort", st.get("cohort") or []), ("carry", st.get("carry") or []), ("overflow", st.get("overflow") or [])]
    for gname, items in groups:
        if not isinstance(items, list): continue
        for c in items:
            if not isinstance(c, dict): continue
            s = c.get("status")
            private = gname in ("carry", "overflow") or s in PRIV_STATUS
            if not private: continue
            priv_by_status[gname][str(s)] += 1
            if c.get("uid") is not None: priv["uid"].add(str(c["uid"]))
            if c.get("hotkey"): priv["hotkey"].add(c["hotkey"])
            if c.get("batch_sha256"): priv["batch"].add(c["batch_sha256"])
            for sd in [c.get("seat")] + list(c.get("seats_run") or []):
                if isinstance(sd, str): priv["seat"].add(sd)
# retry seats (-r1) for those seats
seats_dir = Path("/home/const/sn120-liquid/seats")
for s in list(priv["seat"]):
    for d in seats_dir.glob(s + "-r*"):
        priv["seat"].add(d.name)
        try:
            sj = json.loads((d / "seat.json").read_text())
            if sj.get("batch_sha256"): priv["batch"].add(sj["batch_sha256"])
        except Exception: pass
# running seats are not private; remove any overlap
running_ids = set()
print("run2 epochs", run2_epochs)
print("private entries", {k: dict(v) for k, v in priv_by_status.items()})
print("private id counts", {k: len(v) for k, v in priv.items()})

files = []
for root in [W / "public", W / "presigned"]:
    for dp, dn, fn in os.walk(root):
        rel = os.path.relpath(dp, W)
        if rel.startswith("public/pool") or rel.startswith("public/irt") or "/rollouts/bench" in rel or rel.startswith("public/heads"):
            continue
        for f in fn:
            if f.endswith((".json", ".jsonl", ".txt", ".json.gz")):
                files.append(Path(dp) / f)
for f in ["mining.json", "llms.txt"]:
    if (W / f).exists(): files.append(W / f)
live = Path("/var/www/affine-site/live")
if live.exists():
    for dp, dn, fn in os.walk(live):
        for f in fn: files.append(Path(dp) / f)

def strings(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(v, path + "." + str(k))
            if isinstance(k, str): yield path + ".<key>", k
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from strings(v, path + "[]")
    elif isinstance(obj, (str, int)) and not isinstance(obj, bool):
        yield path, obj

hits = defaultdict(lambda: Counter())
for f in files:
    try:
        raw = gzip.open(f).read() if f.suffix == ".gz" else f.read_bytes()
    except Exception:
        continue
    txt = raw.decode("utf-8", "replace")
    # cheap prefilter
    if not any(h in txt for h in priv["hotkey"]) and not any(b in txt for b in priv["batch"]) and not any(s in txt for s in priv["seat"]) and not any(re.search(r'"uid"\s*:\s*%s\b' % u, txt) for u in priv["uid"]):
        # still check presigned file names
        if not any(s in f.name for s in priv["seat"]):
            continue
    try:
        if f.suffix == ".jsonl":
            docs = [json.loads(l) for l in txt.splitlines() if l.strip()]
        else:
            docs = [json.loads(txt)]
    except Exception:
        docs = [txt]
    for doc in docs:
        for path, v in strings(doc):
            sv = str(v)
            for kind in ("hotkey", "batch", "seat"):
                for pid in priv[kind]:
                    if pid and pid in sv:
                        hits[str(f.relative_to(W)) if str(f).startswith(str(W)) else str(f)][(kind, path)] += 1
                        break
            if path.endswith(".uid") and sv in priv["uid"]:
                hits[str(f.relative_to(W)) if str(f).startswith(str(W)) else str(f)][("uid", path)] += 1
    if any(s in f.name for s in priv["seat"]):
        hits[str(f)][("seat", "<filename>")] += 1
for f in sorted(hits):
    print(f, dict((f"{k[0]}@{k[1]}", v) for k, v in hits[f].items()))
print("files scanned", len(files))
