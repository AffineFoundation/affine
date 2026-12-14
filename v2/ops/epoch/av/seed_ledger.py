#!/usr/bin/env python3
"""seed_ledger.py [--apply] (AV, Validator 2026-12-14): before epoch 1, mark every historical eval-fee debit as consumed in the epoch
credit ledger (state/epochs/credits.jsonl), EXCEPT debits for the epoch-1 batches (prep-epoch1-new / prep-epoch1-carry keys).
Those old debits paid for evaluations that already ran (scored) under the old rule. Idempotent."""
import json, sys, time
from pathlib import Path
R = Path("/home/operator/sn120-liquid"); L = R / "state/epochs/credits.jsonl"; L.parent.mkdir(parents=True, exist_ok=True)
keep = {d.name for st in ("prep-epoch1-new", "prep-epoch1-carry") for d in (R / st).iterdir() if d.is_dir() and d.name[0].isdigit()}
keep |= set(json.loads((R / "state/aborted-at-freeze-8af29056.json").read_text()))
have = set()
if L.exists():
    for l in L.read_text().splitlines():
        r = json.loads(l)
        if r.get("kind") == "credit_consumed": have.add(r["credit"])
rows = []; kept = []
for i, l in enumerate((R / "evalfee/state/debits.jsonl").read_text().splitlines()):
    d = json.loads(l); cid = d.get("seat") or "%s:%s:%d" % (d["hotkey"], d["batch_sha256"], i)
    k = "%s-%s-%s" % (d.get("uid"), d["hotkey"][:8], d["batch_sha256"][:8])
    if k in keep or cid in keep: kept.append(cid); continue
    if cid in have: continue
    rows.append({"kind": "credit_consumed", "credit": cid, "epoch": 0, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": "pre-epoch debit (evaluation already ran under the old rule)"})
print(json.dumps({"to_mark_consumed": len(rows), "kept_for_epoch1": len(kept), "keep_keys": len(keep)}))
if "--apply" in sys.argv:
    with open(L, "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("written", len(rows))
