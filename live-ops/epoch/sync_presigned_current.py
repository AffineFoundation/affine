#!/usr/bin/env python3
"""Scheduled mirror of the sealed Channel 1 upload envelopes for the current and next epoch (AFF-237, Dec 22 2026).

Current epoch = the highest epoch-NNNN.json in the epoch state dir. Copies public R2
presigned/epoch_{cur:04d}/ and presigned/epoch_{cur+1:04d}/ to the website dir through
sync_presigned.py (read-only on R2, idempotent). A single-instance lock makes overlapping runs a no-op.
Logs only epoch numbers and object counts, never keys, URLs or hotkeys.
"""
import fcntl, json, re, subprocess, sys
from pathlib import Path

STATE = Path("/home/operator/sn120-liquid/state/epochs")
SYNC = "/home/operator/sn120-liquid/epoch/sync_presigned.py"
LOCK = "/home/operator/sn120-liquid/epoch/.sync_presigned_current.lock"

def current_epoch():
    nums = [int(m.group(1)) for p in STATE.glob("epoch-*.json")
            if (m := re.fullmatch(r"epoch-(\d{4})\.json", p.name))]
    return max(nums) if nums else None

def main():
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"skipped": "previous run still active"}))
        return 0
    cur = current_epoch()
    if cur is None:
        print(json.dumps({"error": "no epoch-NNNN.json found"}))
        return 1
    out = {"current_epoch": cur, "epochs": {}}
    rc = 0
    for e in (cur, cur + 1):
        p = subprocess.run([sys.executable, SYNC, f"presigned/epoch_{e:04d}/"], capture_output=True, text=True, timeout=600)
        try:
            res = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            res = {"error": f"sync exit {p.returncode}"}
        out["epochs"][str(e)] = res
        if p.returncode != 0:
            rc = 1
    print(json.dumps(out))
    return rc

if __name__ == "__main__":
    sys.exit(main())
