#!/usr/bin/env python3
"""hold_status.py [--root R]  (AV; used by the box nodeteardown service). Prints one line:
  hold: epoch N open, K batches unfinished      -> keep every runner node
  hold: next epoch ready (EPOCH_NEXT_READY)     -> keep nodes for up to 45 minutes after the close
  free: ...                                     -> teardown may release nodes once they are idle
Fail-safe: any error prints 'hold: ...' so a broken check never releases a node mid-epoch."""
import json, sys, time
from pathlib import Path
TERMINAL = {"done", "infra", "invalid", "interrupted", "infra_final"}
READY_WINDOW_S = 45 * 60


def status(root):
    root = Path(root)
    if (root / "EPOCH_OPEN").exists():
        try:
            eid = int((root / "EPOCH_OPEN").read_text().strip())
            s = json.loads((root / "state" / "epochs" / ("epoch-%04d.json" % eid)).read_text())
            pending = sum(e["status"] not in TERMINAL for e in s["cohort"])
        except Exception as e:  # noqa: BLE001
            return "hold: epoch state unreadable (%s)" % type(e).__name__
        return ("hold: epoch %d open, %d batches unfinished" % (eid, pending)) if pending else ("free: epoch %d cohort finished (close pending)" % eid)
    ready = root / "EPOCH_NEXT_READY"
    if ready.exists():
        age = time.time() - ready.stat().st_mtime
        if age < READY_WINDOW_S:
            return "hold: next epoch ready (EPOCH_NEXT_READY, %d min old)" % (age // 60)
        return "free: EPOCH_NEXT_READY older than 45 min"
    return "free: no epoch open"


if __name__ == "__main__":
    root = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else "/home/operator/sn120-liquid"
    try:
        print(status(root))
    except Exception as e:  # noqa: BLE001
        print("hold: error %s" % type(e).__name__)
