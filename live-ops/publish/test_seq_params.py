"""Self-test for per-era SEQ parameter attribution. Run: python test_seq_params.py"""
import json
import tempfile
from pathlib import Path

import seq_params as P


fails = []


def check(ok, message):
    print(("PASS " if ok else "FAIL ") + message)
    if not ok:
        fails.append(message)


old_record = {"L": 1.431, "code": P.MC_CODE, "mc_m": 8, "mc_fwer": 0.10,
              "theta_a": 0.015, "alpha_target": 0.0125}
new_record = {"L": 1.706, "code": P.MC2_CODE, "mc_m": 8, "mc_fwer": 0.10,
              "theta_a": 0.015, "alpha_target": 0.0125}
row = P.seq_params(P.MC_START, old_record)
check(row["seq_code"] == P.MC_CODE and row["seq_l"] == 1.431 and row["seq_m"] == 8,
      "old-code record keeps its own code and L")
row = P.seq_params(P.MC2_START, new_record)
check(row["seq_code"] == P.MC2_CODE and row["seq_l"] == 1.706 and row["seq_m"] == 8,
      "new-code record keeps its own code and L")
row = P.seq_params(P.MC2_START, {"L": 1.25, "mc_m": 7, "mc_fwer": 0.10,
                                "code": "custom-seq", "theta_a": 0.015})
check(row["seq_code"] == "custom-seq" and row["seq_l"] == 1.25,
      "record with mc_m keeps its own code and L")

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "assignments.jsonl"
    P.ASSIGNMENTS = path
    P._DISPATCH.update(key=None, by_start={})

    for start, code, level in ((P.MC_START, P.MC_CODE, 0.766),
                               (P.MC2_START, P.MC2_CODE, 0.91)):
        row = P.seq_params(start)
        check(row["seq_code"] == code and row["seq_l"] == level
              and row["seq_params_source"] == "inferred_mc_unknown_m",
              "%s without dispatch line uses M=1 fallback %.3f" % (code, level))

    rows = [
        {"seat": "old-seat", "started_utc": P.MC_START, "host": "h", "port": 1, "gpu": 0,
         "seq_m": 8, "seq_fwer": 0.10, "seq_l": 1.431},
        {"seat": "new-seat", "started_utc": P.MC2_START, "host": "h", "port": 1, "gpu": 0,
         "seq_m": 8, "seq_fwer": 0.10, "seq_l": 1.706},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for start, code, level, seat in ((P.MC_START, P.MC_CODE, 1.431, "old-seat"),
                                     (P.MC2_START, P.MC2_CODE, 1.706, "new-seat")):
        row = P.seq_params(start, seat=seat)
        check(row["seq_code"] == code and row["seq_l"] == level and row["seq_m"] == 8
              and row["seq_alpha"] == 0.0125
              and row["seq_params_source"] == "inferred_from_dispatch_line",
              "%s with dispatch line uses per-seat L %.3f" % (code, level))

print("RESULT", "FAIL" if fails else "PASS", fails)
raise SystemExit(1 if fails else 0)
