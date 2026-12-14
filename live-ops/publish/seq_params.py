# (code-seq-mc-20261213 / crown-atomic, Validator 2026-12-13)
"""Per-run SEQ-Balanced parameters for the public feed (AFF Validator 2026-12-13).

Every sequential eval is judged with the constants of the code its runner loaded at start. Records written by the runner
carry them in record["sequential"]; seats whose record lacks that block (and live seats) are inferred from the seat start time
against the node code swaps (node /root/liq/code-old-<stamp> directories): 2026-12-13T13:13:43Z (Option A) and 14:44:17Z (seq90).
From MC_START (code-seq-mc-20261213) L and alpha are PER SEAT (multiplicity M seats on one head at FWER): taken from the record, else
from the seat's dispatch line in assignments.jsonl (seq_l/seq_m/seq_fwer written by dispatch.sh), else M=1 values ("inferred_mc_unknown_m").
"""
import json, math
from pathlib import Path

MC_START = "2026-12-13T21:24:29Z"  # set at deploy: first dispatch with SEQ_MC_ENABLED on code-seq-mc-20261213 nodes
MC_CODE = "code-seq-mc-20261213"
MC2_START = "2026-12-14T00:45:20Z"  # first dispatch on code-seq-mc-20261214 nodes (deploy 2026-12-14T00:45:28Z; no dispatch between 2026-12-13T23:26:30Z and this)
MC2_CODE = "code-seq-mc-20261214"
ASSIGNMENTS = Path("/home/operator/sn120-liquid/assignments.jsonl")
CUTS = [  # (start of validity UTC, label, L, theta_a, alpha_target); L/alpha None = per seat
    ("0000-00-00T00:00:00Z", "code-seq-20261211", 1.151, 0.03, 0.02),
    ("2026-12-13T13:13:43Z", "code-seqopta-20261213", 1.002, 0.015, 0.05),
    ("2026-12-13T14:44:17Z", "code-seq90-20261213", 0.766, 0.015, 0.10),
    (MC_START, MC_CODE, None, 0.015, None),
    (MC2_START, MC2_CODE, None, 0.015, None),
]
TAU, K, N_MIN, CHUNK, MAX_N = 0.005, 10.0, 256, 128, 4000

def _row(label, L, theta, alpha, source):
    return {"seq_l": L, "seq_ln_k": round(math.log(K), 6), "seq_k": K, "seq_theta_a": theta, "seq_alpha": alpha, "seq_tau": TAU,
            "seq_n_min": N_MIN, "seq_chunk": CHUNK, "seq_max_n": MAX_N, "seq_code": label, "seq_params_source": source}

def seq_params(started_at, rec_seq=None, seat=None):
    """Flat seq_* fields for one sequential run. rec_seq: the runner's record["sequential"] block when present.
    seat (optional) only disambiguates two dispatch lines with the same started_utc."""
    if rec_seq and rec_seq.get("L") is not None and (rec_seq.get("code") in (MC_CODE, MC2_CODE) or rec_seq.get("mc_m") is not None):
        out = _row(rec_seq.get("code") or MC_CODE, float(rec_seq["L"]), rec_seq.get("theta_a"), rec_seq.get("alpha_target"), "record")
        if rec_seq.get("tau") is not None: out["seq_tau"] = rec_seq["tau"]
        if rec_seq.get("K") is not None: out["seq_k"] = rec_seq["K"]; out["seq_ln_k"] = round(math.log(float(rec_seq["K"])), 6)
        out.update(seq_m=rec_seq.get("mc_m"), seq_fwer=rec_seq.get("mc_fwer"))
        return out
    if rec_seq and rec_seq.get("L") is not None:
        label = next((c[1] for c in CUTS if c[2] is not None and abs(c[2] - float(rec_seq["L"])) < 1e-9), "unknown")
        out = _row(label, float(rec_seq["L"]), rec_seq.get("theta_a"), rec_seq.get("alpha_target"), "record")
        if rec_seq.get("tau") is not None: out["seq_tau"] = rec_seq["tau"]
        if rec_seq.get("K") is not None: out["seq_k"] = rec_seq["K"]; out["seq_ln_k"] = round(math.log(float(rec_seq["K"])), 6)
        return out
    pick = CUTS[0]
    for c in CUTS:
        if started_at and started_at >= c[0]: pick = c
    if pick[1] in (MC_CODE, MC2_CODE):
        d = _dispatch_line(started_at, seat)
        if d:
            m, f = int(d["seq_m"]), float(d["seq_fwer"])
            out = _row(pick[1], float(d["seq_l"]), pick[3], round(f / m, 6), "inferred_from_dispatch_line")
        else:
            m, f = 1, 0.10
            out = _row(pick[1], 0.766 if pick[1] == MC_CODE else 0.91, pick[3], 0.10, "inferred_mc_unknown_m")
        out.update(seq_m=m, seq_fwer=f)
        return out
    return _row(pick[1], pick[2], pick[3], pick[4], "inferred_from_start_time" if started_at else "inferred_no_start_time")

_DISPATCH = {"key": None, "by_start": {}}
def _dispatch_line(started_at, seat=None):
    """Dispatch line (seat/host/port/gpu + seq_l/seq_m/seq_fwer) whose started_utc == started_at; cached by file mtime."""
    try:
        st = ASSIGNMENTS.stat(); key = (str(ASSIGNMENTS), st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    if _DISPATCH["key"] != key:
        by = {}
        with open(ASSIGNMENTS) as fh:
            for line in fh:
                try: d = json.loads(line)
                except ValueError: continue
                if "event" in d or d.get("seq_l") is None or not d.get("started_utc"): continue
                if d.get("seq_m") is None or d.get("seq_fwer") is None: continue
                by.setdefault(d["started_utc"], []).append(d)
        _DISPATCH.update(key=key, by_start=by)
    rows = _DISPATCH["by_start"].get(started_at) or []
    if seat is not None: rows = [d for d in rows if d.get("seat") == seat] or rows
    return rows[-1] if rows else None

def not_sequential():
    return {"seq_l": None, "seq_ln_k": None, "seq_theta_a": None, "seq_alpha": None, "seq_params_source": "not_sequential (legacy gate/confirmation seat)"}

HISTORY = [{"from": c[0] if c[0][0] != "0" else None, "code": c[1], "seq_l": c[2], "seq_theta_a": c[3], "seq_alpha": c[4], "seq_ln_k": round(math.log(K), 6), "tau": TAU}
           for c in CUTS]
