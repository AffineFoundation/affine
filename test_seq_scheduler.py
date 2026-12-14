"""Integration tests on AV's venv: LiquidSoloScheduler SEQ path (early win via stopped-at-limit seal, early drop via fail,
run to horizon), prod judging.decide-compatible sealed prefix, ResultRecord compatibility. Usage: venv/bin/python test_seq_scheduler.py CODE_V2"""
import sys, json, types, random, dataclasses, tarfile, glob, os
from pathlib import Path
sys.path.insert(0, sys.argv[1])
os.environ.setdefault("SN120_RESERVE_DIR", "/home/operator/sn120-liquid/reserve-live")
from sn120_v2 import judging
from sn120_v2.params import Params
from sn120_v2.types import NULL_MODEL, NOT_RUN
from sn120_v2.errors import InfraError
from sn120_v2.liquid.decide import DecisionSettings, seq_decision, SEQ_L
from sn120_v2.liquid.runner import LiquidSoloScheduler
from sn120_v2.liquid.schema import ResultRecord
fails = []
def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok: fails.append(msg)
mining = json.loads(Path("/home/operator/sn120-liquid/fleet-mining.json").read_text())
N = 4000
base = Params.from_public_dict(mining["params"])
params = dataclasses.replace(base, n_tasks=N, eval_merged=True, looks=(256 / N, 1.0))
check(params.look_sizes(N) == (256, N), "seq local params looks -> first prod look 256 (%s)" % (params.look_sizes(N),))
class HTTP:
    def __init__(self): self.cancelled = []
    def cancel(self, m): self.cancelled.append(m)
def make(king, weights=None):
    http = HTTP()
    runner = types.SimpleNamespace(evaluator=types.SimpleNamespace(http=http), settings=types.SimpleNamespace(steal_block_tasks=8, poll_s=0.01))
    draw = types.SimpleNamespace(task_ids=tuple(f"t{i}" for i in range(N)), weights=tuple(weights or [1.0] * N))
    ticket = types.SimpleNamespace(params=params, draw=draw, parent=None)
    job = types.SimpleNamespace(decision=DecisionSettings(preset="seq_balanced"))
    s = LiquidSoloScheduler(runner, ticket, 0, job=job, bank=None)
    s.add_lora(0, types.SimpleNamespace(lora_hash="LORA"), None, tested=types.SimpleNamespace(path=Path("/tmp")))
    for smp, text in enumerate(king):
        for i, c in enumerate(text): s.result(NULL_MODEL, smp, i, c)
    return s, http
def synth(gain, seed):
    rng = random.Random(seed)
    king = ["", ""]; mine = [""] * params.samples_per_task
    for i in range(N):
        q = min(0.97, max(0.03, rng.betavariate(1.2, 0.7)))       # task easiness
        for k in range(2): king[k] += "P" if rng.random() < q else rng.choice("FFFC")
        for k in range(len(mine)): mine[k] += "P" if rng.random() < min(1, q + gain) else rng.choice("FFFC")
    return king, mine
def expected_stop(king, mine, weights=None):
    w = weights or [1.0] * N
    for n in list(range(128, N, 128)) + [N]:
        sc = judging.score_entry(w, tuple(t[:n] for t in king), tuple(t[:n] for t in mine), params)
        d = seq_decision(sc, N)
        if d.status != "continue": return d
print("samples_per_task", params.samples_per_task, "null_samples", params.null_samples)
# A. strong challenger: early win, cut, sealed prefix
king, mine = synth(0.06, 1)
exp = expected_stop(king, mine)
s, http = make(king)
for i in range(N):
    for k in range(len(mine)):
        s.result("LORA", k, i, mine[k][i])
check(exp.status == "win" and s.seq_win is not None and s.seq_win.n == exp.n, "A strong: seq_win at n=%s (direct %s %s)" % (s.seq_win and s.seq_win.n, exp.status, exp.n))
check(s.cut and "LORA" in http.cancelled and NULL_MODEL in http.cancelled, "A strong: evaluation cut + rollouts cancelled")
check(s.steal(0, "x") is None and not s.needs("LORA"), "A strong: no further claims after the crown")
null, scored, dropped, stopped = s.finish()
pre = judging.scored_prefix(null)
check(stopped and pre == exp.n and judging.scored_prefix(scored[0]) == exp.n and all(len(t) == N for t in null), "A strong: finish seals exactly %d tasks, stopped_at_limit=True" % pre)
sc = judging.score_entry([1.0] * N, null, scored[0], params, n_total=pre)
check(sc.eligible and sc.z > 1.5 and seq_decision(sc, N).status == "win", "A strong: sealed prefix is prod-eligible (z %.2f) and still a seq win (ln_lambda %.3f)" % (sc.z, s.seq_win.ln_lambda))
check(len(s.seq_looks) == exp.n // 128, "A strong: one judged look per 128 tasks (%d)" % len(s.seq_looks))
# B. loser: early drop via fail -> finish raises InfraError, prefix kept
king, mine = synth(-0.03, 2)
exp = expected_stop(king, mine)
s, http = make(king)
for i in range(N):
    for k in range(len(mine)): s.result("LORA", k, i, mine[k][i])
check(exp.status == "drop" and s.stop_decision is not None and s.stop_decision.status == "drop" and s.stop_decision.n == exp.n and s.seq_win is None,
      "B loser: early drop at n=%s (direct %s)" % (s.stop_decision and s.stop_decision.n, exp.n))
try:
    s.finish(); check(False, "B loser: finish raises")
except InfraError as e:
    check("sequential futility" in str(e), "B loser: finish raises InfraError(%s)" % e)
check(0 not in s.alive and all(len(t) == exp.n for t in s.scored[0]), "B loser: scored truncated to the drop prefix")
# C. borderline: never crosses -> runs to the horizon, normal finish; final seq judged on full draw
for seed in range(3, 40):
    king, mine = synth(0.012, seed)
    exp = expected_stop(king, mine)
    if exp.n == N: break
s, http = make(king)
# interleave: challenger first, null arrives later (null catches up path)
s2, _ = make(["", ""])
for i in range(N):
    for k in range(len(mine)): s2.result("LORA", k, i, mine[k][i])
check(s2.seq_win is None and s2.stop_decision is None and not s2.judged, "C null-late: no look judged before the king prefix exists")
for smp, text in enumerate(king):
    for i, c in enumerate(text): s2.result(NULL_MODEL, smp, i, c)
for i in range(N):
    for k in range(len(mine)): s.result("LORA", k, i, mine[k][i])
check(exp.n == N and s.seq_win is None and s.stop_decision is None and not s.cut, "C borderline (seed %d): no early stop through 3968 tasks" % seed)
null, scored, dropped, stopped = s.finish()
check(not stopped and judging.scored_prefix(scored[0]) == N, "C borderline: full-draw finish")
fin = seq_decision(judging.score_entry([1.0] * N, null, scored[0], params, n_total=N), N)
check(fin.status == exp.status and fin.status in ("win", "drop"), "C borderline: horizon verdict %s (%s)" % (fin.status, fin.reason))
check(s2.seq_win is None and s2.stop_decision is None and len(s2.seq_looks) == 31, "C null-late: all 31 looks judged after null caught up")
# D. IRT weights honoured: weighted score differs, decision uses weighted delta/se
rng = random.Random(5); w = [rng.choice([0.5, 1.0, 2.0, 4.0]) for _ in range(N)]
king, mine = synth(0.05, 9)
expw = expected_stop(king, mine, w)
s, _ = make(king, w)
for i in range(N):
    for k in range(len(mine)): s.result("LORA", k, i, mine[k][i])
got = s.seq_win or s.stop_decision
check(got is not None and got.n == expw.n and got.status == expw.status, "D weights: scheduler decision %s@%s == weighted direct %s@%s" % (got and got.status, got and got.n, expw.status, expw.n))
# E. ResultRecord: old records keep their exact JSON/digest; new fields round trip
recs = sorted(glob.glob("/home/operator/sn120-liquid/results/*/seat.tgz"))[-40:]
same = tried = 0
for t in recs:
    try:
        with tarfile.open(t) as tf:
            raw = tf.extractfile("./record.json").read().rstrip(b"\n")
    except Exception:
        continue
    tried += 1
    r = ResultRecord.from_json(raw)
    same += (r.to_json() == raw)
check(tried > 0 and same == tried, "E old records: %d/%d re-serialize byte-identical (digest unchanged)" % (same, tried))
r2 = dataclasses.replace(r, ln_lambda=1.5, ln_fut=-3.0, sequential={"preset": "seq_balanced", "verdict": "win", "stop_n": 1408})
back = ResultRecord.from_json(r2.to_json())
check(back.ln_lambda == 1.5 and back.sequential["stop_n"] == 1408 and back.digest() == r2.digest(), "E new fields round trip")
print("RESULT", "FAIL" if fails else "PASS", fails)
sys.exit(1 if fails else 0)
