# (code-seq-mc-20261214 / crown-atomic, Validator 2026-12-14)
"""Unit tests: SEQ-Balanced decision (decide.py). Run: python tests/test_seq_decide.py CODE_V2_DIR"""
import math, sys, types, random
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/workspace/sn120-seq-rollout/full/current-code/v2")
from sn120_v2.liquid import decide as D
from sn120_v2.liquid.decide import (seq_decision, seq_statistics, log_ndtr, seq_look_points, DecisionSettings,
                                    prefix_decision, SEQ_L, SEQ_LN_K, SEQ_THETA_A)
fails = []
def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok: fails.append(msg)
def S(n, delta, se):
    return types.SimpleNamespace(n_tasks=n, delta=delta, se=se, z=(delta / se if se > 0 else 0.0))

# 1. log_ndtr: finite, monotone, matches erfc in the body, matches scipy if present
xs = [-1e6, -1e3, -200, -40, -30.000001, -30, -29.99, -10, -1, 0, 1, 5.99, 6.0, 6.01, 10, 40, 1e3, 1e6]
vals = [log_ndtr(x) for x in xs]
check(all(math.isfinite(v) for v in vals), "log_ndtr finite at extremes %s" % [round(v, 3) for v in vals[:4]])
check(all(a <= b for a, b in zip(vals, vals[1:])), "log_ndtr monotone")
check(abs(log_ndtr(0) - math.log(0.5)) < 1e-15, "log_ndtr(0) = ln 0.5")
try:
    from scipy.special import log_ndtr as ref
    err = max(abs(log_ndtr(x) - float(ref(x))) / max(1.0, abs(float(ref(x)))) for x in [-1e3, -100, -38, -30.5, -30, -29, -15, -5, -1, 0, 2, 6, 6.5, 9, 30])
    check(err < 1e-9, "log_ndtr matches scipy (max rel err %.2e)" % err)
except ImportError:
    print("SKIP scipy comparison")
# continuity at the 30 / 6 switch points
check(abs(log_ndtr(-30 - 1e-9) - log_ndtr(-30 + 1e-9)) < 1e-6, "log_ndtr continuous at -30")
check(abs(log_ndtr(6 - 1e-12) - log_ndtr(6 + 1e-12)) < 1e-12, "log_ndtr continuous at 6")

# 2. statistic matches the simulation formula (sim.py) exactly
try:
    from scipy.special import log_ndtr as ref
    rng = random.Random(7); worst = 0
    for _ in range(2000):
        se = 10 ** rng.uniform(-3.5, -1.3); delta = rng.uniform(-0.1, 0.1)
        I = 1 / se ** 2; Z = delta / se; a = 0.005 ** 2 * I; r = a / (1 + a)
        lnL = float(ref(Z * math.sqrt(r))) + math.log(2) - 0.5 * math.log1p(a) + Z * Z * r / 2
        lnE = I * SEQ_THETA_A * (SEQ_THETA_A / 2 - delta)
        l, f = seq_statistics(delta, se)
        worst = max(worst, abs(l - lnL), abs(f - lnE) / max(1, abs(lnE)))
    check(worst < 1e-8, "seq_statistics == sim.py formula (max err %.2e)" % worst)
except ImportError:
    pass
check(seq_statistics(0.01, 0.0) is None and seq_statistics(0.01, float("nan")) is None and seq_statistics(float("inf"), 0.01) is None,
      "no positive/finite se -> None")
for d_, se_ in ((5.0, 1e-6), (-5.0, 1e-6), (0.9, 1e-4), (-0.9, 1e-4)):
    l, f = seq_statistics(d_, se_)
    check(math.isfinite(l) and math.isfinite(f), "extreme Z=%.0e finite: ln_lambda %.3g ln_fut %.3g" % (d_ / se_, l, f))

# 3. z needed to crown at n (per-task paired sd 0.5 -> se = 0.5/sqrt(n)), expected from RESULTS.md
def z_needed(n, sd=0.5):
    se = sd / math.sqrt(n); lo, hi = 0.0, 20.0
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if seq_statistics(m * se, se)[0] < SEQ_L else (lo, m)
    return hi
# Refit 2026-12-14: z boundaries computed from seq_statistics at L=0.91, sd=0.5.
# seq90 L 0.766 values were 3.69/2.74/2.11/1.87/1.74; Option A L 1.002 values were 4.55/3.36/2.56/2.24/2.08; old L 1.151 values were 5.06/3.72/2.83/2.47/2.28
exp = {512: 4.226, 1024: 3.122, 2048: 2.393, 3072: 2.100, 4000: 1.954}
for n, z in exp.items():
    got = z_needed(n)
    check(abs(got - z) < 0.02, "z needed to crown at n=%d: %.3f (L=0.91 expected %.2f)" % (n, got, z))
# drop threshold in delta at n (futility): delta_drop = theta_a/2 - lnK*se^2/theta_a
for n in (256, 512, 1024, 2048, 4000):
    se = 0.5 / math.sqrt(n); dd = SEQ_THETA_A / 2 - SEQ_LN_K * se * se / SEQ_THETA_A
    print("INFO n=%d drop when delta <= %+.4f (z <= %+.2f)" % (n, dd, dd / se))

# 4. schedule
pts = seq_look_points(4000)
check(pts[0] == 128 and pts[-1] == 4000 and all(b - a == 128 for a, b in zip(pts[:-2], pts[1:-1])) and len(pts) == 32,
      "looks: 128..3968 step 128 then 4000 (%d looks)" % len(pts))
fr = D.look_fractions(4000, None, preset="seq_balanced")
check(tuple(round(f * 4000) for f in fr) == pts, "look_fractions(seq) == seq_look_points")

# 5. n < n_min never stops
for n in (1, 64, 128, 255):
    a = seq_decision(S(n, 0.5, 0.001), 4000); b = seq_decision(S(n, -0.5, 0.001), 4000)
    check(a.status == "continue" and b.status == "continue", "n=%d < 256 never stops (huge +/- z)" % n)
# 6. at n_min it may stop
check(seq_decision(S(256, 0.5, 0.001), 4000).status == "win", "n=256 huge z wins")
# Option A (theta_a 0.015): futility is weaker at n=256 (-8pt now continues; -16pt drops, ln_fut 2.57 >= ln 10)
check(seq_decision(S(256, -0.08, 0.03125), 4000).status == "continue" and seq_decision(S(256, -0.16, 0.03125), 4000).status == "drop", "n=256: -8pt continues, clear loser (-16pt) drops")
# 7. horizon terminates
r0 = seq_decision(S(4000, 0.0079 * 1.6, 0.0079), 4000)  # seq90: z needed at 4000 is 1.74 (was 2.08), so z=1.6 is the horizon-loss case
check(r0.status == "drop" and "horizon" in r0.reason, "n=4000 z=1.6 -> lost at horizon (%s)" % r0.reason)
r0b = seq_decision(S(4000, 0.0, 0.0079), 4000)
check(r0b.status == "drop", "n=4000 z=0 -> drop (%s)" % r0b.reason)
r1 = seq_decision(S(4000, 0.0079 * 2.4, 0.0079), 4000)
check(r1.status == "win", "n=4000 z=2.4 -> win (%s)" % r1.reason)
r2 = seq_decision(S(4000, 0.0, 0.0), 4000)
check(r2.status == "drop", "n=4000 se=0 -> drop (terminates)")
try:
    seq_decision(S(4001, 0.0, 0.01), 4000); check(False, "n>4000 rejected")
except Exception:
    check(True, "n>4000 rejected")
# 8. continue in the middle; win and drop records carry ln_lambda / ln_fut
mid = seq_decision(S(1024, 0.01, 0.5 / 32), 4000)
check(mid.status == "continue" and mid.ln_lambda is not None and mid.ln_fut is not None, "n=1024 z=0.64 continues")
w = seq_decision(S(1024, 0.06, 0.5 / 32), 4000)
check(w.status == "win" and w.ln_lambda >= SEQ_L and w.n == 1024, "early win record: ln_lambda %.3f n %d" % (w.ln_lambda, w.n))
dr = seq_decision(S(1024, -0.03, 0.5 / 32), 4000)
check(dr.status == "drop" and dr.ln_fut >= SEQ_LN_K, "early drop record: ln_fut %.3f" % dr.ln_fut)
# negative Z never crowns even with tiny se
check(seq_decision(S(2048, -1e-9, 1e-12), 4000).status != "win", "Z<=0 never crowns")
# 9. tie: both bounds crossed -> drop (as calibrated). Construct: huge I, delta between theta_a/2... impossible to cross both with Z>0? check formula
both = 0
for d_ in [x / 1000 for x in range(1, 16)]:
    for se_ in [10 ** (-k / 4) for k in range(4, 20)]:
        l, f = seq_statistics(d_, se_)
        if l >= SEQ_L and f >= SEQ_LN_K:
            both += 1; dd = seq_decision(S(2048, d_, se_), 4000)
            if dd.status != "drop": fails.append("tie not drop")
print("INFO tie cases (both bounds) checked:", both)
# 10. prefix_decision dispatches the preset
pd = prefix_decision(S(1024, 0.06, 0.5 / 32), None, 4000, DecisionSettings(preset="seq_balanced"))
check(pd.status == "win", "prefix_decision(seq_balanced) -> seq_decision")
check(DecisionSettings(preset="prod").to_dict() == DecisionSettings.from_dict(DecisionSettings(preset="prod").to_dict()).to_dict(), "DecisionSettings round trip")
# 2026-12-14 refit parameters are pinned: a silent revert/drift must fail the suite
# (code-seq-mc: moved above the exit -- it used to sit after sys.exit and never ran; holds under the default env, M=1)
check(SEQ_L == 0.91 and SEQ_THETA_A == 0.015 and D.SEQ_SPEC["L"] == 0.91 and D.SEQ_SPEC["theta_a"] == 0.015 and D.SEQ_SPEC["alpha_target"] == 0.10
      and D.SEQ_TAU == 0.005 and D.SEQ_K == 10.0 and D.SEQ_CHUNK == 128 and D.SEQ_N_MIN == 256 and D.SEQ_MAX_N == 4000, "refit parameters pinned in decide.py and SEQ_SPEC")
check(D.SEQ_SPEC["mc_m"] == 1 and D.SEQ_SPEC["mc_fwer"] == 0.10 and D.SEQ_SPEC["code"] == "code-seq-mc-20261214", "default env: SEQ_SPEC mc_m 1, mc_fwer 0.10, code-seq-mc-20261214")

# 11. code-seq-mc-20261214: multiplicity-corrected cutoff L(M) = max(0.91, round(0.91 + 0.383 ln(0.10 / (FWER/M)), 3))
from sn120_v2.liquid.decide import seq_l_for
check(seq_l_for(1) == 0.91, "seq_l_for(1) == 0.91 (%s)" % seq_l_for(1))
check(abs(seq_l_for(8) - 1.706) < 0.0015, "seq_l_for(8) ~ 1.706 (%s)" % seq_l_for(8))
check(abs(seq_l_for(32) - 2.237) < 0.0015, "seq_l_for(32) ~ 2.237 (%s)" % seq_l_for(32))
check(all(seq_l_for(m) == expected for m, expected in {1: 0.910, 8: 1.706, 32: 2.237, 34: 2.261, 44: 2.359, 64: 2.503}.items()), "refit cutoff table pinned for M=1,8,32,34,44,64")
check(seq_l_for(64) == seq_l_for(65) == seq_l_for(1000) and seq_l_for(0) == seq_l_for(-3) == 0.91, "seq_l_for clamps M to 1..64 (64 -> %s)" % seq_l_for(64))
check(abs(seq_l_for(1, 0.05) - 1.175) < 0.0015, "seq_l_for(1, fwer 0.05) ~ 1.175 (%s)" % seq_l_for(1, 0.05))
check(seq_l_for(1, 0.5) == 0.91, "looser FWER never goes below the 0.91 floor")
check(all(seq_l_for(m) <= seq_l_for(m + 1) for m in range(1, 64)), "seq_l_for monotone in M")

# 12. env parsing at import (importlib.reload with a patched environment; restored to default afterwards)
import importlib, os
_ENV = ("SN120_SEQ_M", "SN120_SEQ_FWER", "SN120_SEQ_L")
def reload_with(**env):
    saved = {k: os.environ.pop(k, None) for k in _ENV}
    try:
        os.environ.update({k: str(v) for k, v in env.items()})
        return importlib.reload(D)
    finally:
        for k in _ENV: os.environ.pop(k, None)
        os.environ.update({k: v for k, v in saved.items() if v is not None})
M = reload_with(SN120_SEQ_M=8)
check(M.SEQ_MC_M == 8 and M.SEQ_MC_FWER == 0.10 and M.SEQ_L == seq_l_for(8) and M.SEQ_SPEC["L"] == M.SEQ_L and M.SEQ_SPEC["alpha_target"] == 0.0125
      and M.SEQ_SPEC["mc_m"] == 8 and M.SEQ_SPEC["code"] == "code-seq-mc-20261214", "env M=8 -> L %s alpha 0.0125 in SEQ_SPEC" % M.SEQ_L)
# seq_decision reads the module SEQ_L: a z that crowns at L 0.91 does not crown at the M=8 cutoff
se = 0.5 / math.sqrt(2048); z = 2.4  # ln Lambda between 0.91 and 1.706 at n=2048
l = seq_statistics(z * se, se)[0]
check(0.91 < l < M.SEQ_L and M.seq_decision(S(2048, z * se, se), 4000).status == "continue", "M=8: ln Lambda %.3f continues (would crown at 0.91)" % l)
M = reload_with(SN120_SEQ_M=32, SN120_SEQ_FWER=0.10, SN120_SEQ_L=2.237)
check(M.SEQ_MC_M == 32 and M.SEQ_L == seq_l_for(32) and not M.SEQ_MC_ENV_NOTES, "env M=32 with agreeing SN120_SEQ_L accepted")
M = reload_with(SN120_SEQ_M=32, SN120_SEQ_L=0.91)
check(M.SEQ_L == seq_l_for(32) and M.SEQ_MC_ENV_NOTES, "disagreeing SN120_SEQ_L ignored -> formula %s" % M.SEQ_L)
M = reload_with(SN120_SEQ_M=4, SN120_SEQ_FWER=0.05)
check(M.SEQ_MC_FWER == 0.05 and M.SEQ_L == seq_l_for(4, 0.05) and M.SEQ_SPEC["alpha_target"] == 0.0125, "env M=4 FWER 0.05 -> L %s" % M.SEQ_L)
M = reload_with(SN120_SEQ_M=500)
check(M.SEQ_MC_M == 64 and M.SEQ_L == seq_l_for(64), "env M=500 clamped to 64")
M = reload_with(SN120_SEQ_M="eight", SN120_SEQ_FWER="0.9", SN120_SEQ_L="abc")
check(M.SEQ_MC_M == 1 and M.SEQ_MC_FWER == 0.10 and M.SEQ_L == 0.91 and len(M.SEQ_MC_ENV_NOTES) == 3, "invalid env values fall back to defaults, no raise")
M = reload_with(SN120_SEQ_FWER="nan")
check(M.SEQ_MC_FWER == 0.10 and M.SEQ_L == 0.91, "FWER nan -> default")
M = reload_with()
check(M.SEQ_L == 0.91 and M.SEQ_MC_M == 1 and M.SEQ_SPEC["alpha_target"] == 0.10, "default env restored (L 0.91)")

# 13. cheap pure-python null MC: per-seat crossing at L = seq_l_for(4) targets alpha_seat = 0.10/4 = 0.025 (refit sd=0.376)
def null_crown_rate(level, sims=20000, seed=20261213, sd=0.376):
    rng = random.Random(seed); looks = [n for n in seq_look_points(4000) if n >= 256]; hits = 0
    for _ in range(sims):
        total, prev = 0.0, 0
        for n in looks:
            total += rng.gauss(0.0, sd * math.sqrt(n - prev)); prev = n
            se_ = sd / math.sqrt(n); l, f = seq_statistics(total / n, se_)
            if f >= SEQ_LN_K: break
            if total > 0 and l >= level: hits += 1; break
    return hits / sims
p4 = null_crown_rate(seq_l_for(4))
check(0.018 <= p4 <= 0.033, "null per-seat crossing at L=seq_l_for(4)=%s: %.4f (target 0.025, MC se ~0.0011)" % (seq_l_for(4), p4))

print("RESULT", "FAIL" if fails else "PASS", fails)
sys.exit(1 if fails else 0)
