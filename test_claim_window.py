"""SEQ claim window tests (runner.py LiquidSoloScheduler / SeqClaimGate).

Run: python3 test_claim_window.py [V2_DIR]
V2_DIR holds a sn120_v2 package whose gpu/solo.py matches prod; this directory's
runner.py, runner.py.pre-window and decide.py are overlaid on a temp copy of it.
The real SoloScheduler and SoloWorker.run loop are used; only the evaluator
(HTTP, grading) and missing third-party modules are stubbed.
"""
import os, random, shutil, sys, tempfile, threading, time, types
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = sys.argv[1] if len(sys.argv) > 1 else "/home/bb/aff145-live/work/v2"
tmp = tempfile.mkdtemp(prefix="claimwin-")
shutil.copytree(os.path.join(V2, "sn120_v2"), os.path.join(tmp, "sn120_v2"))
for src, dst in (("runner.py", "runner.py"), ("runner.py.pre-window", "runner_prewindow.py"), ("decide.py", "decide.py")):
    shutil.copy(os.path.join(HERE, src), os.path.join(tmp, "sn120_v2", "liquid", dst))
sys.path.insert(0, tmp)
for name in ("sympy", "latex2sympy2_extended", "math_verify", "math_verify.errors", "transformers", "torch", "safetensors", "safetensors.torch"):
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = mock.MagicMock(name=name)

from sn120_v2.gpu import solo
from sn120_v2.liquid import runner as R, runner_prewindow as OLD
from sn120_v2.liquid.decide import SEQ_PRESET
from sn120_v2.types import NULL_MODEL

fails = []
def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)

N, SAMPLES, CAND = 4000, 2, "cand"
solo.EvalRequest = lambda round_id, head, loras, task_ids, *a, **k: types.SimpleNamespace(task_ids=task_ids)  # the fake evaluator ignores the request


def code(job):
    return "PFC"[hash(job) % 3]


class FakeEvaluator:
    def __init__(self, clients, slow, base_s=0.002):
        self.clients, self.slow, self.base_s = clients, slow, base_s
        self.http = types.SimpleNamespace()
        self._solo_servers = {g: types.SimpleNamespace(alive=lambda: True) for g in range(16)}
        self._solo_clients, self.lock, self.inflight, self.max_inflight = clients, threading.Lock(), 0, 0
    def clients_for(self, params): return self.clients
    def _serve_one(self, *a, **k): return "url"
    def _load_one(self, gpu, lora): pass
    def _rollout(self, request, url, job, written):
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        time.sleep(self.base_s * (50 if job[2] in self.slow else 1))
        with self.lock:
            self.inflight -= 1
        return "reply"
    def _grade(self, task_ids, jobs, replies, request): return {job: code(job) for job in jobs}


def recording(base):
    class Rec(base):
        """Records each candidate claim with the judged prefix at claim time; looks are not judged."""
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.claims = []
        def _seq_judge(self, pos):
            pass
        def steal(self, *a, **k):
            with self.changed:
                local = self.__dict__.setdefault("local", threading.local())
                local.depth = getattr(local, "depth", 0) + 1  # the pre-window bank path re-enters self.steal
                try:
                    claim = super().steal(*a, **k)
                finally:
                    local.depth -= 1
                if not local.depth and isinstance(claim, tuple) and len(claim) == 3 and claim[0] != NULL_MODEL:
                    self.claims.append((claim, min(self.next_result[claim[0], s] for s in range(self.samples))))
                return claim
    return Rec


def make(base, window, evaluator=None, n=N):
    os.environ["SN120_SEQ_CLAIM_WINDOW"] = str(window)
    params = types.SimpleNamespace(samples_per_task=SAMPLES, null_samples=1, eval_merged=False, eval_chunk_tasks=128,
                                   look_sizes=lambda n: (n,), kl_floor_on=False)
    ticket = types.SimpleNamespace(params=params, draw=types.SimpleNamespace(task_ids=tuple(f"t{i}" for i in range(n)), weights=None, round_seed="s"),
                                   parent=None, round_id="r", head=None, entries=(1,))
    runner = types.SimpleNamespace(settings=solo.SoloSettings(poll_s=0.005), evaluator=evaluator or FakeEvaluator(1, set()), clock=time.time)
    job = types.SimpleNamespace(decision=types.SimpleNamespace(preset=SEQ_PRESET))
    sched = recording(base)(runner, ticket, 0, job=job, bank=("P" * n,))
    sched.add_lora(0, types.SimpleNamespace(lora_hash=CAND, train_gpu=0))
    sched.training_finished()
    return sched


# ---- 1. window setting and predicate ----
for raw, want in ((None, 384), ("0", 0), ("-3", 0), ("1", 128), ("128", 128), ("1000", 1000), ("4000", 4000), ("99999", 4000), ("x", 384)):
    with mock.patch.dict(os.environ, {} if raw is None else {"SN120_SEQ_CLAIM_WINDOW": raw}, clear=False):
        if raw is None:
            os.environ.pop("SN120_SEQ_CLAIM_WINDOW", None)
        check(R.seq_claim_window() == want, f"SN120_SEQ_CLAIM_WINDOW={raw!r} -> {want}")
s = make(R.LiquidSoloScheduler, 128)
s.next_result[CAND, 0], s.next_result[CAND, 1] = 10, 7
check(s.claim_window == 128, "claim_window read once in __init__")
check(s._claim_allowed(CAND, 134) and not s._claim_allowed(CAND, 135), "allowed iff start < min-sample prefix (7) + W (128)")
check(s._claim_allowed(NULL_MODEL, 3999), "bank/null claims are never windowed")
s.claim_window = 0
check(s._claim_allowed(CAND, 3999), "W=0 allows everything")
check(make(R.LiquidSoloScheduler, 384).claim_window == 384, "default-style W=384 on a SEQ scheduler")

# ---- 2. steal: rollback, non-blocking sentinel, no hang on failure / drop ----
s = make(R.LiquidSoloScheduler, 128)
got = [s.steal(0, CAND) for _ in range(8)]
check([c[1] for c in got] == list(range(0, 128, 16)), "claims 0..127 in 16-task blocks (bank null fulfilled synchronously)")
check(s.steal(0, CAND, block=False) is R.WINDOWED and s.remaining[CAND] == 128, "start 128 >= 0+128: WINDOWED, remaining rolled back")
for i in range(16):
    for smp in range(SAMPLES):
        s.result(CAND, smp, i, "P")
check(s.steal(0, CAND, block=False) == (CAND, 128, 144), "prefix 16 opens the next block")
for event, label in ((lambda s: s.fail(RuntimeError("x")), "failure"), (lambda s: s.alive.discard(0), "candidate dropped"),
                     (lambda s: setattr(s, "cut", True), "cut / crown")):
    s = make(R.LiquidSoloScheduler, 128)
    while s.steal(0, CAND, block=False) is not R.WINDOWED:
        pass
    out = []
    t = threading.Thread(target=lambda: out.append(s.steal(0, CAND)), daemon=True)
    t.start(); time.sleep(0.1)
    blocked = t.is_alive()
    with s.changed:
        event(s); s.changed.notify_all()
    t.join(2)
    check(blocked and not t.is_alive() and out == [None], f"blocked steal returns None on {label}")

# ---- 3. W=0 is the unwindowed scheduler ----
def script(sched):
    rng, trace = random.Random(7), []
    while True:
        claim = sched.steal(0, CAND)
        trace.append((claim, dict(sched.remaining)))
        if claim is None:
            return trace
        for i in range(claim[1], claim[2]):
            if rng.random() < 0.7:
                for smp in range(SAMPLES):
                    sched.result(CAND, smp, i, "P")
new, old = make(R.LiquidSoloScheduler, 0), make(OLD.LiquidSoloScheduler, 0)
check(new.claim_window == 0, "SN120_SEQ_CLAIM_WINDOW=0 disables")
check(script(new) == script(old), "W=0: identical claim/remaining trace to the pre-window scheduler")


# ---- 4. threaded simulation with the real SoloWorker.run ----
SLOW = {i for i in range(N) if random.Random(i).random() < 0.05}

def simulate(base, window, workers=1, clients=64, gate=True, timeout=120):
    ev = FakeEvaluator(clients // workers, SLOW)
    sched = make(base, window, ev)
    ev._solo_scheduler = sched
    errors, threads = [], []
    def go(gpu):
        try:
            worker = solo.SoloWorker(ev, sched.ticket, sched.trained, 0, gpu)
            if gate and getattr(worker.scheduler, "claim_window", 0):
                R.SeqClaimGate(worker)
            worker.run(steal=sched.steal, result=sched.result, judge=sched.judge, alive=lambda: bool(sched.alive), deadline=0)
        except BaseException as e:
            errors.append(e)
    t0 = time.time()
    for gpu in range(workers):
        threads.append(threading.Thread(target=go, args=(gpu,), daemon=True)); threads[-1].start()
    for t in threads:
        t.join(max(0.1, timeout - (time.time() - t0)))
    return sched, ev, errors, [t for t in threads if t.is_alive()], time.time() - t0

expected = ["".join(code((CAND, smp, i)) for i in range(N)) for smp in range(SAMPLES)]
runs = {}
for label, base, window, workers in (("unwindowed (pre-window)", OLD.LiquidSoloScheduler, 0, 1), ("W=0", R.LiquidSoloScheduler, 0, 1),
                                     ("W=384, 1 worker x 64", R.LiquidSoloScheduler, 384, 1), ("W=128, 1 worker x 64", R.LiquidSoloScheduler, 128, 1),
                                     ("W=128, 4 workers x 16", R.LiquidSoloScheduler, 128, 4)):
    sched, ev, errors, hung, wall = simulate(base, window, workers)
    starts = [c[1] for c, _ in sched.claims]
    span = max((c[1] - p for c, p in sched.claims), default=0)
    print(f"  {label}: {wall:.1f}s, {len(sched.claims)} claims, max claim start - prefix = {span}, max in flight = {ev.max_inflight}")
    check(not hung and not errors, f"{label}: terminates ({errors[:1]})")
    check(starts == list(range(0, N, 16)) and all(c[2] == min(N, c[1] + 16) for c, _ in sched.claims),
          f"{label}: every task claimed exactly once, in order")
    if window:
        check(all(c[1] < p + window for c, p in sched.claims), f"{label}: no claim starts at or past prefix + {window}")
    check(list(sched.scored[0]) == expected, f"{label}: outcomes identical to the expected sequence")
    runs[label] = span
check(runs["unwindowed (pre-window)"] > 384, "control: without the window claims run far ahead of the prefix")

# ---- 5. the spec's blocking steal alone (no gate) deadlocks the worker loop ----
sched, ev, errors, hung, wall = simulate(R.LiquidSoloScheduler, 128, gate=False, timeout=3)
check(bool(hung) and sched.next_result[CAND, 0] < N, f"without SeqClaimGate the worker hangs in steal (prefix stuck at {sched.next_result[CAND, 0]})")
sched.fail(RuntimeError("release")); [t.join(5) for t in hung]

print("\n%d FAILED" % len(fails) if fails else "\nALL PASS")
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if fails else 0)
