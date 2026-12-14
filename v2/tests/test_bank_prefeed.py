"""King-bank prefeed tests for LiquidSoloScheduler and the real SoloWorker.

Run standalone: python3 test_bank_prefeed.py [V2_DIR]
or under pytest from this directory. V2_DIR defaults to the live v2 tree.
"""
import os
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
V2 = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else Path("/home/bb/aff145-live/work/v2")
_TMP = tempfile.mkdtemp(prefix="bank-prefeed-")
shutil.copytree(V2 / "sn120_v2", Path(_TMP) / "sn120_v2")
for src, dst in (("runner.py", "liquid/runner.py"), ("runner.py.pre-prefeed", "liquid/runner_old.py"),
                 ("decide.py", "liquid/decide.py"), ("solo.py", "gpu/solo.py")):
    shutil.copy(HERE / src, Path(_TMP) / "sn120_v2" / dst)
sys.path.insert(0, _TMP)
for name in ("sympy", "latex2sympy2_extended", "math_verify", "math_verify.errors",
             "transformers", "torch", "safetensors", "safetensors.torch"):
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = mock.MagicMock(name=name)

from sn120_v2.errors import InfraError
from sn120_v2.gpu import solo
from sn120_v2.liquid import runner as R, runner_old as OLD
from sn120_v2.liquid.decide import SEQ_PRESET, seq_decision
from sn120_v2.types import NULL_MODEL

N, SAMPLES, CAND = 4000, 2, "cand"
solo.EvalRequest = lambda round_id, head, loras, task_ids, *a, **k: types.SimpleNamespace(task_ids=task_ids)


def make(base=R.LiquidSoloScheduler, bank=None, n=N, evaluator=None):
    bank = ("P" * n,) * 2 if bank is None else bank
    params = types.SimpleNamespace(
        samples_per_task=SAMPLES, null_samples=len(bank), eval_merged=True,
        eval_chunk_tasks=16, look_sizes=lambda size: (size,),
        min_scored_tasks=1, crown_gate="argmax_symmetric", crown_bar=1.5,
        sprt=False, z_bar=1.5, cap_hit_floor=1.0, cap_hit_margin=0.0,
    )
    ticket = types.SimpleNamespace(
        params=params, parent=None, round_id="r", head=None, entries=(1,),
        draw=types.SimpleNamespace(task_ids=tuple(f"t{i}" for i in range(n)),
                                   weights=(1.0,) * n, round_seed="s"),
    )
    if evaluator is None:
        evaluator = types.SimpleNamespace(http=types.SimpleNamespace())
    runner = types.SimpleNamespace(settings=solo.SoloSettings(poll_s=0.001),
                                   evaluator=evaluator, clock=time.time)
    job = types.SimpleNamespace(decision=types.SimpleNamespace(preset=SEQ_PRESET))
    scheduler = base(runner, ticket, 0, job=job, bank=bank)
    tested = types.SimpleNamespace(path=Path(_TMP), base_hash="base", kernel="")
    scheduler.add_lora(0, types.SimpleNamespace(lora_hash=CAND, train_gpu=0), tested=tested)
    scheduler.training_finished()
    return scheduler


def candidate_code(index, sample, pattern):
    if pattern == "bad":
        return "F" if (index * 17 + sample * 11) % 100 < 35 else "P"
    if pattern == "crown":
        # Against an all-F bank, a sparse deterministic failure creates the
        # nonzero paired variance needed for an early crown at the second look.
        return "F" if index in (256 + sample, 256 + 2 * sample) else "P"
    # Against a bank failing even/odd tasks in samples 0/1, these opposite
    # outcomes give zero mean paired delta with nonzero variance at every look.
    return "F" if index % 2 != sample else "P"
    return "F" if index % 128 in (17 + sample, 81 + sample, 127 + sample) else "P"


def feed_candidate(scheduler, pattern, n=N):
    for index in range(n):
        for sample in range(SAMPLES):
            scheduler.result(CAND, sample, index, candidate_code(index, sample, pattern))


def old_order(pattern, bank):
    scheduler = make(OLD.LiquidSoloScheduler, bank)
    feed_candidate(scheduler, pattern)
    # The old worker can continue claiming the bank even though the worker's
    # run loop exits after a retrospective drop; permit those king claims here.
    scheduler.failure = None
    scheduler.remaining[CAND] = scheduler.n
    while True:
        claim = scheduler.steal(0, CAND, CAND)
        if claim is None:
            break
        assert claim[0] == NULL_MODEL, claim
    return scheduler


def new_order(pattern, bank):
    scheduler = make(R.LiquidSoloScheduler, bank)
    assert scheduler.steal(0, CAND, CAND) == (CAND, 0, 16)
    feed_candidate(scheduler, pattern)
    return scheduler


def decision_tuple(decision):
    return None if decision is None else (decision.status, decision.n, decision.z,
                                         decision.delta, decision.se, decision.ln_fut)


def test_first_steal_prefeeds_and_preserves_candidate_claims():
    scheduler = make()
    started = time.monotonic()
    claims = [scheduler.steal(0, CAND, CAND) for _ in range(8)]
    elapsed = time.monotonic() - started
    assert claims == [(CAND, start, start + 16) for start in range(0, 128, 16)]
    assert [len(text) for text in scheduler.null] == [N, N]
    assert scheduler.remaining[NULL_MODEL] == N
    assert not scheduler.buffered
    assert elapsed < 2.0, f"prefeed took {elapsed:.3f}s"


def test_bad_candidate_matches_old_order_and_stops_early():
    old = old_order("bad", ("P" * N,) * 2)
    new = new_order("bad", ("P" * N,) * 2)
    assert isinstance(new.failure, InfraError)
    assert "liquid sequential futility stop" in str(new.failure)
    assert new.stop_decision.status == "drop"
    assert new.stop_decision.n >= 256 and new.stop_decision.n % 128 == 0
    assert decision_tuple(new.stop_decision) == decision_tuple(old.stop_decision)
    assert new.seq_looks == old.seq_looks
    assert all(row["status"] == "continue" for row in new.seq_looks[:-1])


def test_crown_matches_old_order():
    bank = ("F" * N,) * 2
    old = old_order("crown", bank)
    new = new_order("crown", bank)
    assert new.seq_win is not None and new.stop_decision.status == "win"
    assert decision_tuple(new.stop_decision) == decision_tuple(old.stop_decision)
    assert new.seq_looks == old.seq_looks
    assert new.cut and new.failure is None


def test_never_crossing_candidate_has_identical_trajectory():
    bank = tuple("".join("F" if i % 2 == sample else "P" for i in range(N)) for sample in range(2))
    old = old_order("even", bank)
    new = new_order("even", bank)
    assert new.stop_decision is None and old.stop_decision is None
    assert new.seq_looks == old.seq_looks
    # The final horizon decision is deliberately made by record_from_box after sealing.
    score = R.judging.score_entry(new.draw.weights, new.null, new.scored[0], new.params)
    assert seq_decision(score, N).n == N


class LazyBank:
    def __init__(self, texts):
        self.texts, self.iterations = texts, 0

    def __len__(self):
        return len(self.texts)

    def __iter__(self):
        self.iterations += 1
        return iter(self.texts)


def test_lazy_bank_load_errors_propagate_from_first_steal():
    class BrokenBank:
        def __iter__(self):
            raise R.ConfigError("bad lazy bank")
        def __len__(self):
            return 2
    scheduler = make(bank=BrokenBank())
    try:
        scheduler.steal(0, CAND, CAND)
    except R.ConfigError as exc:
        assert str(exc) == "bad lazy bank"
    else:
        raise AssertionError("lazy bank load error did not propagate")


def test_k2_k8_and_lazy_iterable_banks():
    for k in (2, 8):
        bank = LazyBank(tuple("P" * N for _ in range(k)))
        scheduler = make(bank=bank)
        started = time.monotonic()
        assert scheduler.steal(0, CAND, CAND) == (CAND, 0, 16)
        assert len(scheduler.null) == k
        assert all(text == "P" * N for text in scheduler.null)
        assert scheduler.remaining[NULL_MODEL] == N
        assert bank.iterations == 1
        assert time.monotonic() - started < 2.0
        # A second claim must neither iterate nor feed the bank again.
        assert scheduler.steal(0, CAND, CAND) == (CAND, 16, 32)
        assert bank.iterations == 1


class FakeEvaluator:
    def __init__(self):
        self.clients = 32
        self._solo_clients = self.clients
        self._solo_servers = {0: types.SimpleNamespace(alive=lambda: True)}
        self.http = types.SimpleNamespace()
        self.started = set()
        self.lock = threading.Lock()

    def clients_for(self, params):
        return self.clients

    def _serve_one(self, *args, **kwargs):
        return "url"

    def _load_one(self, gpu, lora):
        pass

    def _rollout(self, request, url, job, written):
        with self.lock:
            self.started.add(job)
        time.sleep(0.0005)
        return "reply"

    def _grade(self, task_ids, jobs, replies, request):
        return {job: candidate_code(job[2], job[1], "bad") for job in jobs}


def test_threaded_worker_stops_near_futility_prefix():
    evaluator = FakeEvaluator()
    scheduler = make(evaluator=evaluator)
    evaluator._solo_scheduler = scheduler
    worker = solo.SoloWorker(evaluator, scheduler.ticket, scheduler.trained, 0, 0)
    R.SeqClaimGate(worker)
    errors = []

    def run():
        try:
            worker.run(steal=scheduler.steal, result=scheduler.result, judge=scheduler.judge,
                       alive=lambda: bool(scheduler.alive), deadline=0)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(30)
    assert not thread.is_alive(), "worker did not stop after futility"
    assert not errors
    assert scheduler.stop_decision is not None and scheduler.stop_decision.status == "drop"
    rollout_tasks = {index for model, sample, index in evaluator.started if model == CAND}
    limit = scheduler.stop_decision.n + scheduler.claim_window + 16
    assert len(rollout_tasks) < N
    assert len(rollout_tasks) <= limit, (len(rollout_tasks), limit)
    assert len(rollout_tasks) < N


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in list(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print("PASS", name, flush=True)
        except BaseException as exc:
            import traceback
            failed.append((name, exc))
            print("FAIL", name, repr(exc), flush=True)
            traceback.print_exc()
    shutil.rmtree(_TMP, ignore_errors=True)
    print(f"\n{len(tests) - len(failed)} passed, {len(failed)} failed")
    sys.exit(bool(failed))
