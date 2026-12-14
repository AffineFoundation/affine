"""SN120 seq-record (Validator 2026-12-14): SEQ-Balanced seats must always write the sequential block and a SEQ status.

Bug: with kl_floor_on, gpu/solo.py SoloRunner._solo_run_round calls evaluator.close() (which sets
evaluator._solo_scheduler = None) before measure_kl, so LiquidSoloRunner's finally kept None, and
record_from_box fell back to judging.decide's legacy z > crown_bar status without a "sequential" block.

CPU only; no GPU, vLLM or network. Run from v2/: python -m pytest -q tests/test_seq_record.py
"""
from __future__ import annotations

import dataclasses
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

for _name in ("sympy", "latex2sympy2_extended", "math_verify", "math_verify.errors",
              "transformers", "torch", "safetensors", "safetensors.torch"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = mock.MagicMock(name=_name)

import pytest

from sn120_v2 import judging
from sn120_v2.irt import IRTSampler
from sn120_v2.liquid import decide
from sn120_v2.liquid import runner as runner_module
from sn120_v2.liquid.decide import SEQ_PRESET, seq_decision
from sn120_v2.liquid.runner import LiquidRunner, LiquidSoloRunner, LiquidSoloScheduler, contract_for
from sn120_v2.liquid.schema import DecisionSettings, Job, ResultRecord, VGpuLayout
from sn120_v2.replicate import Contract
from sn120_v2.types import NOT_RUN

runner_module.gpu_name = lambda device=None: "synthetic"

N = 4000
PRE = Path(runner_module.__file__).with_name("runner.py.pre-seqrecord")


# ----------------------------------------------------------------------------- builders

def seq_params(build, **changes):
    # As LiquidRunner.prepare builds self.local for SEQ: first look at SEQ_N_MIN, prod argmax gate z_crown 1.5.
    base = dict(n_tasks=N, looks=(decide.SEQ_N_MIN / N, 1.0), eval_chunk_tasks=128, crown_gate="argmax_symmetric",
                z_crown=1.5, anchor_n=0)
    return build.params(**(base | changes))


def make_job(build, batch: Path, ticket, preset=SEQ_PRESET):
    batch.write_bytes(b"synthetic")
    manifest = build.parent(ticket.head).manifest
    contract = Contract({"params": ticket.params.to_dict(), "head": manifest.to_dict()}, ticket.params, manifest)
    snapshot = dict(IRTSampler([f"t{i:03d}" for i in range(8)], build.params()).public_snapshot())
    sha = __import__("sn120_v2.canonical", fromlist=["sha256_hex"]).sha256_hex
    return Job(contract.doc, "synthetic-runner", "synthetic-miner", 0, 1, sha(batch.read_bytes()), str(batch),
               ticket.draw.round_seed, sha(b"block"), irt_snapshot=snapshot, decision=DecisionSettings(preset=preset),
               king_mode="own", vgpu=VGpuLayout())


def outcomes(n_run, wins, losses, *, base=100, n=N, lora_fill="P"):
    """One null and one LoRA string: ``wins`` tasks only the LoRA passes, ``losses`` only the null passes."""
    null = "P" * base + "F" * wins + "P" * losses
    lora = lora_fill * base + "P" * wins + "F" * losses
    null, lora = null + "F" * (n_run - len(null)), lora + "F" * (n_run - len(lora))
    pad = NOT_RUN * (n - n_run)
    return null + pad, lora + pad


def liquid_runner(build, tmp_path, ticket, *, preset=SEQ_PRESET, scheduler=None, kept=None, module=runner_module):
    job = make_job(build, tmp_path / "batch.json", ticket, preset)
    runner = module.LiquidRunner.__new__(module.LiquidRunner)
    runner.job, runner.ticket, runner.contract = job, ticket, contract_for(job)
    runner.params, runner.draw, runner.notes, runner.smoke_overrides = ticket.params, ticket.draw, [], {}
    runner.pool = None
    runner.built = SimpleNamespace(evaluator=SimpleNamespace(_solo_scheduler=scheduler))
    if kept is not None:
        runner._solo_runner = SimpleNamespace(last_scheduler=kept)
    return runner


def seq_scheduler(ticket, job, null=(), lora=()):
    scheduler = LiquidSoloScheduler(SimpleNamespace(), ticket, 10**9, job=job)
    assert scheduler.seq
    scheduler.null[:] = list(null)
    return scheduler


def score_of(ticket, null, lora):
    view = lambda text: text.rstrip(NOT_RUN)
    run = len(view(null))
    return judging.score_entry(ticket.draw.weights, (view(null),), (view(lora),), ticket.params, n_total=run)


def assert_roundtrip(record):
    from sn120_v2.canonical import canonical_json
    data = record.to_dict()
    assert "sequential" in data and data["sequential"]["preset"] == SEQ_PRESET
    again = ResultRecord.from_dict(data)
    assert again.to_dict() == data and canonical_json(again.to_dict()) == canonical_json(data)


@pytest.fixture
def seq_l(monkeypatch):
    def set_l(value):
        monkeypatch.setattr(decide, "SEQ_L", value)
        return value
    return set_l


# ----------------------------------------------------------------------------- (a) kl_floor_on scheduler loss

def test_kl_floor_close_keeps_round_scheduler(build, tmp_path, monkeypatch):
    from sn120_v2.gpu import solo
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    job = make_job(build, tmp_path / "batch.json", ticket)

    class Evaluator:
        _solo_scheduler = None
        def solo_worker(self, ticket, trained, deadline, gpu):
            raise AssertionError("not used")
        def build_merged(self, *args):
            raise AssertionError("not used")
        def close(self):
            # gpu/evaluator.py VGpuEvaluator.close(): "self._solo_scheduler = None"
            self._solo_scheduler = None

    created = []
    def prod_round(self, ticket):
        # gpu/solo.py SoloRunner._solo_run_round: scheduler = SoloScheduler(...); evaluator._solo_scheduler = scheduler;
        # ... outcome = scheduler.finish(); if params.kl_floor_on: self.evaluator.close(); measure_kl(...)
        scheduler = solo.SoloScheduler(self, ticket, 10**9)
        created.append(scheduler)
        self.evaluator._solo_scheduler = scheduler
        self.evaluator.close()
        return "box-result"
    monkeypatch.setattr(solo.SoloRunner, "_solo_run_round", prod_round)

    evaluator = Evaluator()
    solo_runner = LiquidSoloRunner.__new__(LiquidSoloRunner)
    solo_runner.evaluator, solo_runner.job = evaluator, job
    solo_runner._liquid_job, solo_runner._liquid_bank, solo_runner._liquid_pool = job, None, None
    solo_runner.last_scheduler = "stale scheduler of an earlier round"
    assert solo_runner._solo_run_round(ticket) == "box-result"
    assert evaluator._solo_scheduler is None  # closed, as in production
    assert len(created) == 1 and isinstance(created[0], LiquidSoloScheduler) and created[0].seq
    assert solo_runner.last_scheduler is created[0]
    assert solo.SoloScheduler is not None and solo.SoloScheduler.__name__ == "SoloScheduler"  # factory restored

    liquid = LiquidRunner.__new__(LiquidRunner)
    liquid.built, liquid._solo_runner = SimpleNamespace(evaluator=evaluator), solo_runner
    assert liquid._live_scheduler() is created[0]


def test_new_round_never_reuses_stale_scheduler(build, tmp_path, monkeypatch):
    from sn120_v2.errors import InfraError
    from sn120_v2.gpu import solo
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    job = make_job(build, tmp_path / "batch.json", ticket)
    def failing_round(self, ticket):
        raise InfraError("before any scheduler")
    monkeypatch.setattr(solo.SoloRunner, "_solo_run_round", failing_round)
    evaluator = SimpleNamespace(_solo_scheduler=None, solo_worker=lambda *a: None, build_merged=None)
    solo_runner = LiquidSoloRunner.__new__(LiquidSoloRunner)
    solo_runner.evaluator, solo_runner.job = evaluator, job
    solo_runner._liquid_job, solo_runner._liquid_bank, solo_runner._liquid_pool = job, None, None
    solo_runner.last_scheduler = object()
    with pytest.raises(InfraError):
        solo_runner._solo_run_round(ticket)
    assert solo_runner.last_scheduler is None


# ----------------------------------------------------------------------------- (b)-(f) record_from_box

def test_horizon_legacy_winner_but_seq_drop_is_lost(build, tmp_path, seq_l):
    seq_l(1.828)
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    null, lora = outcomes(N, 172, 140, base=1000)
    score = score_of(ticket, null, lora)
    assert score.z > 1.5 and score.reasons == ()  # the legacy gate crowns this row
    assert seq_decision(score, N).status == "drop"
    runner = liquid_runner(build, tmp_path, ticket)
    runner.built.evaluator._solo_scheduler = None  # closed by the KL path
    scheduler = seq_scheduler(ticket, runner.job, (null,))
    scheduler.seq_looks.append({"n": 256, "delta": 0.0, "se": 0.01, "z": 0.0, "ln_lambda": 0.0, "ln_fut": 0.0, "status": "continue"})
    runner._solo_runner = SimpleNamespace(last_scheduler=scheduler)
    record = runner.record_from_box(build.result(ticket, null, {0: lora}), "code", "image")
    assert record.status == "lost"
    assert record.reason.startswith("sequential horizon 4000 reached: ln Lambda") and "< 1.828" in record.reason
    assert "highest mean pass rate" not in record.reason
    assert record.stop_reason == record.reason and record.stopped_at_look == N
    info = record.sequential
    assert info["verdict"] == "drop" and info["stop_n"] == N and "scheduler_missing" not in info
    assert len(info["trajectory"]) == 2 and info["trajectory"][-1]["n"] == N and info["trajectory"][-1]["status"] == "drop"
    assert record.ln_lambda is not None and record.ln_lambda < 1.828
    assert_roundtrip(record)


def test_horizon_legacy_lost_and_seq_drop(build, tmp_path, seq_l):
    seq_l(1.828)
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    null, lora = outcomes(N, 160, 140, base=1000)
    score = score_of(ticket, null, lora)
    assert score.z < 1.5
    runner = liquid_runner(build, tmp_path, ticket)
    runner._solo_runner = SimpleNamespace(last_scheduler=seq_scheduler(ticket, runner.job, (null,)))
    record = runner.record_from_box(build.result(ticket, null, {0: lora}), "code", "image")
    assert record.status == "lost"
    assert record.reason.startswith("sequential horizon 4000 reached")
    assert record.sequential["verdict"] == "drop" and record.sequential["trajectory"]
    assert record.stopped_at_look == N


def test_prefix_seq_crown_overrides_legacy_z_bar(build, tmp_path, seq_l):
    seq_l(0.3)
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    null, lora = outcomes(512, 30, 20)
    decision = seq_decision(score_of(ticket, null, lora), N)
    assert decision.status == "win" and decision.n == 512
    runner = liquid_runner(build, tmp_path, ticket)
    scheduler = seq_scheduler(ticket, runner.job, (null,))
    scheduler.seq_win = decision
    scheduler.seq_looks += [{"n": 256, "status": "continue"}, {"n": 384, "status": "continue"},
                            {"n": 512, "z": decision.z, "ln_lambda": decision.ln_lambda, "status": "win"}]
    runner._solo_runner = SimpleNamespace(last_scheduler=scheduler)
    result = build.result(ticket, null, {0: lora}, stopped_at_limit=True)
    row = judging.decide([(ticket, result)]).entries[0]
    assert row.status == "lost" and row.reason.startswith("z ") and "is not above 1.5" in row.reason
    record = runner.record_from_box(result, "code", "image")
    assert record.status == "win"
    assert record.reason.startswith("sequential crown: ln Lambda") and "at 512 tasks" in record.reason
    assert record.sequential["verdict"] == "win" and record.sequential["stop_n"] == 512
    assert len(record.sequential["trajectory"]) == 3 and record.stopped_at_look == 512


def test_seq_crown_never_overrides_cap_gate(build, tmp_path, seq_l):
    seq_l(0.3)
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    null, lora = outcomes(512, 300, 0, base=200, lora_fill="C")  # 200/512 capped > cap_hit_floor 0.33
    score = score_of(ticket, null, lora)
    decision = seq_decision(score, N)
    assert decision.status == "win" and any(r.startswith("cap-hit rate") for r in score.reasons)
    runner = liquid_runner(build, tmp_path, ticket)
    scheduler = seq_scheduler(ticket, runner.job, (null,))
    scheduler.seq_win = decision
    runner._solo_runner = SimpleNamespace(last_scheduler=scheduler)
    record = runner.record_from_box(build.result(ticket, null, {0: lora}, stopped_at_limit=True), "code", "image")
    assert record.status == "lost" and "cap-hit rate" in record.reason
    assert not record.cap_hit["passed"]
    assert record.sequential["verdict"] == "win"  # the SEQ statistic is reported, the cap gate decides


def test_seq_crown_never_overrides_null_update(build, tmp_path, seq_l):
    seq_l(0.3)
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build, min_step_norm=1.0))  # artifact norm 0.1
    null, lora = outcomes(512, 60, 0)
    decision = seq_decision(score_of(ticket, null, lora), N)
    assert decision.status == "win"
    runner = liquid_runner(build, tmp_path, ticket)
    scheduler = seq_scheduler(ticket, runner.job, (null,))
    scheduler.seq_win = decision
    runner._solo_runner = SimpleNamespace(last_scheduler=scheduler)
    record = runner.record_from_box(build.result(ticket, null, {0: lora}, stopped_at_limit=True), "code", "image")
    assert record.status == "lost" and "min_step_norm" in record.reason


def test_crown_bar_only_signal(build):
    params = seq_params(build)
    score = SimpleNamespace(z=1.2345, delta=0.01, reasons=("z 1.234 is not above 1.5",))
    row = lambda status, reason, s=score: SimpleNamespace(status=status, reason=reason, score=s)
    assert LiquidRunner._crown_bar_only(row("lost", "z 1.234 is not above 1.5"), params)
    assert not LiquidRunner._crown_bar_only(row("lost", "behaviour KL 0.3 nats/token is above max_kl_tok 0.2"), params)
    assert not LiquidRunner._crown_bar_only(row("null_update", "z 1.234 is not above 1.5"), params)
    capped = SimpleNamespace(z=1.2345, delta=0.01, reasons=("z 1.234 is not above 1.5", "cap-hit rate 0.4000 is above 0.3300"))
    assert not LiquidRunner._crown_bar_only(row("lost", "; ".join(capped.reasons), capped), params)
    assert not LiquidRunner._crown_bar_only(row("lost", "another LoRA had a higher delta",
                                                SimpleNamespace(z=2.0, delta=0.01, reasons=())), params)


def test_scheduler_missing_still_writes_block_and_seq_status(build, tmp_path, seq_l):
    seq_l(1.828)
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    null, lora = outcomes(N, 172, 140, base=1000)
    runner = liquid_runner(build, tmp_path, ticket)  # no evaluator scheduler, no _solo_runner
    assert runner._live_scheduler() is None
    record = runner.record_from_box(build.result(ticket, null, {0: lora}), "code", "image")
    assert record.status == "lost" and record.reason.startswith("sequential horizon 4000 reached")
    info = record.sequential
    assert info["scheduler_missing"] is True and info["verdict"] == "drop"
    assert len(info["trajectory"]) == 1 and info["trajectory"][0]["n"] == N
    assert_roundtrip(record)

    seq_l(0.5)  # the same horizon score now crowns: a SEQ win at n = 4000
    record = runner.record_from_box(build.result(ticket, null, {0: lora}), "code", "image")
    assert record.status == "win" and record.reason.startswith("sequential crown")
    assert record.sequential["scheduler_missing"] is True and record.sequential["verdict"] == "win"


def test_scheduler_missing_prefix_is_never_a_win(build, tmp_path, seq_l):
    seq_l(0.3)
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    null, lora = outcomes(512, 120, 0)  # legacy prefix winner
    runner = liquid_runner(build, tmp_path, ticket)
    result = build.result(ticket, null, {0: lora}, stopped_at_limit=True)
    assert judging.decide([(ticket, result)]).entries[0].status == "winner"
    record = runner.record_from_box(result, "code", "image")
    assert record.status == "lost" and record.reason == "sequential test did not crown"
    assert record.sequential["scheduler_missing"] is True and record.sequential["verdict"] == ""


# ----------------------------------------------------------------------------- (g) prod is unchanged

def _pre_module():
    if not PRE.exists():
        pytest.skip("runner.py.pre-seqrecord is not present")
    name = "sn120_v2.liquid._runner_pre_seqrecord"
    if name not in sys.modules:
        loader = importlib.machinery.SourceFileLoader(name, str(PRE))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        loader.exec_module(module)
        module.gpu_name = lambda device=None: "synthetic"
    return sys.modules[name]


@pytest.mark.parametrize("wins,losses,with_scheduler", [(172, 140, False), (172, 140, True), (160, 140, False), (100, 140, True)])
def test_prod_preset_record_unchanged(build, tmp_path, wins, losses, with_scheduler):
    old = _pre_module()
    ticket = build.ticket(n_entries=1, n_tasks=N, params=seq_params(build))
    null, lora = outcomes(N, wins, losses, base=1000)
    records = []
    for module in (runner_module, old):
        runner = liquid_runner(build, tmp_path, ticket, preset="prod", module=module)
        if with_scheduler:
            runner._solo_runner = SimpleNamespace(last_scheduler=module.LiquidSoloScheduler(SimpleNamespace(), ticket, 10**9, job=runner.job))
        records.append(runner.record_from_box(build.result(ticket, null, {0: lora}), "code", "image"))
    new, before = records
    assert new.to_dict() == before.to_dict()
    assert "sequential" not in new.to_dict() and new.ln_lambda is None
