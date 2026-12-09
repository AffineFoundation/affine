"""CPU lifecycle fakes for the pod runner; no GPU or external service is used."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import canonical_json, digest, sha256_hex
from sn120_v2.irt import IRTSampler
from sn120_v2.liquid.pooled import PoolIdentity, PoolSnapshot, pooled_score_tasks
from sn120_v2.liquid.runner import (BankSoloWorker, LiquidRunner, LiquidSoloRunner, PooledSoloScheduler,
                                    PodKingPool, PooledSoloWorker, contract_for, draw_for_job, failure_record, king_bank)
from sn120_v2.liquid.pooled import reorder_draw
from sn120_v2.liquid import runner as runner_module
from sn120_v2.liquid.schema import DecisionSettings, Job, VGpuLayout

runner_module.gpu_name = lambda device=None: "synthetic"
from sn120_v2.replicate import Contract
from sn120_v2.types import Entry, FrozenBatch, HeadManifest, Registration, RoundTicket, NULL_MODEL


def test_pooled_worker_records_challenger_and_king_results_without_worker_job(build, tmp_path):
    """The worker has no .job: both result branches use its scheduler's job."""
    ticket = build.ticket(n_entries=1, n_tasks=1, params=build.params(
        n_tasks=1, n_gpus=1, looks=(1.0,), eval_chunk_tasks=1, null_samples_per_task=1, anchor_n=0))
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                              king_mode="pooled", task_schedule=ticket.draw.task_ids,
                              pod_id="pod-a", vllm_version="v")
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    pool = PodKingPool(job, tmp_path / "work", identity, exchange=None)
    pool.gpu_name = "synthetic"
    scheduler = SimpleNamespace(job=job, pool_store=pool)
    released = []

    class Evaluator:
        _solo_scheduler = scheduler

        def clients_for(self, params):
            return 1

        _rollout = lambda self, request, url, job, written: None

    worker = PooledSoloWorker(Evaluator(), ticket, {}, 1000, 0)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(runner_module.SoloWorker, "run", lambda self, **callbacks: (
            callbacks["result"]("challenger", 0, 0, "P"),
            callbacks["result"](NULL_MODEL, 0, 0, "P"),
        ))
        worker.run(steal=lambda *args: None, result=lambda *args: released.append(args),
                   judge=lambda *args: None, alive=lambda: True, deadline=lambda: 1000)
    assert not hasattr(worker, "job")
    assert released == [("challenger", 0, 0, "P"), (NULL_MODEL, 0, 0, "P")]
    assert {(row.task_id, row.source) for row in pool.rows.values()} == {
        (ticket.draw.task_ids[0], "crown"), (ticket.draw.task_ids[0], "local")}


def test_pooled_record_has_no_fabricated_null_or_cap_pass(build, tmp_path):
    from sn120_v2.liquid.pooled import PoolSample, pooled_score_tasks
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2, anchor_n=0))
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                              king_mode="pooled", pod_id="pod-a", vllm_version="v",
                              task_schedule=ticket.draw.task_ids)
    runner = LiquidRunner.__new__(LiquidRunner)
    runner.job, runner.ticket, runner.contract = job, ticket, contract_for(job)
    runner.params, runner.draw, runner.notes = ticket.params, ticket.draw, []
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    rows = [PoolSample(task, sample, 1.0, 10, False, identity.head_hash,
                       identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                       pod, f"{pod}-{sample}", identity.weights_sha256)
            for task in ticket.draw.task_ids for pod in ("pod-b", "pod-c") for sample in range(4)]
    score = pooled_score_tasks(ticket.draw.task_ids, (1.0,) * 8, rows, z_crown=1.5)
    scheduler = SimpleNamespace(pool_score=score, pool_snapshot_sha256="d" * 64,
                                pool_n_king=score.n_king, pool_excluded=(), pool_metadata={},
                                pool_rerun=False, pool_store=SimpleNamespace(identity=identity,
                                refresh=lambda: SimpleNamespace(), eligible=lambda snapshot: rows))
    runner.built = SimpleNamespace(evaluator=SimpleNamespace(_solo_scheduler=scheduler))
    original = PooledSoloScheduler
    try:
        runner_module.PooledSoloScheduler = SimpleNamespace
        record = runner.record_from_box(build.result(ticket, ("P" * 8, "P" * 8), {0: "P" * 8}), "code", "image")
    finally:
        runner_module.PooledSoloScheduler = original
    assert record.null_outcomes == ()
    assert record.cap_hit["passed"] and record.cap_hit["null_rate"] == 0.0


def test_pooled_local_only_first_look_continue_and_drop(build, tmp_path, monkeypatch):
    """Drive the real solo lifecycle through a local-only, 500-task first look."""
    from sn120_v2.errors import InfraError

    monkeypatch.setattr(runner_module.SoloRunner, "_close_resources", lambda self: None)
    first_scores = []
    scored = pooled_score_tasks

    def observed_score(task_ids, *args, **kwargs):
        result = scored(task_ids, *args, **kwargs)
        if len(task_ids) == 500:
            first_scores.append((outcome, result))
        return result

    monkeypatch.setattr(runner_module, "pooled_score_tasks", observed_score)
    for outcome in ("continue", "drop"):
        ticket = build.ticket(n_entries=1, n_tasks=2000, params=build.params(
            n_tasks=2000, n_gpus=1, looks=(0.25, 0.5, 1.0), eval_chunk_tasks=500,
            min_scored_tasks=500, null_samples_per_task=2, crown_gate="field_median", anchor_n=0))
        batch_path = tmp_path / f"batch-{outcome}.json"
        batch_path.write_bytes(b"synthetic")
        job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                                  king_mode="own", task_schedule=ticket.draw.task_ids,
                                  pod_id="pod-a", vllm_version="v", king_pool_estimator="cluster")
        artifact = build.artifact(ticket.head, ticket.entries[0], ticket.params)
        identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
        pool = PodKingPool(job, tmp_path / outcome, identity, exchange=None)

        class Evaluator:
            http = None
            _solo_servers = {0: SimpleNamespace(alive=lambda: True)}

            def _serve_one(self, head, params, table, gpu, model=NULL_MODEL, base_dir=None):
                return "synthetic"

            def solo_worker(self, ticket, trained, deadline, gpu):
                class Worker:
                    def run(self, **callbacks):
                        for index in range(500):
                            code = "P" if outcome == "continue" or index % 2 else "F"
                            pool.append([pool.row(ticket.draw.task_ids[index], sample, code, 10)
                                         for sample in range(ticket.params.null_samples)])
                            for sample in range(ticket.params.null_samples):
                                callbacks["result"](NULL_MODEL, sample, index, "P")
                        limit = 2000 if outcome == "continue" else 500
                        for index in range(limit):
                            callbacks["result"](artifact.lora_hash, 0, index,
                                                "P" if outcome == "continue" else "F")
                        if outcome == "drop":
                            assert runner.evaluator._solo_scheduler.stop_decision is not None
                            raise InfraError("liquid pooled futility stop")
                        while (claim := callbacks["steal"](gpu, artifact.lora_hash, artifact.lora_hash)) is not None:
                            model, start, stop = claim
                            for index in range(start, stop):
                                if model == NULL_MODEL:
                                    pool.append([pool.row(ticket.draw.task_ids[index], sample, "P", 10)
                                                 for sample in range(ticket.params.null_samples)])
                                    for sample in range(ticket.params.null_samples):
                                        callbacks["result"](model, sample, index, "P")
                                else:
                                    callbacks["result"](model, 0, index, "P")
                return Worker()

            def clients_for(self, params):
                return 1

            def close(self):
                pass

            def build_merged(self, *args):
                return SimpleNamespace(path=tmp_path, base_hash="d" * 64, kernel="")

        class Trainer:
            def train(self, request):
                return artifact

            def close(self):
                pass

        runner = LiquidSoloRunner(Trainer(), Evaluator(), lambda: 1000, build.image)
        runner._liquid_job, runner._liquid_bank, runner._liquid_pool = job, None, pool
        try:
            runner.run(ticket)
        except InfraError as exc:
            assert outcome == "drop" and str(exc) == "liquid pooled futility stop"
            assert runner.evaluator._solo_scheduler.stop_decision.n == 500
        else:
            assert outcome == "continue"
        scheduler = runner.evaluator._solo_scheduler
        assert isinstance(scheduler, PooledSoloScheduler)
        assert scheduler.pool_score is not None
        assert scheduler.pool_score.n == (2000 if outcome == "continue" else 500)
    assert [score.n for _, score in first_scores] == [500, 500]
    assert first_scores[1][1].delta < 0 and first_scores[1][1].se > 0


def test_pooled_local_only_drop_builds_early_record(build, tmp_path, monkeypatch):
    """A local king cannot require network K/two-pod coverage at the final look."""
    from sn120_v2.errors import InfraError
    from sn120_v2.liquid.pooled import PoolSample

    ticket = build.ticket(n_entries=1, n_tasks=2000, params=build.params(
        n_tasks=2000, n_gpus=1, looks=(0.25, 1.0), eval_chunk_tasks=500,
        min_scored_tasks=500, null_samples_per_task=2, crown_gate="field_median"))
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                              king_mode="own", task_schedule=ticket.draw.task_ids,
                              pod_id="pod-a", vllm_version="v", king_pool_estimator="bernoulli")
    # The early-record regression uses the opt-in diagnostic estimator; the
    # full lifecycle above exercises the default production cluster estimator.
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    pool = PodKingPool(job, tmp_path, identity, exchange=None)
    pool.append([PoolSample(task, sample, 1.0, 10, False, identity.head_hash,
                            identity.sampling_params_digest, identity.vllm_version,
                            identity.image_digest, "pod-a", job.runner_id,
                            identity.weights_sha256)
                 for task in ticket.draw.task_ids for sample in range(2)])
    runner = LiquidRunner.__new__(LiquidRunner)
    runner.job, runner.ticket, runner.contract = job, ticket, contract_for(job)
    runner.params, runner.draw, runner.notes = ticket.params, ticket.draw, []
    runner.smoke_overrides = {}
    runner.gpu_name = "synthetic"
    runner.pool = pool
    runner.clock = lambda: 1000
    runner.work = tmp_path
    runner.prepare = lambda: ("image", "code")
    runner.local = ticket.params
    scheduler = PooledSoloScheduler(SimpleNamespace(settings=SimpleNamespace(poll_s=0.01),
                                                   evaluator=SimpleNamespace(http=None)),
                                    ticket, 1000, job=job, pool_store=pool)
    scheduler.add_lora(0, SimpleNamespace(lora_hash="candidate"),
                       tested=SimpleNamespace(path=tmp_path))
    scheduler.null[:] = ["P" * 2000] * 2
    scheduler.scored[0][:] = ["F" * 2000]
    scheduler.judge(0, 0)
    runner.built = SimpleNamespace(evaluator=SimpleNamespace(_solo_scheduler=scheduler),
                                   trainer=SimpleNamespace())

    class Solo:
        def __init__(self, trainer, evaluator, clock, image):
            pass

        def run(self, ticket):
            raise InfraError("liquid pooled futility stop")

    original = runner_module.LiquidSoloRunner
    runner_module.LiquidSoloRunner = Solo
    try:
        record = runner.run()
    finally:
        runner_module.LiquidSoloRunner = original
    assert record.status == "no_decision" and record.n == 500
    assert record.king_pool_n_king == (2,) * 500

def test_pooled_final_waits_for_k_two_pod_coverage(build, tmp_path):
    from sn120_v2.errors import InfraError
    from sn120_v2.gpu.solo import SoloSettings
    from sn120_v2.liquid.pooled import PoolSample
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                              king_mode="pooled", task_schedule=tuple(f"t{i:03d}" for i in range(8)),
                              pod_id="pod-a", vllm_version="v")
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2))
    owner = SimpleNamespace(settings=SoloSettings(steal_block_tasks=8), evaluator=SimpleNamespace(http=None))
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    peers = [PoolSample(task, sample, 1.0, 10, False, identity.head_hash,
                        identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                        "pod-b", f"pod-b-{sample}", identity.weights_sha256)
             for task in ticket.draw.task_ids for sample in range(8)]
    pool = PodKingPool(job, tmp_path, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, tuple(peers)))
    pool.gpu_name = "synthetic"
    scheduler = PooledSoloScheduler(owner, ticket, 1000, job=job, pool_store=pool)
    scheduler.alive.add(0)
    scheduler.training_done = True
    scheduler.add_lora(0, SimpleNamespace(lora_hash="candidate"), tested=SimpleNamespace(path=tmp_path))
    scheduler.scored[0][:] = ["P" * 8]
    scheduler.judge(0, 0)
    assert (0, 8) not in scheduler.judged
    assert scheduler.steal(0, NULL_MODEL, NULL_MODEL) == (NULL_MODEL, 0, 1)
    scheduler.deadline_cut()
    with pytest.raises(InfraError, match="pooled scoring reached the time limit"):
        scheduler.finish()
    scheduler.cut = False
    peers.extend(dataclasses.replace(row, sample_idx=row.sample_idx + 8, pod_id="pod-c",
                                     runner_id=f"pod-c-{row.sample_idx}") for row in list(peers))
    scheduler.judge(0, 0)
    assert (0, 8) in scheduler.judged
    assert scheduler.pool_score.n == 8 and scheduler.pool_score.n_king == (16,) * 8


def test_pooled_local_rows_survive_restart(build, tmp_path):
    (tmp_path / "batch.json").write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, tmp_path / "batch.json"), decision=DecisionSettings(preset="pooled"),
                              king_mode="pooled", task_schedule=("t000",), pod_id="pod-a", vllm_version="v")
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    work = tmp_path / "work"
    pool = PodKingPool(job, work, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, ()))
    pool.gpu_name = "synthetic"
    pool.append([pool.row("t000", 0, "P", 12)])
    restarted = PodKingPool(job, work, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, ()))
    restarted.gpu_name = "synthetic"
    from sn120_v2.liquid.pooled import merge_jsonl
    recovered = merge_jsonl((work / "king_pool" / identity.head_hash).glob("*.jsonl"), identity)
    restarted.append(recovered)
    assert restarted.local_sample_count("t000") == 1
    assert len(restarted.rows) == 1


def test_pooled_claims_skip_covered_tasks_without_local_king_samples(build, tmp_path):
    from sn120_v2.liquid.runner import PooledSoloScheduler
    from sn120_v2.gpu.solo import SoloSettings
    from sn120_v2.liquid.pooled import PoolSample
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                              king_mode="pooled", task_schedule=tuple(f"t{i:03d}" for i in range(8)),
                              pod_id="pod-a", vllm_version="v")
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2))
    runner = SimpleNamespace(settings=SoloSettings(steal_block_tasks=8), evaluator=SimpleNamespace(http=None))
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    exchanges = []

    def exchange(rows):
        exchanges.append(rows)
        return PoolSnapshot(identity.head_hash, tuple(pool.rows.values()))
    pool = PodKingPool(job, tmp_path, identity, exchange=exchange)
    pool.gpu_name = "synthetic"
    pool.stripe = 0
    scheduler = PooledSoloScheduler(runner, ticket, 1000, job=job, pool_store=pool)
    scheduler.confirmation_needed = True
    scheduler.training_done = True
    assert scheduler.steal(0, NULL_MODEL, NULL_MODEL) == (NULL_MODEL, 0, 1)
    scheduler.seen_results[NULL_MODEL, 0, 0] = "P"
    scheduler.seen_results[NULL_MODEL, 1, 0] = "P"
    scheduler.remaining[NULL_MODEL] = 1
    # Mark another seat's sampled task covered without sampling it locally.
    task = ticket.draw.task_ids[1]
    rows = [PoolSample(task, sample, 1.0, 10, False, identity.head_hash, identity.sampling_params_digest,
                       identity.vllm_version, identity.image_digest, f"pod-{pod}", f"runner-{pod}-{sample}",
                       identity.weights_sha256, "merged")
            for pod, offset in (("b", 0), ("c", 4)) for sample in range(offset, offset + 4)]
    pool.rows.update({(item.task_id, item.sample_idx, item.pod_id): item for item in rows})
    claim = scheduler.steal(0, NULL_MODEL, NULL_MODEL)
    assert claim == (NULL_MODEL, 2, 3)
    assert scheduler.steal(0, NULL_MODEL, NULL_MODEL)[1] == 3
    assert pool.local_sample_count(task) == 0
    assert not pool.rows.keys() & {(task, 0, "local"), (task, 1, "local")}


def test_candidate_slot_helps_uncovered_king_after_challenger_finishes(build, tmp_path):
    from sn120_v2.liquid.runner import PooledSoloScheduler
    from sn120_v2.gpu.solo import SoloSettings
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                              king_mode="pooled", task_schedule=tuple(f"t{i:03d}" for i in range(8)),
                              pod_id="pod-a", vllm_version="v")
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2, eval_merged=True))
    artifact = SimpleNamespace(lora_hash="4" * 64)
    runner = SimpleNamespace(settings=SoloSettings(steal_block_tasks=8), evaluator=SimpleNamespace(http=None))
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    pool = PodKingPool(job, tmp_path, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, ()))
    pool.gpu_name = "synthetic"
    pool.stripe = 0
    scheduler = PooledSoloScheduler(runner, ticket, 1000, job=job, pool_store=pool)
    scheduler.alive.add(0)
    scheduler.add_lora(0, artifact, tested=SimpleNamespace(path=tmp_path))
    scheduler.training_finished()
    owner = artifact.lora_hash
    assert scheduler.steal(0, owner, owner) == (owner, 0, 8)
    scheduler.remaining[owner] = 8
    scheduler.scored[0][:] = ["P" * 7]
    # The candidate-bound worker parks a king claim until its own work is done.
    assert scheduler.steal(0, owner, owner) is None
    scheduler.scored[0][:] = ["P" * 8]
    assert scheduler.steal(0, owner, owner) == (NULL_MODEL, 0, 1)
    scheduler.remaining[NULL_MODEL] = 1
    assert scheduler.steal(0, owner, owner) == (NULL_MODEL, 1, 2)


def test_pooled_pair_score_uses_peers_when_this_seat_has_no_king(build, tmp_path):
    from sn120_v2.liquid.runner import PooledSoloScheduler
    from sn120_v2.gpu.solo import SoloSettings
    from sn120_v2.liquid.pooled import PoolSample
    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch_path), decision=DecisionSettings(preset="pooled"),
                              king_mode="pooled", task_schedule=tuple(f"t{i:03d}" for i in range(8)),
                              pod_id="pod-a", vllm_version="v")
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2, anchor_n=0))
    runner = SimpleNamespace(settings=SoloSettings(), evaluator=SimpleNamespace(http=None))
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    peer_rows = tuple(PoolSample(task, sample, float(index % 2), 10, False, identity.head_hash,
                                 identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                                 pod, f"{pod}-{sample}", identity.weights_sha256)
                      for index, task in enumerate(ticket.draw.task_ids)
                      for pod, offset in (("pod-b", 0), ("pod-c", 4)) for sample in range(offset, offset + 4))
    pool = PodKingPool(job, tmp_path, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, peer_rows))
    pool.gpu_name = "synthetic"
    pool.stripe = 0
    scheduler = PooledSoloScheduler(runner, ticket, 1000, job=job, pool_store=pool)
    scheduler.alive.add(0)
    scheduler.training_done = True
    scheduler.add_lora(0, ticket.entries[0].lora if hasattr(ticket.entries[0], "lora") else SimpleNamespace(lora_hash="candidate"), tested=SimpleNamespace(path=tmp_path))
    scheduler.scored[0][:] = ["P" * 8]
    scheduler.judge(0, 0)
    assert scheduler.pool_score is not None
    assert scheduler.pool_score.n == len(ticket.draw.task_ids)
    assert scheduler.pool_score.n_king == (8,) * 8
    assert not pool.rows


def test_pooled_runner_does_not_prewarm_king(monkeypatch):
    from sn120_v2.gpu.solo import SoloRunner, SoloSettings
    runner = LiquidSoloRunner.__new__(LiquidSoloRunner)
    runner._liquid_job = SimpleNamespace(king_mode="pooled", execution_role="gate")
    runner.draw = SimpleNamespace(task_ids=tuple(f"t{i}" for i in range(2000)))
    runner.settings = SoloSettings()
    calls = []
    monkeypatch.setattr(SoloRunner, "run", lambda self, ticket: (self.settings, calls.append(ticket)))
    settings, _ = runner.run("ticket")
    assert not settings.prewarm and settings.steal_block_tasks == 1
    runner._liquid_job = SimpleNamespace(king_mode="pooled", execution_role="challenger")
    settings, _ = runner.run("ticket")
    assert settings.steal_block_tasks == 2000
    assert calls == ["ticket", "ticket"]
def make_job(build, batch: Path, *, mode="own", bank="", vgpu=None):
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(n_tasks=8, n_gpus=2, looks=(1.0,), eval_chunk_tasks=4))
    manifest = build.parent(ticket.head).manifest
    contract = Contract({"params": ticket.params.to_dict(), "head": manifest.to_dict()}, ticket.params, manifest)
    snapshot = dict(IRTSampler([f"t{i:03d}" for i in range(8)], build.params()).public_snapshot())
    return Job(contract.doc, "synthetic-runner", "synthetic-miner", 0, 1,
               __import__("sn120_v2.canonical", fromlist=["sha256_hex"]).sha256_hex(batch.read_bytes()), str(batch),
               ticket.draw.round_seed, __import__("sn120_v2.canonical", fromlist=["sha256_hex"]).sha256_hex(b"block"),
               irt_snapshot=snapshot, decision=DecisionSettings(preset="prod"), king_mode=mode,
               king_bank_path=bank, vgpu=vgpu or VGpuLayout())


def lifecycle(build, tmp_path, *, mode="own", slots=2, serve_mode="merged"):
    from sn120_v2.liquid.runner import read_king_bank
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(n_tasks=8, n_gpus=slots, looks=(1.0,), eval_chunk_tasks=4, null_samples_per_task=2,
                             eval_merged=serve_mode == "merged"))
    artifact = build.artifact(ticket.head, ticket.entries[0], ticket.params)
    events = []
    bank = None
    if mode == "bank":
        bank_path = tmp_path / "king-bank.json"
        bank = king_bank(SimpleNamespace(contract={"params": ticket.params.to_dict(),
                                                  "head": build.parent(ticket.head).manifest.to_dict()}),
                         ticket.draw, ("P" * 8, "P" * 8))
        bank_path.write_text(json.dumps(bank))
        bank = str(bank_path)
    job = SimpleNamespace(king_mode=mode, decision=SimpleNamespace(preset="prod"),
                          vgpu=VGpuLayout(slots, 0, 1 if slots == 2 else 0, (0.45,) * slots),
                          king_bank_path=bank, serve_mode=serve_mode)

    class Evaluator:
        http = None
        _solo_servers = {gpu: SimpleNamespace(alive=lambda: True) for gpu in range(slots)}
        def _serve_one(self, head, params, table, gpu, model="null", base_dir=None):
            events.append(("serve", gpu, model))
            return f"http://slot{gpu}"
        def solo_worker(self, ticket, trained, deadline, gpu):
            runner = self
            class Worker:
                def run(self, **callbacks):
                    events.append(("worker", gpu))
                    while (claim := callbacks["steal"](gpu, "null")) is not None:
                        model, start, stop = claim
                        assert not (mode == "bank" and model == "null")
                        for index in range(start, stop):
                            for sample in range(2 if model == "null" else 1):
                                callbacks["result"](model, sample, index, "P")
            return Worker()
        def close(self):
            pass
        def clients_for(self, params):
            return 1
        def _rollout(self, request, url, job, written):
            return "synthetic-rollout"
        def _grade(self, task_ids, jobs, replies, request):
            return {job: "P" for job in jobs}
        def build_merged(self, *args):
            return SimpleNamespace(path=tmp_path, base_hash="", kernel="")
    class Trainer:
        def train(self, request):
            events.append(("train", request.gpu_ids[0]))
            return artifact
        def close(self):
            pass
    class ObservedBankWorker(BankSoloWorker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.scheduler = None
        def run(self, **callbacks):
            events.append(("worker", self.gpu))
            if self.gpu == 0:
                events.append(("serve", self.gpu, "candidate"))
                while (claim := callbacks["steal"](self.gpu, "null")) is not None:
                    model, start, stop = claim
                    assert model != "null"
                    for index in range(start, stop):
                        callbacks["result"](model, 0, index, "P")
    evaluator = Evaluator()
    if mode == "bank":
        evaluator.solo_worker = lambda ticket, trained, deadline, gpu: ObservedBankWorker(evaluator, ticket, trained, deadline, gpu)
    runner = LiquidSoloRunner(Trainer(), evaluator, lambda: 1000, build.image)
    runner._liquid_job, runner._liquid_bank = job, None
    if mode == "bank":
        from sn120_v2.irt import draw_from_snapshot
        real_job = make_job(build, tmp_path / "batch.json", mode="bank", bank=bank)
        runner._liquid_job = real_job
        runner._liquid_bank = read_king_bank(bank, real_job, ticket.draw, ticket.params.null_samples_per_task)
    result = runner.run(ticket)
    return result, events


def test_pooled_lifecycle_finishes_without_own_king_and_paired_scores(build, tmp_path):
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2, anchor_n=0))
    artifact = build.artifact(ticket.head, ticket.entries[0], ticket.params)
    job = SimpleNamespace(king_mode="pooled", decision=SimpleNamespace(preset="pooled"),
                          vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.45,)),
                          king_bank_path="", serve_mode="merged", king_pool_estimator="cluster",
                          confirmation_z_bar=0.0, king_pool_target=8, king_pool_min_pods=2,
                          pod_id="pod-a", runner_id="seat-a", task_schedule=ticket.draw.task_ids)
    from sn120_v2.liquid.runner import PooledSoloScheduler
    from sn120_v2.liquid.pooled import PoolSample
    identity = PoolIdentity("a" * 64, "b" * 64, "v", "image", "c" * 64)
    peers = tuple(PoolSample(task, sample, 1.0, 10, False, identity.head_hash,
                             identity.sampling_params_digest, identity.vllm_version, identity.image_digest,
                             pod, f"{pod}-{sample}", identity.weights_sha256)
                  for task in ticket.draw.task_ids for pod, offset in (("pod-b", 0), ("pod-c", 4))
                  for sample in range(offset, offset + 4))

    class Pool:
        sha256 = "synthetic-snapshot"
        def covered(self):
            return set(job.task_schedule)
        def refresh(self):
            return PoolSnapshot(identity.head_hash, peers)
        def eligible(self, snapshot):
            return peers
        def note_rollout(self, job, tokens):
            pass
        def weights_for(self, model):
            return "d" * 64

    class Evaluator:
        http = None
        _solo_servers = {0: SimpleNamespace(alive=lambda: True)}
        def _serve_one(self, head, params, table, gpu, model=NULL_MODEL, base_dir=None):
            assert model != NULL_MODEL
            return "candidate"
        def solo_worker(self, ticket, trained, deadline, gpu):
            class Worker:
                def run(self, **callbacks):
                    for index in range(len(ticket.draw.task_ids)):
                        callbacks["result"](artifact.lora_hash, 0, index, "P")
                    while (claim := callbacks["steal"](gpu, "candidate", "candidate")) is not None:
                        model, start, stop = claim
                        assert model == artifact.lora_hash
                        for index in range(start, stop):
                            callbacks["result"](model, 0, index, "P")
            return Worker()
        def clients_for(self, params):
            return 1
        def close(self):
            pass
        def build_merged(self, *args):
            return SimpleNamespace(path=tmp_path, base_hash="d" * 64, kernel="")
    class Trainer:
        def train(self, request):
            return artifact
        def close(self):
            pass
    runner = LiquidSoloRunner(Trainer(), Evaluator(), lambda: 1000, build.image)
    runner._liquid_job, runner._liquid_bank, runner._liquid_pool = job, None, Pool()
    result = runner.run(ticket)
    scheduler = runner.evaluator._solo_scheduler
    assert isinstance(scheduler, PooledSoloScheduler)
    assert scheduler.null == ["", ""]
    assert scheduler.pool_score.n == 8
    assert scheduler.pool_score.n_king == (8,) * 8
    assert result.entries[0].outcomes == ["P" * 8]


def test_bank_king_never_starts_or_samples_a_king_server(build, tmp_path):
    (tmp_path / "batch.json").write_bytes(b"synthetic")
    result, events = lifecycle(build, tmp_path, mode="bank")
    assert result.null_outcomes == ("P" * 8, "P" * 8)
    assert result.entries[0].outcomes == ("P" * 8,)
    assert {event[1] for event in events if event[0] == "serve"} == {0}
    assert not any(event[0] == "serve" and event[2] == "null" for event in events)


def test_pool_exchange_records_sha_and_deduplicates_local_rows(build, tmp_path):
    (tmp_path / "batch.json").write_bytes(b"synthetic")
    job = make_job(build, tmp_path / "batch.json")
    job = dataclasses.replace(job, decision=DecisionSettings(preset="pooled"), pod_id="pod-a", vllm_version="vllm-test",
                              task_schedule=tuple(f"t{i:03d}" for i in range(8)))
    identity = PoolIdentity("a" * 64, "b" * 64, "vllm", "image", "c" * 64)
    exchanges = []
    original_gpu_name = runner_module.gpu_name
    runner_module.gpu_name = lambda device=None: "NVIDIA B300"
    def exchange(rows):
        exchanges.append(rows)
        return canonical_json(PoolSnapshot(identity.head_hash, tuple(rows), {"test": True}).to_dict()) + b"\n"
    pool = PodKingPool(job, tmp_path, identity, exchange=exchange)
    assert pool.refresh().rows == ()
    pool.append([pool.row("t000", 0, "P", 12)])
    snapshot = pool.refresh()
    assert pool.sha256 == sha256_hex(canonical_json(snapshot.to_dict()) + b"\n")
    assert len(pool.eligible(snapshot)) == 1
    assert snapshot.rows[0].gpu_name == "NVIDIA B300"
    pool.refresh()
    assert len(exchanges[-1]) == 0
    runner_module.gpu_name = original_gpu_name


def test_pooled_failure_record_uses_reordered_draw_digest(build, tmp_path):
    (tmp_path / "batch.json").write_bytes(b"synthetic")
    job = make_job(build, tmp_path / "batch.json")
    schedule = tuple(reversed([f"t{i:03d}" for i in range(8)]))
    job = dataclasses.replace(job, decision=DecisionSettings(preset="pooled"), pod_id="pod-a",
                              vllm_version="vllm-test", task_schedule=schedule)
    record = failure_record(job, "synthetic failure", "infra")
    from sn120_v2.irt import draw_from_snapshot
    draw = reorder_draw(draw_from_snapshot(job.snapshot, job.round_seed, contract_for(job).params.n_tasks), schedule)
    assert record.draw_digest == digest(draw.to_dict())


def test_prepare_disables_round_clock_but_preserves_prod_training_budget(build, tmp_path, monkeypatch):
    import sn120_v2.replicate as replicate
    from sn120_v2.liquid import runner as runner_module
    monkeypatch.setattr(replicate, "NO_ROUND_LIMIT_S", 10**9)
    monkeypatch.setattr(runner_module, "NO_ROUND_LIMIT_S", 10**9)
    (tmp_path / "batch.json").write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, tmp_path / "batch.json"), king_mode="own1")
    runner = LiquidRunner.__new__(LiquidRunner)
    runner.job, runner.work = job, tmp_path
    runner.contract, runner.params = contract_for(job), contract_for(job).params
    runner.params = dataclasses.replace(runner.params, recipe=dataclasses.replace(
        runner.params.recipe, image_digests=("pinned-image",), code_digest="pinned-code"))
    runner.gpu_name = "NVIDIA B300"
    runner.clock = lambda: 1000
    runner.draw = draw_for_job(job, runner.params)
    runner.built = SimpleNamespace(store=SimpleNamespace(put=lambda key, raw: None),
                                   trainer=SimpleNamespace(), evaluator=SimpleNamespace(pool="evaluator-pool"))
    admission = SimpleNamespace(close=lambda: None)
    graders = []
    monkeypatch.setattr(runner_module, "LazyPool", lambda factory: admission)
    monkeypatch.setattr(runner_module, "pool_grader", lambda pool, grades, *, chunk: graders.append((pool, grades, chunk)) or "grader")
    monkeypatch.setattr(runner_module, "install_digest", lambda: "pod-image")
    monkeypatch.setattr(runner_module, "code_digest", lambda: "pod-code")
    recipes = []
    def batch(raw, hotkey, params, tokens, grader):
        def stages(recipe):
            recipes.append(recipe)
            return ({"image_digests": recipe.image_digests, "code_digest": recipe.code_digest},)
        return SimpleNamespace(sha256=job.batch_sha256, format="affine-batch-v4", n_prompts=1,
                               n_rollouts=1, train={}, stage_recipes=stages)
    monkeypatch.setattr(runner_module, "check_batch", batch)
    monkeypatch.setattr(runner_module, "LiveCatalog", lambda **kwargs: None)
    image, code = runner.prepare()
    assert runner.local.round_time_limit_s == 10**9
    assert runner.local.lease_timeout_s == 10**9
    assert runner.local.promote_reserve_s == 0
    assert runner.local.train_time_budget_s == runner.params.train_time_budget_s
    assert any(note["what"] == "liquid-round-clock" for note in runner.notes)
    assert runner.ticket.params == runner.local
    assert runner.local.null_samples_per_task == 1
    assert runner.local.recipe.image_digests == ("pod-image",)
    assert runner.local.recipe.code_digest == "pod-code"
    assert runner.ticket.entries[0].batch.stages[0]["image_digests"] == ("pod-image",)
    assert runner.ticket.entries[0].batch.stages[0]["code_digest"] == "pod-code"
    assert recipes == [runner.local.recipe]
    assert recipes[0] != runner.params.recipe
    assert graders == [("evaluator-pool", admission, runner_module.GRADE_WORKERS)]


def test_reserve_schedule_builds_and_evaluates_through_live_catalog(build, tmp_path, monkeypatch):
    """A reserve-only liquid schedule uses the production prompt lookup path."""
    from test_generator_feed import reserve
    from sn120_v2.envs.math_pool import load_pool
    from sn120_v2.gpu.evaluator import VllmEvaluator
    from sn120_v2.types import EvalRequest

    reserve_root = tmp_path / "reserve"
    reserve(reserve_root, 2, "gen", 8817)
    monkeypatch.setenv("SN120_RESERVE_DIR", str(reserve_root))
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = make_job(build, batch)
    job = dataclasses.replace(job, irt_snapshot=IRTSampler(
        ["gen:8817", "gen:8818"], build.params()).public_snapshot())
    runner = LiquidRunner(job, tmp_path / "work")
    parts = []
    monkeypatch.setattr(runner_module.BaseOnly, "tree",
                        lambda self, prefix, digest: tmp_path / "staged-head")
    monkeypatch.setattr(runner_module, "liquid_parts",
                        lambda work, **kwargs: parts.append(kwargs) or SimpleNamespace(
                            trainer=SimpleNamespace(), evaluator=SimpleNamespace()))
    with pytest.raises(OSError):
        # The staged head has no tokenizer in this CPU test. Reaching that
        # boundary proves the evaluator and reserve catalog were constructed.
        runner.prepare()
    assert len(parts) == 1
    pool = parts[0]["pool"]
    assert not load_pool().task_for_prompt("Unique reserve problem gen 8817")
    evaluator = VllmEvaluator.__new__(VllmEvaluator)
    evaluator.pool = pool
    evaluator.http = lambda url, body, timeout: {
        "choices": [{"message": {"content": "synthetic reply"}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 1}, "request": body}
    evaluator.capture = None
    evaluator.settings = SimpleNamespace(retries=0)
    request = EvalRequest("liquid", runner.contract.head, (), ("gen:8817",),
                          runner.draw.round_seed, 0, build.params(), 0, 0)
    written = []
    assert VllmEvaluator._rollout(evaluator, request, "http://synthetic",
                                  (NULL_MODEL, 0, 0), written) is not None
    assert evaluator.pool.task("gen:8817").task_id == "gen:8817"


def test_run_passes_local_null_sample_count_to_king_bank(build, tmp_path, monkeypatch):
    runner = LiquidRunner.__new__(LiquidRunner)
    runner.job = SimpleNamespace(king_bank_path="bank", king_mode="bank")
    runner.work = tmp_path
    runner.local = SimpleNamespace(null_samples_per_task=1)
    runner.built = SimpleNamespace(trainer="trainer", evaluator=SimpleNamespace(pool="pool"))
    runner.pool = None
    runner.draw = "draw"
    runner.ticket = "ticket"
    runner.gpu_name = "NVIDIA B300"
    runner.clock = lambda: 1000
    runner.smoke_overrides = {}
    runner.prepare = lambda: ("image", "code")
    banks = []
    monkeypatch.setattr(runner_module, "read_king_bank",
                        lambda path, job, draw, null_samples: banks.append((path, draw, null_samples)) or ())
    class Solo:
        def __init__(self, trainer, evaluator, clock, image):
            pass
        def run(self, ticket):
            raise AssertionError("bank wiring must happen before the runner starts")
    monkeypatch.setattr(runner_module, "LiquidSoloRunner", Solo)
    with pytest.raises(AssertionError, match="before the runner starts"):
        runner.run()
    assert banks == []


def test_lazy_bank_waits_at_first_king_claim_and_caches_validation(build, tmp_path, monkeypatch):
    import json
    from sn120_v2.errors import InfraError
    from sn120_v2.liquid.runner import LazyKingBank, LiquidSoloScheduler
    from sn120_v2.types import NULL_MODEL
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8, null_samples_per_task=2))
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    path = tmp_path / "missing-bank.json"
    job = make_job(build, batch, mode="bank", bank=str(path))
    waits, calls = [], []
    def sleep(seconds):
        waits.append(seconds)
        path.write_text(json.dumps(king_bank(job, ticket.draw, ("P" * 8, "F" * 8))))
    monkeypatch.setattr(runner_module, "read_king_bank",
                        lambda *args: calls.append(args) or ("P" * 8, "F" * 8))
    lazy = LazyKingBank(path, job, ticket.draw, 2, sleep=sleep)
    scheduler = LiquidSoloScheduler(SimpleNamespace(settings=SimpleNamespace(poll_s=0, steal_block_tasks=8),
                                                     evaluator=SimpleNamespace(http=None)),
                                    ticket, 1000, job=job, bank=lazy)
    scheduler.add_lora(0, SimpleNamespace(lora_hash="candidate"), tested=SimpleNamespace(path=tmp_path))
    scheduler.training_finished()
    scheduler.scored[0][:] = ["P" * 8]
    scheduler.remaining["candidate"] = 8
    assert scheduler.steal(0, NULL_MODEL, NULL_MODEL) is None
    assert waits == [5.0] and len(calls) == 1
    assert scheduler.null == ["P" * 8, "F" * 8]
    assert lazy() == lazy() and len(calls) == 1
    monkeypatch.undo()
    path.unlink()
    clock_values = iter((0.0, 1.0, 4.0))
    expired = LazyKingBank(path, job, ticket.draw, 2, timeout_s=3,
                           clock=lambda: next(clock_values), sleep=lambda seconds: None)
    with pytest.raises(InfraError, match="timed out"):
        expired()
    path.write_text("not a valid bank")
    with pytest.raises(Exception):
        LazyKingBank(path, job, ticket.draw, 2)()


def test_one_gpu_training_timeout_is_capacity_infrastructure(build, tmp_path, monkeypatch):
    from sn120_v2.errors import InfraError
    from sn120_v2.types import EntryResult, TIMED_OUT
    from sn120_v2.liquid.runner import TRAIN_CAPACITY_REASON

    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    job = make_job(build, batch_path)
    runner = LiquidRunner.__new__(LiquidRunner)
    runner.job, runner.work, runner.pool = job, tmp_path, None
    runner.ticket = runner.draw = None
    runner.local = SimpleNamespace(null_samples_per_task=2)
    runner.smoke_overrides = {}
    runner.gpu_name = "NVIDIA B300"
    runner.clock = lambda: 1000
    runner.built = SimpleNamespace(trainer=SimpleNamespace(), evaluator=SimpleNamespace())
    runner.prepare = lambda: ("image", "code")

    class Solo:
        def __init__(self, *args):
            pass

        def run(self, ticket):
            return SimpleNamespace(entries=(EntryResult(0, TIMED_OUT, reason="whole one-GPU budget"),))

    monkeypatch.setattr(runner_module, "LiquidSoloRunner", Solo)
    with pytest.raises(InfraError, match=TRAIN_CAPACITY_REASON):
        runner.run()
    assert failure_record(job, TRAIN_CAPACITY_REASON, "infra").status == "infra"


def test_retry_trainer_exposes_both_physical_gpus(build, tmp_path, monkeypatch):
    from sn120_v2.liquid.runner import training_gpus
    from sn120_v2.liquid.vgpu import physical_env

    batch_path = tmp_path / "batch.json"
    batch_path.write_bytes(b"synthetic")
    one = make_job(build, batch_path)
    monkeypatch.setenv("SN120_LIQUID_TRAINING_GPUS", "0,1")
    assert training_gpus(one) == (0,)  # an inherited capability cannot upgrade a normal lease
    retry = dataclasses.replace(one, training_gpus=2)
    assert training_gpus(retry) == (0, 1)
    assert physical_env({}, devices=training_gpus(retry))["CUDA_VISIBLE_DEVICES"] == "0,1"
    monkeypatch.delenv("SN120_LIQUID_TRAINING_GPUS")
    with pytest.raises(Exception, match="explicitly launched"):
        training_gpus(retry)


def test_smoke_shortens_draw_before_prepare(build, tmp_path, monkeypatch):
    (tmp_path / "batch.json").write_bytes(b"synthetic")
    job = make_job(build, tmp_path / "batch.json")
    job = dataclasses.replace(job, decision=DecisionSettings(preset="pooled"), task_schedule=("t000", "t001"),
                              pod_id="pod", vllm_version="v", smoke_overrides={"n_tasks": 2, "train_time_budget_s": 10})
    monkeypatch.setattr(runner_module, "gpu_name", lambda: "NVIDIA B300")
    monkeypatch.setattr(runner_module, "draw_from_snapshot", lambda snapshot, seed, n: build.ticket(n_tasks=2).draw)
    monkeypatch.setattr(runner_module, "install_digest", lambda: "image")
    runner = LiquidRunner(job, tmp_path)
    assert runner.params.n_tasks == 2 and runner.params.eval_chunk_tasks == 2
    assert runner.params.min_scored_tasks == 2
    assert contract_for(job).params.n_tasks == 8
    assert runner.smoke_overrides["train_time_budget_s"] == 10


def test_one_slot_lora_uses_ordinary_prod_worker(build, tmp_path):
    result, events = lifecycle(build, tmp_path, slots=1, serve_mode="lora")
    ticket = build.ticket(n_tasks=8, params=build.params(n_tasks=8))
    assert result.entries[0].outcomes == ("P" * 8,)
    assert {event[1] for event in events if event[0] == "worker"} == {0}
    assert not any(event[0] == "train" and event[1] != 0 for event in events)
