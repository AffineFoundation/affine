"""Shared-only network challengers; synthetic tasks and CPU fakes only."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from sn120_v2.errors import ConfigError, InfraError
from sn120_v2.gpu.solo import SoloSettings
from sn120_v2.liquid.decide import DecisionSettings
from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, PoolSnapshot
from sn120_v2.liquid.runner import PodKingPool, PooledSoloScheduler
from sn120_v2.liquid.schema import VGpuLayout
from sn120_v2.types import NULL_MODEL

from test_liquid_runner import make_job


def box_job(build, tmp_path):
    ticket = build.ticket(n_entries=1, n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(1.0,), eval_chunk_tasks=8,
        null_samples_per_task=2, anchor_n=0))
    batch = tmp_path / "batch.json"
    batch.write_bytes(b"synthetic")
    job = dataclasses.replace(make_job(build, batch), decision=DecisionSettings(preset="pooled"),
                              king_mode="box", execution_role="challenger",
                              task_schedule=ticket.draw.task_ids, pod_id="pod-a",
                              vllm_version="test", vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)))
    return ticket, job


def test_box_mode_distinguishes_central_producer_from_challenger(tmp_path, build):
    ticket, job = box_job(build, tmp_path)
    producer = dataclasses.replace(job, execution_role="king", king_task_ids=ticket.draw.task_ids,
                                   runner_id="king-box")
    assert producer.king_mode == "box"
    with pytest.raises(ConfigError, match="only a dedicated king"):
        dataclasses.replace(job, king_task_ids=ticket.draw.task_ids)


def test_box_challenger_consumes_candidate_work_without_local_king_claims(build, tmp_path):
    ticket, job = box_job(build, tmp_path)
    artifact = SimpleNamespace(lora_hash="4" * 64)
    owner = SimpleNamespace(settings=SoloSettings(steal_block_tasks=8), evaluator=SimpleNamespace(http=None))
    identity = PoolIdentity("a" * 64, "b" * 64, "test", "image", "c" * 64)
    pool = PodKingPool(job, tmp_path, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, ()))
    pool.gpu_name = "synthetic"
    assert pool.stripe is None
    scheduler = PooledSoloScheduler(owner, ticket, 1000, job=job, pool_store=pool)
    scheduler.add_lora(0, artifact, tested=SimpleNamespace(path=tmp_path))
    scheduler.training_finished()
    assert scheduler.steal(0, artifact.lora_hash, artifact.lora_hash) == (artifact.lora_hash, 0, 8)
    scheduler.remaining[artifact.lora_hash] = 8
    scheduler.scored[0][:] = ["P" * 8]
    scheduler.remaining[NULL_MODEL] = 0
    scheduler.judge(0, 0)
    assert (0, 8) not in scheduler.judged
    assert not pool.rows
    assert pool.local_sample_count(ticket.draw.task_ids[0]) == 0


def test_box_wait_refreshes_pool_and_releases_scheduler_lock(build, tmp_path):
    import threading
    import time
    ticket, job = box_job(build, tmp_path)
    identity = PoolIdentity("a" * 64, "b" * 64, "test", "image", "c" * 64)
    peers = tuple(PoolSample(task, sample, 1.0, 10, False, identity.head_hash,
                             identity.sampling_params_digest, identity.vllm_version,
                             identity.image_digest, pod, f"{pod}-{sample}", identity.weights_sha256)
                  for task in ticket.draw.task_ids for pod, offset in (("pod-b", 0), ("pod-c", 4))
                  for sample in range(offset, offset + 4))
    calls = []
    pool = PodKingPool(job, tmp_path, identity,
                       exchange=lambda rows: calls.append(rows) or PoolSnapshot(identity.head_hash, peers))
    pool.gpu_name = "synthetic"
    scheduler = PooledSoloScheduler(SimpleNamespace(settings=SoloSettings(), evaluator=SimpleNamespace(http=None)),
                                    ticket, 1000, job=job, pool_store=pool)
    scheduler.add_lora(0, SimpleNamespace(lora_hash="candidate"), tested=SimpleNamespace(path=tmp_path))
    scheduler.training_finished()
    scheduler.scored[0][:] = ["P" * 8]
    thread = threading.Thread(target=scheduler.steal, args=(0, NULL_MODEL, NULL_MODEL), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not calls and time.monotonic() < deadline:
        time.sleep(0.01)
    assert calls, "the worker must refresh shared evidence instead of parking forever"
    scheduler.judge(0, 0)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert (0, 8) in scheduler.judged
    assert not pool.rows


def test_box_scores_peer_rows_without_adding_or_attributing_local_rows(build, tmp_path):
    ticket, job = box_job(build, tmp_path)
    identity = PoolIdentity("a" * 64, "b" * 64, "test", "image", "c" * 64)
    peers = tuple(PoolSample(task, sample, 1.0, 10, False, identity.head_hash,
                             identity.sampling_params_digest, identity.vllm_version,
                             identity.image_digest, pod, f"{pod}-{sample}", identity.weights_sha256)
                  for task in ticket.draw.task_ids for pod, offset in (("pod-b", 0), ("pod-c", 4))
                  for sample in range(offset, offset + 4))
    pool = PodKingPool(job, tmp_path, identity, exchange=lambda rows: PoolSnapshot(identity.head_hash, peers))
    pool.gpu_name = "synthetic"
    scheduler = PooledSoloScheduler(SimpleNamespace(settings=SoloSettings(), evaluator=SimpleNamespace(http=None)),
                                    ticket, 1000, job=job, pool_store=pool)
    scheduler.add_lora(0, SimpleNamespace(lora_hash="candidate"), tested=SimpleNamespace(path=tmp_path))
    scheduler.training_finished()
    scheduler.scored[0][:] = ["P" * 8]
    scheduler.judge(0, 0)
    assert (0, 8) in scheduler.judged
    assert scheduler.pool_score.n == 8 and scheduler.pool_score.n_king == (8,) * 8
    assert not pool.rows


def test_box_exclusion_requires_rerun_not_local_fallback(build, tmp_path):
    ticket, job = box_job(build, tmp_path)
    identity = PoolIdentity("a" * 64, "b" * 64, "test", "image", "c" * 64)
    snapshot = PoolSnapshot(identity.head_hash, (), excluded_pods=("pod-a",))
    pool = PodKingPool(job, tmp_path, identity, exchange=lambda rows: snapshot)
    pool.gpu_name = "synthetic"
    scheduler = PooledSoloScheduler(SimpleNamespace(settings=SoloSettings(), evaluator=SimpleNamespace(http=None)),
                                    ticket, 1000, job=job, pool_store=pool)
    scheduler.add_lora(0, SimpleNamespace(lora_hash="candidate"), tested=SimpleNamespace(path=tmp_path))
    scheduler.training_finished()
    scheduler.scored[0][:] = ["P" * 8]
    with pytest.raises(InfraError, match="independent rerun"):
        scheduler.judge(0, 0)
    assert not pool.rows
