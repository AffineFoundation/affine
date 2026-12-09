"""Offline streamed king evidence and AV bank handoff; synthetic tasks only."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from sn120_v2.errors import ConfigError
from sn120_v2.liquid.decide import DecisionSettings
from sn120_v2.liquid.kingstream import (KingBoxExchange, StreamingKingBank, copy_current_bank,
                                        head_bank_name, read_rows, sample_external_stream)
from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, read_snapshot
from sn120_v2.liquid.runner import contract_for, draw_for_job, king_bank
from sn120_v2.liquid.schema import VGpuLayout

from test_liquid_kingbox import dedicated_job


def identity_for(job):
    return PoolIdentity(contract_for(job).head.version_id, "b" * 64, "test", "image",
                        contract_for(job).head.base_hash)


def test_stream_publishes_partial_exact_seed_rows_and_recovers_snapshot(build, tmp_path):
    job = dedicated_job(build, tmp_path / "batch.json")
    identity = identity_for(job)
    draw = draw_for_job(job, contract_for(job).params)
    bank = StreamingKingBank(job, draw, identity, tmp_path)
    row = PoolSample(draw.task_ids[0], 31, 1.0, 10, False, identity.head_hash,
                     identity.sampling_params_digest, identity.vllm_version,
                     identity.image_digest, "king-box", "king-box", identity.weights_sha256)
    bank.publish(row)
    assert read_rows(tmp_path / identity.head_hash, identity, draw).rows == (row,)
    snapshot_path = tmp_path / identity.head_hash / "snapshot.json"
    assert read_snapshot(snapshot_path).rows == (row,)
    assert KingBoxExchange(snapshot_path, identity, draw)().rows == (row,)
    bank.publish(row)
    assert len(read_snapshot(snapshot_path).rows) == 1
    with pytest.raises(ConfigError, match="disagree"):
        bank.publish(dataclasses.replace(row, reward=0.0))
    with pytest.raises(ConfigError, match="another head"):
        bank.publish(dataclasses.replace(row, head_hash="a" * 64))
    recovered = StreamingKingBank(job, draw, identity, tmp_path)
    assert recovered.rows == {(row.task_id, row.sample_idx): row}


def test_complete_av_bank_adapts_to_one_central_box(build, tmp_path):
    job = dedicated_job(build, tmp_path / "batch.json")
    identity = identity_for(job)
    draw = draw_for_job(job, contract_for(job).params)
    path = tmp_path / head_bank_name(identity.head_hash)
    path.write_text(json.dumps(king_bank(job, draw, ("P" * 8, "F" * 8))))
    snapshot = KingBoxExchange(path, identity, draw)()
    partial_path = tmp_path / "partial-bank.json"
    partial_path.write_text(json.dumps(king_bank(job, draw, ())))
    assert len(snapshot.rows) == 16
    assert {(row.task_id, row.sample_idx) for row in snapshot.rows} == {
        (task, sample) for task in draw.task_ids for sample in range(2)}
    assert {row.pod_id for row in snapshot.rows} == {"king-box"}
    partial = KingBoxExchange(partial_path, identity, draw)
    assert partial().rows == ()
    partial_path.write_text(json.dumps(king_bank(job, draw, ("P" * 8, "F" * 8))))
    assert len(partial().rows) == 16
    directory = tmp_path / identity.head_hash
    directory.mkdir()
    (directory / "bank.json").write_text(json.dumps(king_bank(job, draw, ())))
    streamed = KingBoxExchange(directory, identity, draw)
    assert streamed().rows == ()
    (directory / "bank.json").write_text(json.dumps(king_bank(job, draw, ("P" * 8,))))
    assert len(streamed().rows) == 8
    path.write_text(json.dumps({**json.loads(path.read_text()), "head_version_id": "a" * 64}))
    with pytest.raises(ConfigError, match="identity and draw"):
        KingBoxExchange(path, identity, draw)()


def test_stream_sampler_uses_unique_global_indices_and_production_grade(build, tmp_path, monkeypatch):
    from sn120_v2.liquid import kingbox as box_module
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"),
                              king_mode="box", pod_id="king-box", runner_id="king-box")
    monkeypatch.setattr("sn120_v2.gpu.plan.install_digest", lambda: "image")
    monkeypatch.setattr(box_module, "KING_MAX_INFLIGHT", 2)
    requests = []
    class Evaluator:
        capture = object()
        def _rollout(self, request, url, key, written):
            requests.append((url, key))
            written.append((7,))
            return "synthetic",
        def _grade(self, tasks, jobs, replies, request):
            return {key: "P" for key in jobs}
        def close(self):
            pass
    evaluator = Evaluator()
    evaluator.http = SimpleNamespace(reset=lambda: None, check=lambda url, timeout: None)
    snapshot = sample_external_stream(job, tmp_path / "work", tmp_path / "store",
                                      built=SimpleNamespace(evaluator=evaluator),
                                      max_claims=16, sleep=lambda seconds: None)
    assert len(snapshot.rows) == 16
    assert len({(row.task_id, row.sample_idx) for row in snapshot.rows}) == 16
    assert all(row.token_count == 7 for row in snapshot.rows)
    assert evaluator.capture is None and evaluator._solo_clients == 2
    assert len({url for url, key in requests}) == 8


def test_kingbox_uses_one_box_and_deeper_rows_at_exact_look(build, tmp_path):
    from sn120_v2.gpu.solo import SoloSettings
    from sn120_v2.liquid.pooled import PoolSnapshot
    from sn120_v2.liquid.runner import PodKingPool, PooledSoloScheduler
    job = dataclasses.replace(dedicated_job(build, tmp_path / "batch.json"),
                              execution_role="challenger", king_mode="kingbox", king_task_ids=(),
                              king_bank_path=str(tmp_path / "bank"), pod_id="eval-pod",
                              vgpu=VGpuLayout(slots=1, king_slot=0, shares=(0.90,)),
                              king_pool_min_pods=1, king_pool_target=8)
    ticket = build.ticket(n_tasks=8, params=build.params(
        n_tasks=8, n_gpus=1, looks=(0.5, 1.0), eval_chunk_tasks=4, null_samples_per_task=2, anchor_n=0))
    identity = identity_for(job)
    draw = ticket.draw
    rows = tuple(PoolSample(task, sample, 1.0, 10, False, identity.head_hash,
                            identity.sampling_params_digest, identity.vllm_version,
                            identity.image_digest, "king-box", "king-box", identity.weights_sha256)
                 for task in draw.task_ids for sample in range(12))
    evidence = {"rows": tuple(row for row in rows if row.task_id in draw.task_ids[:4]
                              and row.sample_idx < 8)}
    pool = PodKingPool(job, tmp_path / "consumer", identity,
                       exchange=lambda _: PoolSnapshot(identity.head_hash, evidence["rows"]))
    (tmp_path / "consumer").mkdir()
    scheduler = PooledSoloScheduler(SimpleNamespace(settings=SoloSettings(steal_block_tasks=8),
                                                     evaluator=SimpleNamespace(http=None)),
                                    ticket, 1000, job=job, pool_store=pool)
    scheduler.add_lora(0, SimpleNamespace(lora_hash="candidate"), tested=SimpleNamespace(path=tmp_path))
    scheduler.training_finished()
    scheduler.scored[0][:] = ["P" * 8]
    scheduler.judge(0, 0)
    assert scheduler.pool_score.n == 4 and scheduler.pool_score.n_king == (8,) * 4
    evidence["rows"] = rows
    scheduler.judge(0, 1)
    assert scheduler.pool_score.n_king == (12,) * 8
    assert (0, 8) in scheduler.judged
    assert scheduler.steal(0, "candidate") == ("candidate", 0, 8)
    assert scheduler.steal(0, "candidate") is None


def test_node_copy_verifies_head_named_bank(tmp_path):
    source = tmp_path / (("a" * 8) + ".json")
    source.write_bytes(b'{"synthetic": true}\n')
    class Channel:
        def __init__(self):
            self.files = {}
        def put_bytes(self, pod, path, raw):
            self.files[path] = raw
        def read_bytes(self, pod, path):
            raw = self.files.get(path)
            return self.corrupt if raw is not None and hasattr(self, "corrupt") else raw
    channel = Channel()
    assert copy_current_bank(channel, "node-a", source)
    assert channel.files["/root/liq/kingbank/aaaaaaaa.json"] == source.read_bytes()
    channel.corrupt = b"bad"
    with pytest.raises(ConfigError, match="verification"):
        copy_current_bank(channel, "node-a", source)
