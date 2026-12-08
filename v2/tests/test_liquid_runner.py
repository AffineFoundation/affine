"""CPU lifecycle fakes for the pod runner; no GPU or external service is used."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.canonical import canonical_json, digest, sha256_hex
from sn120_v2.irt import IRTSampler
from sn120_v2.liquid.pooled import PoolIdentity, PoolSnapshot
from sn120_v2.liquid.runner import (BankSoloWorker, LiquidRunner, LiquidSoloRunner, PodKingPool,
                                    contract_for, draw_for_job, failure_record, king_bank)
from sn120_v2.liquid.pooled import reorder_draw
from sn120_v2.liquid import runner as runner_module
from sn120_v2.liquid.schema import DecisionSettings, Job, VGpuLayout
from sn120_v2.replicate import Contract
from sn120_v2.types import Entry, FrozenBatch, HeadManifest, Registration, RoundTicket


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
    monkeypatch.setattr(runner_module, "pool_for_draw", lambda tasks: None)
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
    assert banks == [("bank", "draw", 1)]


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
