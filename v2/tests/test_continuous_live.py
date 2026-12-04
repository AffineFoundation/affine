import dataclasses
from types import SimpleNamespace

from sn120_v2.canonical import manifest_digest
import pytest

from sn120_v2.continuous.live import LiveInputs, LocalOutputStore, ProductionBackend
from sn120_v2.continuous.engine import Batch
from sn120_v2.errors import ConfigError
from sn120_v2.headlog import genesis_head
from sn120_v2.params import GenesisSpec, Params
from sn120_v2.types import Entry, LoRAArtifact, Registration, RoundTicket, TrainReport


def head():
    return genesis_head(GenesisSpec("model", "revision", "a" * 64, "b" * 64, "validator"), 0)


def artifact(parent):
    files = {"adapter_model.safetensors": "6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b"}
    return LoRAArtifact(
        lora_hash=manifest_digest(files),
        files={"adapter_model.safetensors": "6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b"},
        sizes={"adapter_model.safetensors": 1}, prefix="local/loras/b",
        head_version_id=parent.version_id, batch_sha256="b", recipe_id="recipe", rank=1,
        alpha=1.0, target_modules=(), report=TrainReport(seed=1, steps=1, loss=0.0, step_norm=0.0,
        norm_before_cap=0.0, truncated_rows=0, dropped_rows=0, tokens=1, wall_s=0.0,
        gpu_class="cpu", image_digest="image"))


def bare_backend(tmp_path):
    inputs = SimpleNamespace(local_store=None, params=Params(), head=head())
    backend = ProductionBackend.__new__(ProductionBackend)
    backend.inputs, backend.params, backend.head = inputs, inputs.params, inputs.head
    backend.last_folded_head = backend.head
    backend.head_history = {backend.head.version_id: backend.head}
    backend.fold_error = None
    backend.models, backend.by_gpu = {}, {}
    backend.gpus = [0, 1]
    backend.config = SimpleNamespace(work_dir=tmp_path)
    backend.king_model = "null"
    backend.stream_seed = "test"
    backend._king_codes = []
    backend._king_ticket_cache = None
    backend._counter = 0
    return backend


def test_local_store_routes_every_mutation_below_local():
    calls = []
    local = SimpleNamespace(put=lambda *args: calls.append(args), put_file=lambda *args: calls.append(args),
                            copy=lambda *args: calls.append(args), delete=lambda *args: calls.append(args))
    store = LocalOutputStore(object(), local)
    store.put("local/a", b"a")
    assert calls == [("local/a", b"a")]
    for key in ("public/a", "private/a"):
        with pytest.raises(ConfigError):
            store.put(key, b"not allowed")
    with pytest.raises(ConfigError):
        store.copy("local/a", "public/a")


def test_live_training_returns_frozen_replacement_without_mutation(tmp_path):
    backend = bare_backend(tmp_path)
    frozen = SimpleNamespace(reg=Registration(1, "hk", 0), hotkey="hk")
    batch = Batch("b", "hk", 1, 0, "", batch_sha256="b", frozen=frozen)
    trained = artifact(backend.head)
    backend.trainer = SimpleNamespace(train=lambda request: trained)
    updated, result = backend.train(batch, 0, backend.head.version_id, tmp_path)
    assert result is trained and updated.lora_hash == trained.lora_hash
    assert updated.trained_artifact is trained
    assert batch.lora_hash == "" and batch.trained_artifact is None


def test_crown_folds_locally_and_failure_keeps_intake_on_folded_head(tmp_path):
    from sn120_v2.continuous.engine import Batch, Seat
    from sn120_v2.headlog import fold_head
    for succeeds in (True, False):
        backend = bare_backend(tmp_path)
        trained = artifact(backend.head)
        frozen = SimpleNamespace(hotkey="hk")
        ticket = SimpleNamespace(entries=(Entry(0, Registration(1, "hk", 0), frozen),))
        backend.models["b"] = {"artifact": trained, "ticket": ticket, "tested": SimpleNamespace()}
        seat = Seat(Batch("b", "hk", 1, 0, trained.lora_hash), 0, 0, 0,
                    backend.head.version_id, 0, trained.lora_hash, "version")
        def fold(stacked, params, prefix, tested):
            assert prefix.startswith("local/folds/")
            if not succeeds:
                raise RuntimeError("fold unavailable")
            return SimpleNamespace(parent_version_id=stacked.version_id, base_hash="new-base",
                                   base_fp32_master_digest="new-master")
        backend.folder = SimpleNamespace(fold=fold)
        stacked_version = backend.promote(seat)
        assert stacked_version != backend.last_folded_head.version_id
        assert backend.head.loras == ()
        assert (backend.fold_error is None) == succeeds
        if succeeds:
            assert backend.head.base_hash == "new-base"


def test_kl_stops_all_servers_uses_selected_gpus_and_restores(tmp_path):
    backend = bare_backend(tmp_path)
    calls = []
    backend.by_gpu = {0: "null", 1: "b"}
    backend.evaluator = SimpleNamespace(close_one=lambda gpu: calls.append(("close", gpu)))
    backend.serve_initial = lambda gpu, model, work: calls.append(("serve", gpu, model))
    def measure(ticket, entries, outcomes, tested):
        assert ticket.params.n_gpus == 2
        assert not backend.by_gpu
        calls.append(("measure", len(entries)))
        return {"entries": {}}
    backend.kl_runner = SimpleNamespace(measure=measure)
    @dataclasses.dataclass(frozen=True)
    class Ticket:
        params: Params
    ticket = Ticket(Params())
    backend._measure_kl(ticket, SimpleNamespace(queue_pos=0), "P", SimpleNamespace())
    assert calls == [("close", 0), ("close", 1), ("measure", 1),
                     ("serve", 0, "null"), ("serve", 1, "b")]


def test_generation_reset_and_dedup_restore(tmp_path, monkeypatch):
    backend = bare_backend(tmp_path)
    ticket = SimpleNamespace(head=backend.head)
    backend.models["b"] = {"outcomes": ["P"], "king_outcomes": ["F"], "kl": {}, "ticket": ticket}
    backend.reset_generation()
    assert backend.models["b"]["outcomes"] == []
    assert backend.models["b"]["king_outcomes"] == []
    assert backend.models["b"]["kl"] is None
    raw = b'{"rollouts": [{"prompt": "p", "completion": "c"}]}'
    local = SimpleNamespace(exists=lambda key: True, get=lambda key: raw)
    inputs = LiveInputs(object(), local, tmp_path)
    monkeypatch.setattr("sn120_v2.continuous.live.normalized_rollouts", lambda raw: "normalized")
    # A seat that was still serving at a restart is retried; a concluded one is served.
    inputs.restore([SimpleNamespace(kind="seat_serving", data={"batch_id": "a"})])
    assert inputs.served == set()
    inputs.restore([SimpleNamespace(kind="seat_removed", data={"batch_id": "b", "reason": "futility"})])
    assert inputs.served == {"b"} and inputs.served_rollouts == {"normalized"}
