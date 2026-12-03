import json

from sn120_v2.canonical import canonical_json
from sn120_v2.gpu.plan import code_digest
from sn120_v2.pertask import calibration, main, pertask_rows, write_pertask
from sn120_v2.sampling import rollout_seed
from sn120_v2.store import LocalStore

EXPECTED_CODE_DIGEST = "cac896e4"


def test_production_gpu_code_digest_unchanged():
    assert code_digest().startswith(EXPECTED_CODE_DIGEST)


def test_pertask_rows_pair_all_samples_and_keep_optional_sidecar_separate(build, tmp_path):
    ticket = build.ticket(1, 3)
    result = build.result(ticket, ("PPF", "PFF"), {0: ("PFF", "PPP")})
    before = (result.digest(), ticket.params.params_hash, ticket.digest())
    rows = pertask_rows(ticket, result)
    assert len(rows) == 12
    assert [row["pass"] for row in rows[:6]] == [1, 1, 0, 1, 0, 0]
    assert rows[0]["rollout_seed"] == rollout_seed("seed-0", "t000", 0)
    assert rows[-1]["model_version"].startswith(rows[-1]["model"] + ":0:hk10")
    assert all(row["at"] == result.finished_at for row in rows)
    assert before == (result.digest(), ticket.params.params_hash, ticket.digest())
    store = LocalStore(tmp_path / "store")
    assert not write_pertask(store, ticket, result, enabled=False)
    assert write_pertask(store, ticket, result, enabled=True)
    key = "private/rounds/r000001/r000001-l0/pertask.jsonl"
    assert [json.loads(line) for line in store.get(key).splitlines()] == rows


def test_environment_gate_defaults_off_and_only_exact_one_enables(build, tmp_path, monkeypatch):
    ticket = build.ticket(1, 2)
    result = build.result(ticket, "PP", {0: "PF"})
    store = LocalStore(tmp_path / "store")
    key = "private/rounds/r000001/r000001-l0/pertask.jsonl"
    monkeypatch.delenv("SN120_PERTASK_LOG", raising=False)
    assert not write_pertask(store, ticket, result)
    monkeypatch.setenv("SN120_PERTASK_LOG", "0")
    assert not write_pertask(store, ticket, result)
    monkeypatch.setenv("SN120_PERTASK_LOG", "true")
    assert not write_pertask(store, ticket, result)
    assert not store.exists(key)
    monkeypatch.setenv("SN120_PERTASK_LOG", "1")
    assert write_pertask(store, ticket, result)
    assert store.exists(key)


def test_sidecar_errors_do_not_fail_round(build):
    class Broken:
        def put(self, *args):
            raise OSError("local disk")
    ticket = build.ticket(1, 2)
    result = build.result(ticket, "PP", {0: "PF"})
    assert not write_pertask(Broken(), ticket, result, enabled=True)


def test_submit_result_calls_sidecar_after_verification(build, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sn120_v2 import controller as production_controller
    from sn120_v2 import layout, pertask

    ticket = build.ticket(1, 2)
    result = build.result(ticket, "PP", {0: "PF"})
    calls = []

    def check(sealed_ticket, sealed_result):
        calls.append(("checked", sealed_ticket, sealed_result))

    def sidecar(store, sealed_ticket, sealed_result):
        calls.append(("sidecar", sealed_ticket, sealed_result))
        return True

    monkeypatch.setattr(production_controller, "check_result", check)
    monkeypatch.setattr(pertask, "write_pertask", sidecar)
    lease = SimpleNamespace(lease_id=ticket.lease_id, status="open", expires_at=100)
    record = SimpleNamespace(round_id=ticket.round_id, decision=None, leases=(lease,),
                             head_version_id=ticket.head.version_id)
    instance = SimpleNamespace(state=SimpleNamespace(round=record, head=ticket.head),
                               store=LocalStore(tmp_path / "store"),
                               _ticket=lambda record, lease: ticket,
                               _settle=lambda now: calls.append(("settled", now)))
    production_controller.Controller.submit_result(instance, result, 1)
    assert calls == [("checked", ticket, result), ("sidecar", ticket, result), ("settled", 1)]
    assert instance.store.exists(layout.sealed_result(ticket.round_id, ticket.lease_id))
    assert record.decision is None


def test_local_backfill_and_synthetic_null_calibration(build, tmp_path):
    ticket = build.ticket(1, 3)
    result = build.result(ticket, ("PPF", "PFF"), {0: "PPP"})
    root = tmp_path / "copies"
    root.mkdir()
    (root / "ticket.json").write_bytes(ticket.to_json())
    (root / "result.json").write_bytes(result.to_json())
    out = tmp_path / "rows.jsonl"
    assert main(["backfill", "--store-dir", str(root), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    report = calibration(rows, alpha=.1)
    assert report["concatenated"]["n"] == 3
    assert report["rounds"]["r000001"]["mean"] == 1 / 3
    assert main(["calibrate", str(out)]) == 0
