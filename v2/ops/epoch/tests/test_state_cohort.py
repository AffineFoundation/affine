import json

import pytest

from sn120_epoch import cohort, state as st


def test_block_anchor():
    assert cohort.block_to_unix(9715469) == 1797189900
    assert cohort.block_to_unix(9715479) == 1797189900 + 120


def test_pay_times_fifo_per_coldkey():
    credits = [{"coldkey": "C", "block": 9715469, "nano": 10}, {"coldkey": "C", "block": 9715569, "nano": 10}]
    debits = [{"coldkey": "C", "hotkey": "h1", "batch_sha256": "a" * 64, "nano": 10, "seat": "s1", "seated_utc": "1"},
              {"coldkey": "C", "hotkey": "h2", "batch_sha256": "b" * 64, "nano": 10, "seat": "s2", "seated_utc": "2"},
              {"coldkey": "C", "hotkey": "h3", "batch_sha256": "c" * 64, "nano": 10, "seat": "s3", "seated_utc": "3"},
              {"coldkey": "D", "hotkey": "h4", "batch_sha256": "d" * 64, "nano": 0, "seat": "s4", "exempt": True}]
    pays = cohort.pay_times(debits, credits)
    assert pays == {"s1": 1797189900, "s2": 1797189900 + 1200, "s3": None, "s4": None}
    assert cohort.confirm_ts(100, None, True) == 100
    assert cohort.confirm_ts(100, 50, False) == 100 and cohort.confirm_ts(100, 150, False) == 150


def q(uid, hotkey, batch, checked, **kw):
    row = {"uid": uid, "hotkey": hotkey, "batch_sha256": batch, "checked_at": checked, "coldkey": "C",
           "file_valid": True, "file_verdict": "valid", "held": False, "position": uid, "fee": "charged"}
    row.update(kw)
    return row


def d(hotkey, batch, seat, **kw):
    return {"coldkey": "C", "hotkey": hotkey, "batch_sha256": batch, "nano": 0, "exempt": True, "seat": seat, **kw}


def test_build_cohort_order_exclusions_cap_and_swap():
    hA, hB, hC, hD, hE = (f"5H{c}{'x' * 46}" for c in "ABCDE")
    queue = {"queue": {"line": [
        q(3, hA, "a" * 64, 300), q(1, hB, "b" * 64, 100), q(2, hC, "c2" * 32, 900),
        q(4, hD, "d" * 64, 50, held=True), q(5, hE, "e" * 64, 60, file_valid=False),
        q(6, "5Hzz", "f" * 64, 70)], "files": {"verdicts": [q(3, hA, "a" * 64, 250)]}}}
    debits = [d(hA, "a" * 64, "sA"), d(hB, "b" * 64, "sB"), d(hC, "c1" * 32, "2-" + hC[:8] + "-c1c1c1c1"),
              d(hD, "d" * 64, "sD")]
    aborted = [{"seat": "2-" + hC[:8] + "-c1c1c1c1", "uid": 2, "hotkey": hC, "batch_sha256": "c1" * 32, "checked_at": 10}]
    out, overflow, excl = cohort.build_cohort(queue, debits, [], [], epoch_id=1, aborted=aborted, cap=2)
    # C keeps its original upload time (10) but takes the newer batch.
    assert [e["uid"] for e in out] == [2, 1] and [e["uid"] for e in overflow] == [3]
    c = out[0]
    assert c["source"] == "carry_interrupted" and c["swapped_from"] == "c1" * 32 and c["batch_sha256"] == "c2" * 32
    assert c["seat"] == f"2-{hC[:8]}-c2c2c2c2-e0001" and c["queue_pos"] == 1
    assert out[1]["confirm_ts"] == 100 and overflow[0]["confirm_ts"] == 250
    reasons = {e["uid"]: e["reason"] for e in excl}
    assert reasons == {4: "held", 5: "file_not_valid", 6: "no_fee_debit"}

    # Ledger: swapped once and consumed credits are honoured.
    ledger = [{"kind": "credit_swapped", "credit": "2-" + hC[:8] + "-c1c1c1c1"},
              {"kind": "credit_consumed", "credit": "sB"}]
    out, _, excl = cohort.build_cohort(queue, debits, [], ledger, epoch_id=2, aborted=aborted)
    c = next(e for e in out if e["uid"] == 2)
    assert c["swapped_from"] is None and c["batch_sha256"] == "c1" * 32
    assert {"uid": 1, "hotkey": hB, "reason": "credit_used"} in excl

    disq = {"schema": "sn120-disqualified-seats-1", "seats": {f"3-{hA[:8]}-aaaaaaaa": {"reason": "copy"}}}
    out, _, excl = cohort.build_cohort(queue, debits, [], [], epoch_id=1, disqualified=disq)
    assert 3 not in [e["uid"] for e in out] and {"uid": 3, "hotkey": hA, "reason": "disqualified"} in excl


def test_unpaid_debit_is_excluded():
    queue = {"queue": {"line": [q(1, "5Hpay", "a" * 64, 5)]}}
    debits = [{"coldkey": "C", "hotkey": "5Hpay", "batch_sha256": "a" * 64, "nano": 10, "seat": "s"}]
    out, _, excl = cohort.build_cohort(queue, debits, [], [], epoch_id=1)
    assert out == [] and excl[0]["reason"] == "fee_unpaid"
    credits = [{"coldkey": "C", "block": 9715569, "nano": 10}]
    out, _, _ = cohort.build_cohort(queue, debits, credits, [], epoch_id=1)
    assert out[0]["confirm_ts"] == 1797189900 + 1200


def test_state_transitions_and_atomic_files(tmp_path):
    s = st.new_state(1, head_version_id="h" * 64, king={}, draw={"n_tasks": 4000}, king_bank={}, config={})
    with pytest.raises(st.EpochStateError):
        st.transition(s, "closed")
    s = st.transition(s, "open", "2026-12-14T17:00:00Z")
    assert s["opened_at"] == "2026-12-14T17:00:00Z"
    s["cohort"] = [{"seat": "x", "status": "waiting", "queue_pos": 1}]
    s2 = st.set_entry_status(s, "x", "running")
    assert s["cohort"][0]["status"] == "waiting" and s2["cohort"][0]["status"] == "running"
    with pytest.raises(st.EpochStateError):
        st.set_entry_status(st.set_entry_status(s2, "x", "done"), "x", "running")
    st.save(tmp_path, s2)
    assert st.active(tmp_path)["epoch_id"] == 1 and st.epoch_ids(tmp_path) == [1]
    assert json.loads(st.state_path(tmp_path, 1).read_text())["schema"] == "sn120-epoch-v1"
    assert not [p for p in st.epochs_dir(tmp_path).iterdir() if p.name.endswith(".tmp")]
    st.event(tmp_path, 1, "step", step="created")
    assert st.steps_done(tmp_path, 1) == {"created"}
