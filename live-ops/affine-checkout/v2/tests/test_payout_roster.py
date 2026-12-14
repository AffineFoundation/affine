"""The optional payout roster of the weights writer: a local grant that never touches the journal."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from sn120_v2.chain import FakeChain
from sn120_v2.params import Params
from sn120_v2.weights_writer import ROSTER_FILE, ROSTER_SCHEMA, View, effective_payout, load_roster, main, read_view

from test_weights_writer import HOUR_BLOCKS, Rig, king

TOP = [(799, 3.267), (544, 2.357), (530, 2.151), (267, 1.708), (331, 1.537), (944, 1.477), (238, 1.474), (704, 1.37), (215, 1.323), (107, 1.29)]


def write_roster(state_dir, uids=TOP, anchor="r000288", **over):
    body = {"schema": ROSTER_SCHEMA, "anchor_round": anchor, "label": "test epoch",
            "entries": [{"uid": uid, "hotkey": f"hk{uid}", "z": z, "label": f"c{uid}"} for uid, z in uids]} | over
    (state_dir / ROSTER_FILE).write_text(json.dumps(body), encoding="utf-8")


def roster_rig(tmp_path, real=None, nulls=()) -> Rig:
    rig = Rig(tmp_path)
    rig.chain = FakeChain({uid: f"hk{uid}" for uid in range(1000)}, "hk0")
    rig.kings = real if real is not None else [king(685, 281), king(799, 287)]
    pinned = Params(null_prune_from_round="r000098")  # the journal's own params keep pruning on
    rig.load_kings = lambda: View(tuple(rig.kings), "hk0", pinned, "a test", tuple(nulls), *load_roster(tmp_path))
    return rig


def test_the_top_ten_split_the_weight_and_685_drops_out(tmp_path):
    write_roster(tmp_path)
    rig = roster_rig(tmp_path, nulls=[f"r{n:06d}" for n in range(100, 288, 2)])  # many judged nulls: they must not prune
    assert rig.run().status == "set"
    assert rig.chain.weights == {uid: pytest.approx(0.1) for uid, _ in TOP}
    assert 685 not in rig.chain.weights and sum(rig.chain.weights.values()) == pytest.approx(1.0)
    assert rig.last_valid() and load_roster(tmp_path)[0].anchor_round == "r000288"


def test_without_the_file_the_journal_rules_apply_unchanged(tmp_path):
    rig = roster_rig(tmp_path, nulls=[f"r{n:06d}" for n in range(282, 287)])
    assert rig.run().status == "set"
    assert rig.chain.weights == {799: 0.5, 685: 0.5}  # the journal's null pruning still applies: the older kings were pruned


def test_a_later_real_crown_pushes_out_the_lowest_z_entry(tmp_path):
    write_roster(tmp_path)
    rig = roster_rig(tmp_path, real=[king(685, 281), king(799, 287), king(900, 290)])
    assert rig.run().status == "set"
    assert set(rig.chain.weights) == {uid for uid, _ in TOP if uid != 107} | {900}
    assert all(weight == pytest.approx(0.1) for weight in rig.chain.weights.values())


def test_real_crowns_at_or_before_the_anchor_are_replaced_by_the_roster(tmp_path):
    view = View((king(685, 281), king(900, 288), king(901, 289)), "hk0", Params(), "a test", (), *_loaded(tmp_path))
    kings, nulls, params = effective_payout(view, Params())
    assert [k.uid for k in kings][-1] == 901 and 685 not in [k.uid for k in kings] and 900 not in [k.uid for k in kings]
    assert nulls == [] and not params.null_prune_from_round
    assert [k.uid for k in kings][:10] == [107, 215, 704, 238, 944, 331, 267, 530, 544, 799]  # highest z is the newest


def _loaded(tmp_path):
    write_roster(tmp_path)
    return load_roster(tmp_path)


def test_an_entry_whose_hotkey_left_its_uid_drops_and_the_rest_split(tmp_path):
    write_roster(tmp_path)
    rig = roster_rig(tmp_path)
    rig.chain.keys[544] = "a-new-miner"
    assert rig.run().status == "set"
    assert 544 not in rig.chain.weights and all(w == pytest.approx(1 / 9) for w in rig.chain.weights.values()) and len(rig.chain.weights) == 9


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: (d / ROSTER_FILE).write_text("{not json"),
        lambda d: write_roster(d, schema="other"),
        lambda d: write_roster(d, anchor="288"),
        lambda d: write_roster(d, uids=TOP + [(852, 1.28)]),  # 11 entries, window 10
        lambda d: write_roster(d, uids=TOP[:9] + [(799, 1.0)]),  # a UID twice
        lambda d: write_roster(d, uids=TOP[:9] + [(0, 1.0)]),  # UID 0 is never paid
        lambda d: write_roster(d, entries=[]),
    ],
)
def test_a_bad_roster_defers_and_the_last_valid_weights_stay(tmp_path, damage):
    rig = roster_rig(tmp_path)
    assert rig.run().status == "set" and rig.chain.weights == {799: 0.5, 685: 0.5}
    before = dict(rig.chain.weights)
    rig.chain.advance(HOUR_BLOCKS)
    damage(tmp_path)
    receipt = rig.run()
    assert receipt.status == "deferred" and "the last valid weights stay" in receipt.reason
    assert rig.chain.weights == before and rig.chain.submissions == 1


def test_the_roster_leaves_the_journal_and_the_kings_list_untouched(tmp_path):
    write_roster(tmp_path)
    journal = tmp_path / "journal.jsonl"
    journal.write_text('{"k":1}\n')
    digest = hashlib.sha256(journal.read_bytes()).hexdigest()
    rig = roster_rig(tmp_path)
    kings_before = tuple(rig.kings)
    view = rig.load_kings()
    effective_payout(view, Params())
    assert rig.run().status == "set"
    assert view.kings == kings_before and tuple(rig.kings) == kings_before
    assert hashlib.sha256(journal.read_bytes()).hexdigest() == digest
