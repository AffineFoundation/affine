"""Channel 1 intake wired into open_epoch: snapshot, verification, duplicate/tamper rejection, presigned publishing."""
from __future__ import annotations

import hashlib
import json

import pytest
from nacl.signing import SigningKey

from conftest import outcome
from sn120_epoch import channel1, channel1_intake as ci, close_epoch, open_epoch, presigned, state as st
from test_e2e import build as build_e2e_cfg, run_dispatch


def miner(seed: int) -> tuple[SigningKey, str]:
    sk = SigningKey(bytes([seed]) * 32)
    return sk, presigned.encode_ss58_public_key(bytes(sk.verify_key))


class FakeReader:
    def __init__(self, block, metagraph, rows):
        self.block, self.mg, self.rows = block, dict(metagraph), list(rows)
        self.calls = 0

    def current_block(self):
        return self.block

    def metagraph(self):
        return dict(self.mg)

    def channel_commitments(self, hotkeys, channel):
        self.calls += 1
        assert channel == 1
        return [r for r in self.rows if r.hotkey in set(hotkeys)]


def row(epoch, uid, hotkey, data, block, *, sha=None, key=None):
    sha = sha or hashlib.sha256(data).hexdigest()
    key = key or presigned.submission_object_key(epoch, uid, hotkey)
    return ci.RawChannelCommitment(hotkey, block, channel1.encode_commitment_payload(epoch, sha, key)["fields"])


def batch(hotkey, tag):
    return json.dumps({"hotkey": hotkey, "prompts": [tag], "rewards": [1.0]}).encode()


def setup(tmp_path, **intake):
    cfg_path = build_e2e_cfg(tmp_path, "positive_delta")
    data = json.loads(cfg_path.read_text())
    data["intake"] = {"mode": "channel1", "epoch1_open_block": 1000, **intake}
    cfg_path.write_text(json.dumps(data))
    return cfg_path


APPLY = ["--apply", "--i-have-owner-decision"]


def scenario():
    keys = {uid: miner(uid)[1] for uid in (1, 2, 3, 4, 5, 6)}
    mg = {0: miner(200)[1], **keys}
    objs, rows = {}, []
    # uid 1: valid, earliest
    b1 = batch(keys[1], "one"); k1 = presigned.submission_object_key(1, 1, keys[1]); objs[k1] = b1
    rows.append(row(1, 1, keys[1], b1, 1010))
    # uid 2: hotkey-swapped clone of uid 1's batch -> duplicate
    b2 = batch(keys[2], "one"); k2 = presigned.submission_object_key(1, 2, keys[2]); objs[k2] = b2
    rows.append(row(1, 2, keys[2], b2, 1020))
    # uid 3: tampered object (sha mismatch)
    b3 = batch(keys[3], "three"); k3 = presigned.submission_object_key(1, 3, keys[3]); objs[k3] = b3 + b" "
    rows.append(row(1, 3, keys[3], b3, 1030))
    # uid 4: committed but never uploaded
    rows.append(row(1, 4, keys[4], batch(keys[4], "four"), 1040))
    # uid 5: valid, later
    b5 = batch(keys[5], "five"); k5 = presigned.submission_object_key(1, 5, keys[5]); objs[k5] = b5
    rows.append(row(1, 5, keys[5], b5, 1050))
    # uid 6: points at uid 1's object key -> wrong_object_key
    rows.append(row(1, 6, keys[6], b1, 1060, key=k1))
    # uid 5 older commitment for epoch 0 and one before the window: ignored
    rows.append(row(0, 5, keys[5], b5, 1055))
    rows.append(row(1, 1, keys[1], b1, 999))
    return keys, mg, objs, rows


def test_open_epoch_channel1_snapshot_rejects_duplicates_and_tampering(tmp_path, hooks_factory):
    cfg = setup(tmp_path, publish_presigned=True)
    keys, mg, objs, rows = scenario()
    hooks, runs = hooks_factory(tmp_path)
    hooks.channel1_reader = FakeReader(1100, mg, rows)
    hooks.fetch_submission = objs.get
    public = {}
    hooks.presign_put = lambda key, ct: f"https://private.example/{key}?sig=x"
    hooks.put_public_json = lambda key, obj: public.__setitem__(key, obj)
    out = []
    assert open_epoch.main(["--config", str(cfg), *APPLY], hooks, out.append) == 0
    state = st.load(tmp_path, 1)
    assert state["status"] == "open" and state["intake"]["mode"] == "channel1"
    assert [c["uid"] for c in state["cohort"]] == [1, 5]
    assert [c["queue_pos"] for c in state["cohort"]] == [1, 2]
    assert all(c["source"] == "channel1" for c in state["cohort"])
    reasons = {x["uid"]: x["reason"] for x in state["exclusions"]}
    assert reasons == {2: "channel1_duplicate_batch", 3: "channel1_sha256_mismatch",
                       4: "channel1_missing_object", 6: "channel1_wrong_object_key"}
    snap = json.loads(ci.snapshot_path(tmp_path, 1).read_text())
    assert snap["open_block_exclusive"] == 999 and snap["snapshot_block"] == 1100
    # next epoch window starts after this snapshot
    assert ci.load_windows(tmp_path)["2"]["open_block"] == 1100
    # presigned mailbox for epoch 2 published for every registered hotkey except UID 0
    assert presigned.presigned_manifest_key(2) in public
    for uid, hk in keys.items():
        env = public[presigned.presigned_hotkey_key(2, hk)]
        sk = miner(uid)[0]
        payload = presigned.decrypt_presigned_url(sk, env)
        assert payload["epoch"] == 2 and payload["object_key"] == presigned.submission_object_key(2, uid, hk)
    assert presigned.presigned_hotkey_key(2, mg[0]) not in public
    assert "sig=x" not in json.dumps(public[presigned.presigned_manifest_key(2)])


def test_dry_run_writes_nothing_and_prints_snapshot_summary(tmp_path, hooks_factory):
    cfg = setup(tmp_path)
    keys, mg, objs, rows = scenario()
    hooks, _ = hooks_factory(tmp_path)
    hooks.channel1_reader = FakeReader(1100, mg, rows)
    hooks.fetch_submission = objs.get
    out = []
    assert open_epoch.main(["--config", str(cfg), "--dry-run"], hooks, out.append) == 0
    printed = json.loads("\n".join(out[: out.index("dry-run: nothing written")]))
    assert printed["intake_mode"] == "channel1"
    assert printed["channel1_snapshot"]["accepted"] == 2 and printed["channel1_snapshot"]["rejected"] == 4
    assert not ci.snapshot_path(tmp_path, 1).exists()
    assert st.latest(tmp_path) is None


def test_missing_reader_or_window_fails_closed(tmp_path, hooks_factory):
    cfg = setup(tmp_path)
    hooks, _ = hooks_factory(tmp_path)
    out = []
    assert open_epoch.main(["--config", str(cfg), *APPLY], hooks, out.append) == 1
    assert any("channel1 intake" in line for line in out)
    data = json.loads(cfg.read_text()); data["intake"]["epoch1_open_block"] = None; cfg.write_text(json.dumps(data))
    keys, mg, objs, rows = scenario()
    hooks.channel1_reader = FakeReader(1100, mg, rows); hooks.fetch_submission = objs.get
    out = []
    assert open_epoch.main(["--config", str(cfg), *APPLY], hooks, out.append) == 1
    assert any("epoch1_open_block" in line for line in out)
    assert st.latest(tmp_path) is None


def test_chain_failure_is_a_problem_not_an_empty_cohort(tmp_path, hooks_factory):
    cfg = setup(tmp_path)
    hooks, _ = hooks_factory(tmp_path)

    class Broken(FakeReader):
        def channel_commitments(self, hotkeys, channel):
            raise ConnectionError("rpc down")

    hooks.channel1_reader = Broken(1100, {}, [])
    hooks.fetch_submission = lambda k: None
    out = []
    assert open_epoch.main(["--config", str(cfg), *APPLY], hooks, out.append) == 1
    assert any("chain read failed" in line for line in out)


def test_second_epoch_window_starts_after_previous_snapshot_and_frozen_snapshot_is_reused(tmp_path, hooks_factory):
    cfg = setup(tmp_path)
    keys, mg, objs, rows = scenario()
    hooks, _ = hooks_factory(tmp_path, seeds=("seedfresh2", "seedfresh3"))
    reader = FakeReader(1100, mg, rows)
    hooks.channel1_reader = reader
    hooks.fetch_submission = objs.get
    assert open_epoch.main(["--config", str(cfg), *APPLY], hooks, lambda *_: None) == 0
    # finish epoch 1 with no completed seats
    s = st.load(tmp_path, 1)
    for item in s["cohort"]:
        item["status"] = "invalid"
    st.save(tmp_path, s)
    assert close_epoch.main(["--config", str(cfg), "--root", str(tmp_path), "--apply"], hooks, lambda *_: None) == 0
    assert st.load(tmp_path, 1)["status"] == "closed"
    data = json.loads(cfg.read_text()); data.update(bank_building=True, king_bank_name="e2bank"); cfg.write_text(json.dumps(data))
    # epoch 2: uid 5 committed at block 1100 (belongs to epoch 1's window: excluded), uid 1 at 1101 counts
    b1 = batch(keys[1], "e2-one"); k1 = presigned.submission_object_key(2, 1, keys[1]); objs[k1] = b1
    b5 = batch(keys[5], "e2-five"); k5 = presigned.submission_object_key(2, 5, keys[5]); objs[k5] = b5
    reader.block = 1200
    reader.rows = [row(2, 5, keys[5], b5, 1100), row(2, 1, keys[1], b1, 1101)]
    out = []
    rc = open_epoch.main(["--config", str(cfg), *APPLY], hooks, out.append)
    assert rc == 0, "\n".join(out)
    s2 = st.load(tmp_path, 2)
    assert [c["uid"] for c in s2["cohort"]] == [1]
    snap = json.loads(ci.snapshot_path(tmp_path, 2).read_text())
    assert snap["open_block_exclusive"] == 1100 and snap["snapshot_block"] == 1200


def test_legacy_mode_is_unchanged_and_config_validation():
    from sn120_epoch import config
    assert config.load()["intake"]["mode"] == "legacy"
    for bad in ({"mode": "other"}, {"publish_presigned": True}, {"channel": 0}, {"epoch1_open_block": -1}):
        with pytest.raises(config.ConfigError):
            config.load(overrides={"intake": bad})


def test_finney_reader_parses_storage_rows_without_network():
    class Res:
        def __init__(self, v): self.value = v

    keys, mg, objs, rows = scenario()

    class Sub:
        def get_block_number(self, _): return 1100
        def query_map(self, module, item, params, page_size=256):
            assert (module, item, params) == ("SubtensorModule", "Keys", [120])
            return [(Res(uid), Res(hk)) for uid, hk in mg.items()]
        def query(self, module, item, params):
            assert module == "Commitments" and item == "ChannelCommitmentOf" and params[2] == 1
            for r in rows:
                if r.hotkey == params[1] and r.block == 1010:
                    return Res({"block": r.block, "info": {"fields": r.fields}})
            return Res(None)

    reader = ci.FinneyChannel1Reader(Sub())
    assert reader.current_block() == 1100
    assert reader.metagraph() == mg
    got = reader.channel_commitments(sorted(mg.values()), 1)
    assert [g.block for g in got] == [1010]
    parsed = ci.parse_rows(got, mg, 1)
    assert parsed[0].uid == 1 and parsed[0].epoch == 1
