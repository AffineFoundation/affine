"""SPRT docs round 3: the parameter table states every ``sprt_*`` value, ``contract.sprt`` is the live rule and
``contract.crown_confirmation`` is a retired marker, the two notes, and readers of the new mining.json."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from sn120_v2 import layout, sprt
from sn120_v2.params import Params
from sn120_v2.publisher import (CONFIRMATIONS_NOTE, NOT_USED_UNDER_SPRT, SPRT_GO_LIVE, SPRT_TABLE_KEYS, OWN_KEYS,
                                check_pair, contract, digest, llms_text, render, stated_params)
from sn120_v2.sim import SimWorld, sim_params

V2 = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("affine_miner_tool_docs3", V2 / "miner" / "affine_miner.py")
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)


def sprt_world(tmp_path: Path) -> SimWorld:
    """The SPRT-on world of test_sprt.py (alpha 0.08, delta1 0.05, shared_sd 0), built here so this file imports no test module."""
    from sn120_v2.controller import HeadPublish
    from sn120_v2.headchain import ChainWriter
    from sn120_v2.publisher import StorePublisher

    world = SimWorld(tmp_path / "world", sim_params(crown_gate="argmax_symmetric", batch_cap=6))
    world.controller.publisher = StorePublisher(world.store, "https://files.example")
    world.controller.head = HeadPublish(chain=ChainWriter(world.store))
    on = dataclasses.replace(world.controller.params, sprt_alpha=0.08, sprt_delta1=0.05, sprt_shared_sd=0.0)
    world.controller.set_params(on, world.clock())
    world.params = world.controller.params
    return world


def sprt_live_world(tmp_path: Path) -> SimWorld:
    """A world whose ``sprt_*`` values are the live ones: ``sprt_alpha`` 0.08, every other one at its default."""
    world = sprt_world(tmp_path)
    on = dataclasses.replace(world.controller.params, **{name: Params.__dataclass_fields__[name].default
                                                         for name in SPRT_TABLE_KEYS if name != "sprt_alpha"})
    world.controller.set_params(on, world.clock())
    world.params = world.controller.params
    return world


def published(world: SimWorld) -> tuple[bytes, bytes, dict, str]:
    raw, text = world.store.get(layout.MINING_JSON), world.store.get(layout.LLMS_TXT)
    return raw, text, json.loads(raw), text.decode()


def played(world: SimWorld) -> SimWorld:
    for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
        world.register(uid, quality)
    world.round()
    world.round()
    return world


def test_live_params_table_states_every_sprt_value_and_marks_the_old_rule(tmp_path):
    world = played(sprt_live_world(tmp_path))
    raw, text, doc, words = published(world)
    assert doc["params_hash"] == world.params.params_hash == Params.from_public_dict(doc["params"]).params_hash
    assert {key for key in doc["params"] if key.startswith("sprt_")} == {"sprt_alpha"}, "defaults stay out of params"
    stated = stated_params(words)
    assert {name: stated[name] for name in SPRT_TABLE_KEYS} == {
        "sprt_alpha": "0.08", "sprt_beta": "0.1", "sprt_delta1": "0.01", "sprt_shared_sd": "0.006",
        "sprt_min_rounds": "2", "sprt_carry_cap": "4", "sprt_clip_z": "4"}
    assert stated["z_bar"] == f"{world.params.z_bar:g} {NOT_USED_UNDER_SPRT}" and stated["z_field_bar"].endswith(NOT_USED_UNDER_SPRT)
    assert not any(name in stated for name in ("z_crown", "confirm_next_round", "merge_after_confirm"))
    assert "are left out of mining.json `params`" in words and "the `sprt` object of mining.json lists all of them" in words
    assert "`min_scored_tasks`. Its se must be positive" in words and "`min_scored_tasks`. its se" not in words
    assert check_pair(raw, text) == []
    assert doc["sprt"]["params_note"].startswith("the sprt_* parameters at their default (sprt_beta, sprt_delta1,")


def test_check_pair_reads_the_sprt_values_from_the_sprt_object(tmp_path):
    world = played(sprt_live_world(tmp_path))
    raw, text, doc, _ = published(world)
    doc["sprt"]["beta"] = 0.2
    old_digest, doc["snapshot_digest"] = doc["snapshot_digest"], digest({key: value for key, value in doc.items() if key not in OWN_KEYS})
    problems = check_pair(json.dumps(doc).encode(), text.replace(old_digest.encode(), doc["snapshot_digest"].encode()), whole_text=False)
    assert problems == ["`sprt_beta`: llms.txt states 0.1, mining.json has 0.2"]
    bar = f"{world.params.z_bar:g}"
    unmarked = text.decode().replace(f"| `z_bar` | {bar} {NOT_USED_UNDER_SPRT} |", f"| `z_bar` | {bar} |").encode()
    assert check_pair(raw, unmarked, whole_text=False) == [f"`z_bar`: llms.txt states {bar}, mining.json has {bar} {NOT_USED_UNDER_SPRT}"]


def test_contract_sprt_and_the_retired_crown_confirmation(tmp_path):
    world = played(sprt_world(tmp_path))
    raw, text, doc, words = published(world)
    block, old = doc["contract"]["sprt"], doc["contract"]["crown_confirmation"]
    assert block["enabled"] is True and block["rule"] == "sprt" and block["since"] == SPRT_GO_LIVE
    for key in ("step", "bounds", "crown_rule", "carry_rule", "restart_rule", "payout", "no_decision_max", "public_carried_fields"):
        assert block[key], key
    assert old == {"enabled": False, "retired": True, "retired_at": "2026-12-05T22:21:51Z", "replaced_by": "contract.sprt",
                   "note": "the next-round confirmation rule applied only to crowns before 2026-12-05T22:21:51Z; "
                           "crowns are now paid at the crown (contract.sprt)"}
    assert doc["confirmations_note"] == CONFIRMATIONS_NOTE == (
        "history: crowns before 2026-12-05T22:21:51Z, next-round confirmation rule; not the current rule")
    assert json.loads(world.store.get(layout.CONFIRMATION_STATS)) == doc["confirmations"], "confirmations unchanged"
    assert "confirmations_note" not in doc["confirmations"]
    assert "`contract.sprt`" in words and "`confirmations_note`" in words
    assert check_pair(raw, text) == []


def test_sprt_off_has_no_new_keys(tmp_path):
    for n, changes in enumerate(({}, {"confirm_next_round": True, "merge_after_confirm": True, "z_crown": 1.5})):
        params = sim_params(crown_gate="argmax_symmetric", batch_cap=6, **changes)
        world = SimWorld(tmp_path / f"world{n}", params)
        world.register(1, 0.3)
        world.round()
        doc = json.loads(render(world.publisher.snapshots[-1])[0])
        assert "sprt" not in doc["contract"] and "confirmations_note" not in doc and "sprt" not in doc
        assert "retired" not in doc["contract"]["crown_confirmation"]
        assert NOT_USED_UNDER_SPRT not in llms_text(doc) and "Its se must be positive" not in llms_text(doc)
        assert contract(params, "")["crown_confirmation"]["enabled"] is bool(changes)


def test_readers_parse_the_new_document(tmp_path):
    world = played(sprt_live_world(tmp_path))
    raw, _, doc, _ = published(world)
    path = tmp_path / "mining.json"
    path.write_bytes(raw)
    assert sprt.config_from_mining(doc) == world.params.sprt_config()
    assert "alpha      0.08" in sprt.show_text(doc, sprt.config_from_mining(doc), str(path))
    params, head = tool.load_contract(str(path))
    assert params.params_hash == world.params.params_hash and head.version_id == doc["head"]["head"]["version_id"]


def test_replicate_contract_parses_the_new_document(tmp_path, monkeypatch):
    pytest.importorskip("torch")  # sn120_v2.replicate needs the gpu extra
    world = played(sprt_live_world(tmp_path))
    path = tmp_path / "mining.json"
    path.write_bytes(world.store.get(layout.MINING_JSON))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=None))
    from sn120_v2.replicate import Contract
    assert Contract.load(str(path)).params.params_hash == world.params.params_hash


# mining.json and confirmation-stats.json of the SPRT-off worlds of test_sprt_docs.py, rendered by the base code
# (origin/affineii/sprt, d03fae12). SPRT off, this change adds no byte to either file.
OFF_BASE_MINING_SHA256 = (
    ("2ed16d77d8f0412ccb55a4b09c4a3e0b567cf27a74aaa2d224c30a8c6532822f", "1de0fdda1522dbb81f2339bfbc5a46e6b75460f030e01670ba84e93613742128"),
    ("4eaa3279cd89ee799a13cee8b0fda81801000b1df7adad0d0be8ec88078e8939", "ffc252350efe9b16a43092bc36cd3383d475a537b06e0f3d208ef8c48f487094"),
)


def test_sprt_off_mining_json_is_byte_identical_to_the_base(tmp_path):
    from sn120_v2.controller import HeadPublish
    from sn120_v2.headchain import ChainWriter
    from sn120_v2.publisher import StorePublisher

    shas = []
    for n, changes in enumerate(({}, {"confirm_next_round": True, "merge_after_confirm": True, "z_crown": 1.5})):
        world = SimWorld(tmp_path / f"world{n}", sim_params(crown_gate="argmax_symmetric", batch_cap=6, **changes))
        world.controller.publisher = StorePublisher(world.store, "https://files.example")
        world.controller.head = HeadPublish(chain=ChainWriter(world.store))
        for uid, quality in ((1, 0.3), (2, 0.03), (3, -0.5)):
            world.register(uid, quality)
        for _ in range(3):
            world.round()
        shas.append(tuple(hashlib.sha256(world.store.get(key)).hexdigest() for key in (layout.MINING_JSON, layout.CONFIRMATION_STATS)))
    assert tuple(shas) == OFF_BASE_MINING_SHA256
