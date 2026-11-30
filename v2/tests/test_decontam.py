"""Shared-draw training-question decontamination and its public boundary."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from sn120_v2 import layout
from sn120_v2.canonical import canonical_json, sha256_hex
from sn120_v2.decontam import batch_exclusions, content_hash, training_prompts
from sn120_v2.envs.math_pool import MathPool, Task
from sn120_v2.errors import ConfigError
from sn120_v2.params import Params, load_params
from sn120_v2.public import snapshot
from sn120_v2.publisher import check_pair, render, stated_params
from sn120_v2.sim import SimWorld, sim_params

LIVE = Path(__file__).parent / "fixtures" / "live_params_92676f30.json"


def pool() -> MathPool:
    tasks = tuple(Task(f"gen:{i}", "gen", f"problem {i}", str(i)) for i in range(300))
    return MathPool(tasks, "test")


def body(*questions: str, version: str = "affine-batch-v3") -> dict:
    assert questions
    return {"version": version, "hotkey": "hk1", "quality": 0.0, "cap_rate": 0.0, "train": {}, "valid": True, "groups": [
        {"prompt": question, "rollouts": [{"output": "synthetic reasoning", "reward": 0}]} for question in questions
    ]}


def put_seat(world: SimWorld, uid: int, data: dict) -> None:
    world.register(uid, 0.0)
    world.store.put(layout.miner_object(f"hk{uid}"), canonical_json(data | {"hotkey": f"hk{uid}"}))
    freeze = world.admission.freeze
    def sized(reg, round_id):
        frozen = freeze(reg, round_id)
        return dataclasses.replace(frozen, n_prompts=len(data["groups"])) if frozen is not None else None
    world.admission.freeze = sized


def draw_excluding(world: SimWorld) -> set[str]:
    seen = set()
    real = world.controller.sampler.draw
    def observed(head, seed, n, exclude=frozenset()):
        seen.update(exclude)
        return real(head, seed, n, exclude)
    world.controller.sampler.draw = observed
    return seen


def test_default_hash_and_live_projection_are_pinned():
    assert Params().decontam_max_per_entry == 0 and "decontam_max_per_entry" not in Params().to_dict()
    live = load_params(LIVE)
    on = Params.from_dict(live.to_dict() | {"merge_after_confirm": True, "decontam_max_per_entry": 256})
    assert on.params_hash == "9f39ff70c8c7b3531b4941a2547416b029f60c4b032eb30ead289fd6862b8888"
    assert Params.from_dict(on.to_dict()).params_hash == on.params_hash
    for invalid in (-1, 1.5, True):
        with pytest.raises(ConfigError):
            Params(decontam_max_per_entry=invalid)


def test_content_hash_matches_copy_variant_and_never_unrelated():
    catalog = pool()
    duplicate = Task("reserve:copy", "reserve", " PROBLEM   0 ", "0")
    full = MathPool((*[catalog.task(task) for task in catalog.task_ids], duplicate), "test")
    assert content_hash("Problem 0", "0") == content_hash(" PROBLEM   0 ", " 0 ")
    assert batch_exclusions(full, body(" PROBLEM   0 "), 1) == {"gen:0", "reserve:copy"}
    assert batch_exclusions(full, body("not in catalog"), 1) == frozenset()
    rewarded = body("not in catalog")
    rewarded["groups"][0]["rollouts"] = [{"output": r"synthetic \boxed{0}", "reward": 1}]
    assert batch_exclusions(full, rewarded, 1) == frozenset()
    # A variant of a catalog question can use a rewarded boxed official answer.
    variant = body(" PROBLEM   1 ")
    variant["groups"][0]["rollouts"] = [{"output": r"synthetic \boxed{1}", "reward": 1}]
    assert batch_exclusions(full, variant, 1) == {"gen:1"}


def test_v4_sft_and_grpo_use_the_same_extraction():
    catalog = pool()
    value = {"version": "affine-batch-v4", "hotkey": "hk1", "stages": [{
        "groups": [{"prompt": "problem 0", "rollouts": [{"output": r"synthetic \boxed{0}", "reward": 1}]}],
        "sft": [{"prompt": "problem 1", "output": r"synthetic \boxed{1}"}],
    }]}
    assert batch_exclusions(catalog, value, 256) == {"gen:0", "gen:1"}


def test_cap_is_digest_order_and_independent_of_prompt_order():
    catalog = pool()
    expected = sorted(content_hash(f"problem {i}", str(i)) for i in range(8))[:3]
    selected = batch_exclusions(catalog, body(*(f"problem {i}" for i in range(8))), 3)
    assert len(selected) == 3
    wanted = {f"gen:{next(i for i in range(8) if content_hash(f'problem {i}', str(i)) == digest)}" for digest in expected}
    assert selected == wanted
    assert selected == batch_exclusions(catalog, body(*(f"problem {i}" for i in reversed(range(8)))), 3)
    assert len(batch_exclusions(catalog, body("problem 0", "problem 1"), 256)) == 2


def test_mandate_v1_v2_and_per_entry_batch_limit():
    from sn120_v2.gpu.batch import MANDATE
    prefixed = MANDATE + "\n\nproblem 0"
    for version in ("affine-batch-v1", "affine-batch-v2", "affine-batch-v3"):
        assert batch_exclusions(pool(), body(prefixed, version=version), 1) == {"gen:0"}
    assert batch_exclusions(pool(), body("problem 0", "problem 1"), 256, 1) == {
        "gen:0" if content_hash("problem 0", "0") < content_hash("problem 1", "1") else "gen:1"
    }
    assert batch_exclusions(pool(), body("problem 0", "problem 1"), 256, 0) == frozenset()
    assert batch_exclusions(pool(), body("problem 0", "problem 0"), 1) == {"gen:0"}
    assert training_prompts({"version": "affine-batch-v3", "groups": [{"prompt": "unknown", "rollouts": [{"reward": 1}]}]})


def test_regular_eval_excludes_seated_questions_and_all_entries_share_draw(tmp_path):
    world = SimWorld(tmp_path, sim_params(decontam_max_per_entry=256))
    world.controller.prompt_pool = pool()
    put_seat(world, 1, body("problem 0", "problem 1"))
    world.register(2, 0.1)
    seen = draw_excluding(world)
    record = world.round()
    assert seen == {"gen:0", "gen:1"}
    assert record.excluded_training_prompts == 2 and record.parent is None
    ticket = json.loads(world.store.get(layout.ticket(record.round_id, record.leases[0].lease_id)))
    assert len(ticket["draw"]["task_ids"]) == world.params.n_tasks
    assert not seen & set(ticket["draw"]["task_ids"])
    view = snapshot(world.controller.state, world.params, world.clock())["history"][-1]
    assert view["excluded_training_prompts"] == 2
    assert not set(view) & {"prompt", "groups", "excluded_content_hashes", "per_entry_exclusions"}
    report = json.loads(world.store.get(layout.round_file(record.round_id)))
    assert report["draw"] == ticket["draw"]
    assert "problem 0" not in json.dumps(report)


def test_confirm_unions_seat_and_pending_winner(tmp_path):
    world = SimWorld(tmp_path, sim_params(confirm_next_round=True, decontam_max_per_entry=256))
    world.controller.prompt_pool = pool()
    put_seat(world, 1, body("problem 0"))
    world.admission.upload("hk1", 0.9)
    first = world.round()
    assert world.controller.state.pending_king is not None
    raw = canonical_json(body("problem 2"))
    world.store.put(layout.winner_batch(first.round_id), raw)
    pending = dataclasses.replace(world.controller.state.pending_king, batch_sha256=sha256_hex(raw))
    world.controller.state.pending_king = pending
    put_seat(world, 2, body("problem 3", "problem 4"))
    seen = draw_excluding(world)
    second = world.round()
    assert seen == {"gen:2", "gen:3", "gen:4"} and second.excluded_training_prompts == 3
    ticket = json.loads(world.store.get(layout.ticket(second.round_id, second.leases[0].lease_id)))
    assert not seen & set(ticket["draw"]["task_ids"])


def test_anchor_selection_receives_the_same_exclusions(tmp_path):
    world = SimWorld(tmp_path, sim_params(decontam_max_per_entry=256))
    world.controller.prompt_pool = pool()
    put_seat(world, 1, body("problem 0"))
    anchored = []
    real = world.controller._with_anchors
    def checked(draw, excluded):
        anchored.append(excluded)
        return real(draw, excluded)
    world.controller._with_anchors = checked
    world.round()
    assert anchored == [frozenset({"gen:0"})]


def test_enabled_parameter_public_pair_and_zero_count(tmp_path):
    world = SimWorld(tmp_path, sim_params(decontam_max_per_entry=256))
    snap = snapshot(world.controller.state, world.params, world.clock())
    mining, llms = render(snap, "https://files.example")
    doc = json.loads(mining)
    assert doc["params"]["decontam_max_per_entry"] == 256
    assert stated_params(llms.decode())["decontam_max_per_entry"] == "256"
    assert check_pair(mining, llms) == []
    assert "2026-11-30 / `decontam_max_per_entry`" in llms.decode()
    world.register(1, 0.0)
    record = world.round()
    view = snapshot(world.controller.state, world.params, world.clock())["history"][-1]
    assert view["excluded_training_prompts"] == 0
