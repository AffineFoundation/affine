"""The read-only public-queue refresh: mid-round file checks, preview seats, cache merge, no journal lock."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sn120_v2.errors import V2Error
from sn120_v2.journal import JOURNAL_FILE
from sn120_v2.queue_refresh import (
    CACHE,
    cache_path,
    merge_cached_queue,
    preview_queue,
    refresh,
    read_verdict_cache,
    write_cache,
)
from sn120_v2.sim import SimWorld, sim_params
from sn120_v2.state import load
from sn120_v2.types import ChainSnapshot, Registration, Verdict


def test_refresh_during_a_running_round_advances_files_checked_at(tmp_path):
    world = SimWorld(tmp_path, sim_params())
    for uid in range(1, 7):
        world.register(uid, 0.0)
    world.controller.open_round(world.clock(), "entropy")
    assert world.controller.publish(world.clock())
    first = world.publisher.snapshots[-1]
    assert first["phase"] == "RUNNING"
    opened = first["queue"]["files_checked_at"]

    world.admission.upload("hk5", 0.0, valid=False)
    world.register(8, 0.0)  # mid-round registration with a valid file, journal-synced in the sim
    world.now += 5000
    report = refresh(
        state=world.controller.state, params=world.params, admission=world.admission,
        now=world.clock(), publisher=world.publisher, cache=cache_path(tmp_path), publish=True,
    )
    later = world.publisher.snapshots[-1]
    assert later["phase"] == "RUNNING"
    assert later["queue"]["files_checked_at"] == report["files_checked_at"] == world.now > opened + 4999
    assert later["queue"]["files"]["checked_at"] == later["queue"]["files_checked_at"]
    verdicts = {row["hotkey"]: row["file_verdict"] for row in later["queue"]["files"]["verdicts"]}
    assert verdicts["hk5"] == "not_valid"
    assert verdicts["hk8"] == "valid"
    assert (tmp_path / CACHE).is_file()


def test_preview_includes_a_chain_registration_not_yet_in_the_journal(tmp_path):
    world = SimWorld(tmp_path, sim_params())
    world.register(1, 0.0)
    state = world.controller.state
    before = len(state.queue)
    arriving = Registration(9, "hk9", 2009)
    owner = Registration(0, "owner", 1, 1)
    chain = ChainSnapshot(world.params.netuid, world.now, world.now, (owner, *[seat.reg for seat in state.queue.values()], arriving))
    view, added = preview_queue(state, chain, world.params, world.now)
    assert added == 1 and len(state.queue) == before, "the journal queue is unchanged"
    assert any(seat.reg.uid == 9 for seat in view.queue.values())
    world.now += 10
    report = refresh(
        state=state, params=world.params, admission=world.admission,
        now=world.clock(), chain=chain, publisher=world.publisher, publish=True,
    )
    assert report["preview_added"] == 1
    snap = report["snapshot"]
    assert snap["queue"]["length"] == before + 1
    hotkeys = {row["hotkey"] for row in snap["queue"]["files"]["verdicts"]}
    assert "hk9" in hotkeys
    # pending is empty in the preview: the arriving registration is shown as a waiting seat
    assert snap["queue"]["pending"] == []


def test_controller_publish_merges_a_newer_sidecar_cache_during_a_round(tmp_path):
    world = SimWorld(tmp_path, sim_params())
    for uid in range(1, 7):
        world.register(uid, 0.0)
    world.controller.open_round(world.clock(), "entropy")
    assert world.controller.publish(world.clock())
    stale = world.publisher.snapshots[-1]["queue"]
    world.now += 300
    report = refresh(
        state=world.controller.state, params=world.params, admission=world.admission,
        now=world.clock(), publisher=None, cache=cache_path(tmp_path), publish=False,
    )
    world.now += 60
    assert world.controller.publish(world.clock())  # loop publish, no new check
    merged = world.publisher.snapshots[-1]
    assert merged["generated_at"] == world.now
    assert merged["queue"]["files_checked_at"] == report["files_checked_at"] > stale["files_checked_at"]
    assert merged["queue"] == report["snapshot"]["queue"]


def test_controller_publish_check_files_is_still_refused_while_a_round_is_open(tmp_path):
    """The scoring path must not spend the round's time reading waiting files."""
    world = SimWorld(tmp_path, sim_params())
    for uid in range(1, 7):
        world.register(uid, 0.0)
    world.controller.open_round(world.clock(), "entropy")
    with pytest.raises(V2Error, match="waiting files are not read inside a round"):
        world.controller.publish(world.clock(), check_files=True)


def test_refresh_loads_the_journal_without_taking_the_lock(tmp_path):
    """The running controller already holds the journal lock; load() plus refresh must still finish."""
    world = SimWorld(tmp_path, sim_params())
    world.register(1, 0.0)
    state = load(tmp_path / JOURNAL_FILE)
    report = refresh(
        state=state, params=world.params, admission=world.admission,
        now=world.clock(), publisher=world.publisher, publish=True,
    )
    assert report["length"] == 1 and report["files_checked_at"] == world.now
    assert world.controller.state.queue  # the controller kept the journal


def test_merge_cached_queue_keeps_a_newer_loop_check():
    snap = {"queue": {"files_checked_at": 200, "length": 1}, "phase": "IDLE"}
    path = Path("/tmp/does-not-matter")
    assert merge_cached_queue(snap, Path("/no/such/cache.json")) is snap


def test_write_cache_refuses_private_keys(tmp_path):
    snap = {"generated_at": 1, "phase": "IDLE", "round": None, "queue": {"files_checked_at": 1, "put_url": "http://secret"}}
    with pytest.raises(Exception):
        write_cache(tmp_path / CACHE, snap)


def test_sidecar_keeps_only_final_verdicts_for_the_same_params(tmp_path):
    path = tmp_path / CACHE
    final = Verdict("final", False, rule="json", batch_sha256="ab" * 32)
    transient = Verdict("transient", False, rule="tokenizer_fault", batch_sha256="cd" * 32)
    not_final = Verdict("not-final", False, rule="json", batch_sha256="ef" * 32)
    snap = {"generated_at": 1, "phase": "IDLE", "round": None, "queue": {}}
    write_cache(path, snap, params_hash="params", verdicts={v.hotkey: v for v in (final, transient, not_final)}, final_hotkeys=frozenset({"final", "transient"}))
    assert read_verdict_cache(path, "params") == {"final": final}
    assert read_verdict_cache(path, "other") == {}
