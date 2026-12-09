"""Offline tests for the head-keyed liquid network king evidence lifecycle."""
from __future__ import annotations

import dataclasses

import pytest

from sn120_v2.canonical import digest
from sn120_v2.errors import ConfigError
from sn120_v2.liquid.netpool import HeadPoolPaths, NetworkKingPool, require_own_king
from sn120_v2.liquid.pooled import PoolIdentity, PoolSample, PoolSnapshot

HEAD = "a" * 64
NEW_HEAD = "c" * 64
IDENTITY = PoolIdentity(HEAD, digest({"sampling": "synthetic"}), "vllm-test", "image-test", "b" * 64)
TASKS = ("synthetic-0", "synthetic-1")


def row(task="synthetic-0", reward=0.5, *, pod="pod-a", runner="runner-a", source="local", identity=IDENTITY, **changes):
    values = dict(task_id=task, sample_idx=0, reward=reward, token_count=12, capped=False,
                  head_hash=identity.head_hash, sampling_params_digest=identity.sampling_params_digest,
                  vllm_version=identity.vllm_version, image_digest=identity.image_digest,
                  pod_id=pod, runner_id=runner, weights_sha256=identity.weights_sha256, source=source)
    values.update(changes)
    return PoolSample(**values)


def rows_for(runner, pod, reward=0.5, *, identity=IDENTITY):
    return [row(task, reward, runner=runner, pod=pod, identity=identity) for task in TASKS]


def pooled_rows(tasks=TASKS, *, identity=IDENTITY):
    return [row(task, reward, sample_idx=sample, runner=runner, pod=pod, identity=identity)
            for task, reward in zip(tasks, (0.5,) * len(tasks))
            for pod, offset in (("pod-a", 0), ("pod-b", 4))
            for sample in range(offset, offset + 4) for runner in (f"{pod}-{sample}",)]


def complete_pool(pool, tasks=TASKS, *, identity=IDENTITY):
    for pod, offset in (("pod-a", 0), ("pod-b", 4)):
        for replica, runner in enumerate((f"{pod}-a", f"{pod}-b")):
            for sample in range(2):
                name = f"{runner}-{sample}"
                measurements = [row(task, sample_idx=sample + offset + 2 * replica, runner=name, pod=pod, identity=identity)
                                for task in tasks]
                pool.publish(measurements, pod_id=pod, runner_id=name)


def test_confirmed_head_change_drops_old_rows_and_requires_new_head_samples(tmp_path):
    pool = NetworkKingPool(tmp_path, IDENTITY)
    snapshot = pool.publish(rows_for("runner-a", "pod-c"), pod_id="pod-c", runner_id="runner-a")
    assert snapshot.rows
    with pytest.raises(ConfigError, match="pooled king"):
        pool.evidence(TASKS, ("runner-a",))
    complete_pool(pool)
    snapshot, _ = pool.load()
    assert pool.evidence(TASKS, ("runner-a",)).rows == snapshot.rows
    assert pool.evidence(TASKS, ("runner-a",)).rows == snapshot.rows

    new_identity = dataclasses.replace(IDENTITY, head_hash=NEW_HEAD)
    replacement = pool.confirm_head(new_identity)
    assert replacement.paths == HeadPoolPaths.under(tmp_path, NEW_HEAD)
    assert replacement.paths != pool.paths
    assert replacement.head_hash == NEW_HEAD
    assert PoolSnapshot.from_json(replacement.paths.snapshot.read_bytes()).rows == ()
    with pytest.raises(ConfigError, match="pooled king"):
        replacement.evidence(TASKS, ("runner-a",))

    # Old measurements are not accepted as fresh-head evidence.
    rejected = replacement.publish(rows_for("runner-a", "pod-a"), pod_id="pod-a", runner_id="runner-a")
    assert rejected.rows == ()
    assert rejected.metadata["rejected_by_reason"]["head_hash"] == len(TASKS)
    fresh = replacement.publish(rows_for("runner-a", "pod-a", identity=new_identity),
                                pod_id="pod-a", runner_id="runner-a")
    assert len(fresh.rows) == len(TASKS)
    assert all(item.head_hash == NEW_HEAD for item in fresh.rows)
    assert pool.paths.snapshot.exists()  # The coordinator chooses old-head retention separately.


def test_same_head_publication_preserves_existing_samples(tmp_path):
    pool = NetworkKingPool(tmp_path, IDENTITY)
    pool.publish([row(TASKS[0], pod="pod-c")], pod_id="pod-c", runner_id="runner-a")
    snapshot = pool.publish([row(TASKS[1], pod="pod-c")], pod_id="pod-c", runner_id="runner-a")
    assert {item.task_id for item in snapshot.rows} == set(TASKS)
    complete_pool(pool)
    snapshot, _ = pool.load()
    evidence = pool.evidence(TASKS, ("runner-a",))
    assert evidence.rows == snapshot.rows
    with pytest.raises(ConfigError, match="different head"):
        pool.confirm_head(IDENTITY)


def test_fresh_head_reseed_requires_confirmation_and_applies_winner_curse_correction(tmp_path):
    old = NetworkKingPool(tmp_path, IDENTITY)
    old.publish(rows_for("runner-a", "pod-a"), pod_id="pod-a", runner_id="runner-a")
    new_identity = dataclasses.replace(IDENTITY, head_hash=NEW_HEAD)
    crown = [row(task, reward, source="crown", identity=new_identity, sample_idx=1)
             for task, reward in zip(TASKS, (0.78, 0.92))]
    confirmation = [row(task, reward, source="confirmation", identity=new_identity)
                    for task, reward in zip(TASKS, (0.60, 0.70))]

    held = old.confirm_head(new_identity, crown=crown)
    assert held.store.directory != old.store.directory
    held_snapshot, _ = held.load()
    assert held_snapshot.rows == ()
    assert held_snapshot.metadata["rejected"]["crown_held_until_confirmation"] == 2

    seeded = old.confirm_head(new_identity, crown=crown, confirmation=confirmation)
    admitted = seeded.load()[0].rows
    corrected = tuple(item for item in admitted if item.source == "crown")
    assert tuple(item for item in admitted if item.source == "confirmation") == tuple(confirmation)
    assert len(corrected) == len(TASKS)
    raw_snapshot, _ = seeded.load()
    assert raw_snapshot.metadata["b"] == pytest.approx(0.20)
    assert raw_snapshot.metadata["se_b"] == pytest.approx(0.02)
    assert raw_snapshot.metadata["b_hat"] == pytest.approx(0.20 * 0.04 / 0.0404)
    assert raw_snapshot.metadata["lambda"] == 0.5
    assert all(item.weight == 0.5 and item.bias_correction == pytest.approx(raw_snapshot.metadata["b_hat"])
               for item in corrected)


def test_three_se_exclusion_applies_to_snapshot_and_evidence(tmp_path):
    pool = NetworkKingPool(tmp_path, IDENTITY)
    tasks = tuple(f"synthetic-{index}" for index in range(8))
    for pod, offset in (("good-a", 0), ("good-b", 1)):
        measurements = [row(task, 0.45 if index % 2 else 0.55, pod=pod, runner=pod, sample_idx=offset)
                        for index, task in enumerate(tasks)]
        pool.publish(measurements, pod_id=pod, runner_id=pod)
    bad = [row(task, 0.0 if index % 2 else 0.05, pod="bad", runner="bad", sample_idx=2)
           for index, task in enumerate(tasks)]
    snapshot = pool.publish(bad, pod_id="bad", runner_id="bad")
    assert snapshot.excluded_pods == ("bad",)
    assert snapshot.metadata["excluded_pod_details"]["bad"]["sigma"] == 3.0
    assert {item.pod_id for item in snapshot.rows} == {"good-a", "good-b"}
    for pod, offset in (("good-a", 0), ("good-b", 1)):
        for sample in range(offset + 2, offset + 7):
            measurements = [row(task, 0.45 if index % 2 else 0.55, sample_idx=sample,
                                pod=pod, runner=f"{pod}-{sample}")
                            for index, task in enumerate(tasks)]
            pool.publish(measurements, pod_id=pod, runner_id=f"{pod}-{sample}")
    snapshot, _ = pool.load()
    evidence = pool.evidence(tasks, ("good-a", "good-b"))
    assert evidence.excluded_pods == ("bad",)
    assert all(item.pod_id != "bad" for item in evidence.rows)


def test_pooled_king_requires_eight_rows_two_pods_but_not_own_runner(tmp_path):
    complete = pooled_rows()
    assert len(require_own_king(complete, TASKS, ("runner-never-sampled",))) == 16
    missing_one = [item for item in complete if not (item.task_id == TASKS[0] and item.sample_idx == 0 and item.pod_id == "pod-a" and item.runner_id == "pod-a-0")]
    with pytest.raises(ConfigError, match="pooled king"):
        require_own_king(missing_one, TASKS, ("runner-never-sampled",))
    one_pod = [item for item in complete if item.pod_id == "pod-a"]
    assert len(one_pod) == 8
    with pytest.raises(ConfigError, match="pooled king"):
        require_own_king(one_pod, TASKS, ("runner-never-sampled",))
    missing_one = [item for item in complete if not (item.task_id == TASKS[0] and item.sample_idx == 0 and item.pod_id == "pod-a")]
    duplicated = missing_one + [next(item for item in missing_one if item.task_id == TASKS[0] and item.pod_id == "pod-a" and item.sample_idx == 1)]
    with pytest.raises(ConfigError, match="pooled king"):
        require_own_king(duplicated, TASKS, ("runner-never-sampled",))

    pool = NetworkKingPool(tmp_path, IDENTITY)
    for sample in range(4):
        runner = f"pod-a-{sample}"
        pool.publish([item for item in one_pod if item.runner_id == runner], pod_id="pod-a", runner_id=runner)
    with pytest.raises(ConfigError, match="pooled king"):
        pool.evidence(TASKS, ("runner-never-sampled",))
