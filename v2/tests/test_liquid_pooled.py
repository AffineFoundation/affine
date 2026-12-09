"""Deterministic CPU checks for the opt-in shared king pool."""
from __future__ import annotations

import dataclasses
import json
import math
import random
import statistics

import pytest

from sn120_v2.canonical import digest, sha256_hex
from sn120_v2.errors import ConfigError
from sn120_v2 import judging
from sn120_v2.liquid.pooled import (
    PoolIdentity,
    PoolSample,
    PoolSnapshot,
    TrustedKingPool,
    covered_tasks,
    crown_seed,
    eligibility_reason,
    merge_jsonl,
    outlier_pods,
    pooled_score,
    pooled_score_tasks,
    simulate_realistic_pool,
    read_snapshot,
    reorder_draw,
    sampling_params_digest,
    schedule_seed,
    shared_schedule,
    write_snapshot,
)
from sn120_v2.types import Draw

HEAD = "a" * 64
IDENTITY = PoolIdentity(HEAD, digest({"sampling": "test"}), "vllm-test", "image@sha256:test", "b" * 64)


def row(task="t0", sample=0, reward=0.5, *, pod="pod-a", runner="runner-a", source="local", **changes):
    values = dict(task_id=task, sample_idx=sample, reward=reward, token_count=12, capped=False,
                  head_hash=IDENTITY.head_hash, sampling_params_digest=IDENTITY.sampling_params_digest,
                  vllm_version=IDENTITY.vllm_version, image_digest=IDENTITY.image_digest,
                  pod_id=pod, runner_id=runner, weights_sha256=IDENTITY.weights_sha256, source=source)
    values.update(changes)
    return PoolSample(**values)


def rows_for(tasks, reward, *, pod="pod-a", source="local", samples=1):
    return [row(task, sample, reward, pod=pod, source=source) for task in tasks for sample in range(samples)]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(item.to_dict(), sort_keys=True) + "\n" for item in rows), encoding="utf-8")


@pytest.mark.parametrize("field,value", [
    ("head_hash", "c" * 64),
    ("sampling_params_digest", "d" * 64),
    ("vllm_version", "different-vllm"),
    ("image_digest", "different-image"),
    ("weights_sha256", "e" * 64),
])
def test_merge_rejects_each_identity_mismatch(tmp_path, field, value):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [row(), row(sample=1, **{field: value})])
    assert merge_jsonl([path], IDENTITY) == (row(),)
    assert eligibility_reason(row(**{field: value}), IDENTITY) == field


def test_mixed_seat_store_merges_only_the_head_king_weights(tmp_path):
    """Challenger rows share the shard, head and runner but not the king weights."""
    challenger_weights = "e" * 64
    king = [row("t0", 0, 0.0), row("t0", 1, 0.0, pod="pod-b", runner="runner-b"),
            row("t1", 0, 0.0), row("t1", 1, 0.0, pod="pod-b", runner="runner-b")]
    challengers = [dataclasses.replace(item, sample_idx=item.sample_idx + 2, reward=1.0,
                                      weights_sha256=challenger_weights, source="crown")
                   for item in king]
    path = tmp_path / "seat.jsonl"
    write_rows(path, [*king, *challengers])
    merged = merge_jsonl([path], IDENTITY)
    assert merged == tuple(king)
    assert {item.weights_sha256 for item in merged} == {IDENTITY.weights_sha256}
    assert covered_tasks(merged, target=2, min_pods=2) == {"t0", "t1"}
    score = pooled_score_tasks(("t0", "t1"), (0.5, 0.5), merged)
    assert score.n_king == (2, 2) and score.delta == 0.5
    assert pooled_score_tasks(("t0", "t1"), (0.5, 0.5), [*merged, *challengers]).delta == 0.0, "the unfiltered rows must differ"
    write_snapshot(PoolSnapshot(HEAD, tuple(merged)), tmp_path / "snapshot.json")
    assert read_snapshot(tmp_path / "snapshot.json").rows == tuple(king)

    pool = TrustedKingPool(tmp_path / "trusted", IDENTITY)
    pool.publish([item for item in king if item.pod_id == "pod-a"], pod_id="pod-a", runner_id="runner-a")
    pool.publish([item for item in king if item.pod_id == "pod-b"], pod_id="pod-b", runner_id="runner-b")
    snapshot, _ = pool.publish([item for item in challengers if item.pod_id == "pod-a"], pod_id="pod-a", runner_id="runner-a")
    assert snapshot.rows == tuple(king)
    assert snapshot.metadata["admitted_rows"] == 4
    assert snapshot.metadata["rejected_by_reason"]["weights_sha256"] == 2
    assert snapshot.metadata["pool_identity"]["weights_sha256"] == IDENTITY.weights_sha256


def test_merge_excludes_lora_excluded_pods_malformed_and_conflicting_duplicates(tmp_path):
    path = tmp_path / "rows.jsonl"
    good = row()
    conflicting = dataclasses.replace(good, reward=0.75)
    write_rows(path, [good, good, conflicting, row(sample=1, serve_mode="lora"),
                      row(sample=2, pod="quarantined")])
    with path.open("a", encoding="utf-8") as stream:
        stream.write("not-json\n\n")
    assert merge_jsonl([path, tmp_path / "missing.jsonl"], IDENTITY, excluded_pods=["quarantined"]) == (good,)


def test_shared_schedule_is_deterministic_secret_specific_and_a_draw_permutation():
    tasks = tuple(f"task-{i}" for i in range(40))
    first = shared_schedule(tasks, HEAD)
    assert first == shared_schedule(list(tasks), HEAD)
    assert first != tasks
    assert set(first) == set(tasks)
    assert shared_schedule(tasks, HEAD, mode="secret", salt="one") == shared_schedule(tasks, HEAD, mode="secret", salt="one")
    assert shared_schedule(tasks, HEAD, mode="secret", salt="one") != shared_schedule(tasks, HEAD, mode="secret", salt="two")
    assert schedule_seed(HEAD) != schedule_seed(HEAD, mode="secret", salt="one")
    with pytest.raises(ConfigError, match="unique"):
        shared_schedule(("t", "t"), HEAD)
    with pytest.raises(ConfigError, match="salt"):
        shared_schedule(tasks, HEAD, mode="secret")


def test_reorder_draw_preserves_weights_and_anchor_alignment():
    draw = Draw(snapshot_id="snapshot", round_seed="seed", task_ids=("a", "b", "c"),
                weights=(0.2, 0.3, 0.5), anchor_ids=("c", "a"), anchor_p=(0.8, 0.9))
    moved = reorder_draw(draw, ("c", "a", "b"))
    assert moved.task_ids == ("c", "a", "b")
    assert moved.weights == (0.5, 0.2, 0.3)
    assert moved.anchor_ids == ("c", "a")
    assert moved.anchor_p == (0.8, 0.9)
    with pytest.raises(ConfigError, match="permutation"):
        reorder_draw(draw, ("a", "b", "x"))


def test_sampling_params_digest_covers_sampling_and_context_fields(build):
    params = build.params()
    expected = digest({key: getattr(params, field) for key, field in (
        ("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"),
        ("max_output_tokens", "max_output_tokens"), ("kv_cache_dtype", "kv_cache_dtype"),
        ("max_context", "max_context_tokens"))})
    assert sampling_params_digest(params) == expected
    assert sampling_params_digest(dataclasses.replace(params, temperature=params.temperature + 0.1)) != expected


def test_outlier_pods_flags_consistent_bad_pod_and_honors_exclusion(tmp_path):
    tasks = [f"t{i}" for i in range(8)]
    honest = [dataclasses.replace(item, sample_idx=item.sample_idx + offset)
              for pod, offset in (("good-a", 0), ("good-b", 1))
              for item in rows_for(tasks, 0.5, pod=pod)]
    bad = [dataclasses.replace(item, sample_idx=item.sample_idx + 2)
           for item in rows_for(tasks, 0.0, pod="bad")]
    # A small task-varying offset avoids a zero peer variance without hiding the bad pod.
    bad = [dataclasses.replace(item, reward=0.05 * (index % 2)) for index, item in enumerate(bad)]
    flagged = outlier_pods(honest + bad, sigma=3)
    assert "bad" in flagged
    assert flagged["bad"]["n_overlap_tasks"] == 8
    path = tmp_path / "rows.jsonl"
    write_rows(path, honest + bad)
    assert {item.pod_id for item in merge_jsonl([path], IDENTITY, excluded_pods={"bad"})} == {"good-a", "good-b"}


def test_two_pods_cannot_arbitrarily_exclude_each_other(tmp_path):
    pool = TrustedKingPool(tmp_path, IDENTITY)
    pool.publish([row("t0", reward=0.0)], pod_id="pod-a", runner_id="runner-a")
    snapshot, _ = pool.publish([row("t0", reward=1.0, pod="pod-b", runner="runner-b")], pod_id="pod-b", runner_id="runner-b")
    assert snapshot.excluded_pods == ()


def test_trusted_pool_publish_excludes_outlier_and_snapshot_records_it(tmp_path):
    tasks = [f"t{i}" for i in range(8)]
    pool = TrustedKingPool(tmp_path, IDENTITY, outlier_sigma=3)
    for index, pod in enumerate(("good-a", "good-b", "bad")):
        rewards = [0.5 + (0.05 if i % 2 else -0.05) for i in range(8)] if pod != "bad" else [0.0, 0.05] * 4
        rows = [row(task, index, value, pod=pod, runner=pod) for task, value in zip(tasks, rewards)]
        snapshot, _ = pool.publish(rows, pod_id=pod, runner_id=pod)
    assert snapshot.excluded_pods == ("bad",)
    assert {item.pod_id for item in snapshot.rows} == {"good-a", "good-b"}
    assert snapshot.metadata["excluded_pod_details"]["bad"]["n_overlap_tasks"] == 16


def test_crown_is_held_without_confirmation_and_mismatched_rows_never_mix():
    crown = rows_for(("a", "b"), 0.8, source="crown")
    mismatched = [dataclasses.replace(crown[0], head_hash="f" * 64), dataclasses.replace(crown[1], weights_sha256="0" * 64)]
    admitted, meta = crown_seed(crown + mismatched, [], IDENTITY)
    assert admitted == ()
    assert meta["admitted"] == {"crown": 0, "confirmation": 0}
    assert meta["rejected"]["crown_held_until_confirmation"] == 2
    assert meta["b_hat"] == 0
    assert meta["lambda"] == 0


def test_crown_confirmation_bias_correction_and_weight_cap():
    tasks = ("a", "b")
    crown = [row(task, 1, value, source="crown") for task, value in zip(tasks, (0.78, 0.92))]
    confirmation = [row(task, 0, value, source="confirmation") for task, value in zip(tasks, (0.60, 0.70))]
    admitted, meta = crown_seed(crown, confirmation, IDENTITY, weight_cap=0.5)
    assert admitted[:2] == tuple(confirmation)
    assert meta["b"] == pytest.approx(0.2)
    assert meta["se_b"] == pytest.approx(0.02)
    assert meta["b_hat"] == pytest.approx(0.2 * 0.04 / 0.0404)
    assert meta["lambda"] == 0.5
    assert all(item.weight == 0.5 and item.bias_correction == pytest.approx(meta["b_hat"]) for item in admitted[2:])
    score = pooled_score([0.8, 0.9], admitted)
    expected_king = ((0.6 + 0.7) + (0.78 + 0.92) / 2 - meta["b_hat"]) / 3
    assert score.delta == pytest.approx(0.85 - expected_king)


def test_eight_duplicate_seed_claims_merge_and_score_as_one_sample(tmp_path):
    duplicates = [dataclasses.replace(row(reward=0.25), pod_id=f"pod-{index}", runner_id=f"runner-{index}")
                  for index in range(8)]
    path = tmp_path / "duplicates.jsonl"
    write_rows(path, duplicates)
    merged = merge_jsonl([path], IDENTITY)
    assert len(merged) == 1
    reversed_path = tmp_path / "reversed.jsonl"
    write_rows(reversed_path, reversed(duplicates))
    assert merged == merge_jsonl([reversed_path], IDENTITY)
    score = pooled_score_tasks(("t0",), (1.0,), duplicates)
    assert score.n_king == (1,)
    assert score.effective_n_king == (1.0,)
    assert score.delta == 0.75


def test_z_and_bernoulli_se_match_independent_brute_force_calculation():
    tasks = ("a", "b", "c")
    challenger = (0.75, 0.5, 1.0)
    king = [row("a", 0, 1), row("a", 1, 0, pod="pod-b"), row("b", 0, 0.25),
            row("b", 1, 0.75, weight=2), row("c", 0, 1, bias_correction=0.1)]
    score = pooled_score_tasks(tasks, challenger, king, estimator="bernoulli")
    differences, variances = [], []
    for task, challenger_rate in zip(tasks, challenger):
        selected = [item for item in king if item.task_id == task]
        total = sum(item.weight for item in selected)
        king_rate = sum(item.weight * (item.reward - item.bias_correction) for item in selected) / total
        successes = sum(item.weight * item.reward for item in selected)
        p_k = (successes + 0.5) / (total + 1)
        p_c = (challenger_rate + 0.5) / 2
        var_k = p_k * (1 - p_k) * sum(item.weight ** 2 for item in selected) / total ** 2
        differences.append(challenger_rate - king_rate)
        # The default synthetic task wrapper has one challenger mean per task.
        variances.append(p_c * (1 - p_c) + var_k)
    delta = sum(differences) / len(tasks)
    se = math.sqrt(sum(variances) / len(tasks) ** 2)
    assert score.delta == pytest.approx(delta)
    assert score.se == pytest.approx(se)
    assert score.z == pytest.approx(delta / se)
    assert score.n_king == (2, 2, 1)
    assert score.n == 3
    assert score.effective_n_king == pytest.approx((2, 1 / ((1 / 3) ** 2 + (2 / 3) ** 2), 1))
    assert not score.crowned


def test_cluster_estimate_uses_task_clusters_not_king_sample_count():
    king = [item for task in ("a", "b", "c", "d") for item in rows_for((task,), 0, samples=4)]
    challenger = (1, 1, 0, 0)
    score = pooled_score(challenger, king, estimator="cluster", z_crown=0.5)
    expected_se = math.sqrt(sum((value - 0.5) ** 2 for value in (1, 1, 0, 0)) / 12)
    assert score.delta == 0.5
    assert score.cluster_se == pytest.approx(expected_se)
    assert score.z == pytest.approx(0.5 / expected_se)
    assert score.cluster_z == score.z
    assert score.crowned and score.cluster_crowned


def test_score_only_uses_scheduled_tasks_and_no_king_cannot_crown():
    score = pooled_score_tasks(("a", "missing"), (1, 1), [row("a", reward=0), row("unscheduled", reward=0)])
    assert score.n == 1
    assert score.n_king == (1,)
    assert score.cluster_se == 0
    empty = pooled_score_tasks(("a",), (1,), [])
    assert empty == type(empty)(0, 0, 0, 0, (), (), 0, 0, False, False)


def test_snapshot_sha256_round_trip_and_dispatch_authentication(tmp_path):
    path = tmp_path / "nested" / "snapshot.json"
    snapshot = PoolSnapshot(HEAD, (row(),), {"purpose": "cpu-test"})
    dispatched = write_snapshot(snapshot, path)
    assert dispatched == sha256_hex(path.read_bytes())
    assert path.with_suffix(path.suffix + ".sha256").read_text().strip() == dispatched
    assert read_snapshot(path, dispatched) == snapshot
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ConfigError, match="sha256 differs"):
        read_snapshot(path, dispatched)
    write_snapshot(snapshot, path)
    path.with_suffix(path.suffix + ".sha256").write_text("0" * 64 + "\n", encoding="ascii")
    with pytest.raises(ConfigError, match="sidecar differs"):
        read_snapshot(path, dispatched)


def test_weighted_pool_score_uses_prod_paired_estimator():
    score = pooled_score_tasks(("t0", "t1"), (0.8, 0.6),
                               (row("t0", reward=0.5), row("t1", reward=0.25)),
                               task_weights=(1.0, 3.0))
    expected, se = judging.estimate((1.0, 3.0), (0.3, 0.35))
    assert score.delta == expected
    assert score.cluster_se == pytest.approx(se)


def test_null_false_crown_rate_is_normal_tail_within_monte_carlo_error():
    rng = random.Random(120067)
    trials, n_tasks, king_samples = 4000, 128, 8
    false_crowns = 0
    for trial in range(trials):
        tasks = tuple(f"{trial}-{i}" for i in range(n_tasks))
        challenger = [sum(rng.random() < 0.5 for _ in range(king_samples)) / king_samples for _ in tasks]
        king = [row(task, sample, float(rng.random() < 0.5)) for task in tasks for sample in range(king_samples)]
        false_crowns += pooled_score_tasks(tasks, challenger, king, challenger_samples=king_samples).crowned
    rate = false_crowns / trials
    normal_tail = 0.5 * math.erfc(1.5 / math.sqrt(2))
    mc_error = math.sqrt(normal_tail * (1 - normal_tail) / trials)
    assert normal_tail == pytest.approx(0.0668072, abs=1e-7)
    assert rate == pytest.approx(normal_tail, abs=4 * mc_error)


def test_realistic_simulation_uses_prod_drops_and_final_only_crown():
    report = simulate_realistic_pool(trials=40, n_tasks=2000)
    assert report["looks"] == [500, 1000, 2000]
    assert report["crown_looks"] == ["final_only"]
    assert report["z_bar_drop"] == 1.0 and report["z_crown"] == 1.5
    assert report["normal_final_null"] == pytest.approx(0.06680720126885809)
    for effect in ("null", "delta_0.02"):
        for arm in ("1x2", "1x1", "10x1", "10x2"):
            row = report["arms"][f"{effect}_pool_{arm}"]
            assert 0 <= row["crown_probability"] <= 1
            assert 1000 <= row["mean_tasks_to_decision"] <= 2000


def _tasks_to_crown(rng, *, pooled, effect=0.5, n_tasks=48, local_samples=2):
    king = []
    tasks = []
    for index in range(n_tasks):
        task = f"t{index}"
        tasks.append(task)
        for runner in range(10 if pooled else 1):
            for sample in range(local_samples):
                king.append(row(task, sample + runner * local_samples, float(rng.random() < 0.5), pod=f"p{runner}"))
        challenger = sum(rng.random() < 0.5 + effect for _ in range(local_samples)) / local_samples
        if pooled_score_tasks(tasks, [0.5] * index + [challenger], king, challenger_samples=local_samples).crowned:
            return index + 1
    return n_tasks


def test_ten_runner_local_vs_pool_tasks_to_decision_simulation_report(capsys):
    rng = random.Random(120010)
    trials = 40
    local = [_tasks_to_crown(rng, pooled=False) for _ in range(trials)]
    pooled = [_tasks_to_crown(rng, pooled=True) for _ in range(trials)]
    report = {"runners": 10, "trials_per_arm": trials, "effect": 0.5, "samples_per_runner": 2,
              "local_mean_tasks": statistics.mean(local), "pool_mean_tasks": statistics.mean(pooled),
              "local_median_tasks": statistics.median(local), "pool_median_tasks": statistics.median(pooled),
              "local_no_decision": local.count(48), "pool_no_decision": pooled.count(48)}
    print("ten-runner local-vs-pool simulation:", json.dumps(report, sort_keys=True))
    assert len(local) == len(pooled) == trials
    assert all(1 <= count <= 48 for count in local + pooled)
    # The generated means/medians/no-decision counts are the report: do not
    # presuppose a speedup while the null-calibration defect is outstanding.
    assert "ten-runner local-vs-pool simulation:" in capsys.readouterr().out
