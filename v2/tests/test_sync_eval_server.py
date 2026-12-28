"""CPU-only unit tests for the shadow synchronous parallel eval server (sn120_v2.sync)."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path

import pytest

from sn120_v2.canonical import file_sha256, manifest_digest
from sn120_v2.sync import (
    AdaptiveConcurrencyController,
    BenchCase,
    CandidateMeta,
    CreditEntry,
    EvalScheduler,
    FakeGraderBackend,
    FakeTrainBackend,
    FakeVllmPool,
    LAYOUT_HYBRID,
    LAYOUT_SHARED,
    LAYOUT_STATIC,
    LiveCatalogAdapter,
    MathGraderBackend,
    QUEUE_INTERLEAVED,
    QUEUE_LONGEST_FIRST,
    QUEUE_TASK_MAJOR,
    ScoringConfig,
    SyncConfig,
    SyncEvalServer,
    SyncStateStore,
    SyntheticCatalog,
    TaskItem,
    UngradableThresholdError,
    VllmServeConfig,
    analyze_rollouts,
    analyze_variance,
    apply_symmetric_drop,
    build_liquid_train_env,
    build_round_draw,
    build_schedule_plan,
    build_vllm_argv,
    compute_decayed_weights,
    ensure_fd_limit,
    estimate_train_cost,
    final_answer,
    parse_prometheus_metrics,
    predict_task_length_score,
    promote_winner,
    rewrite_job_for_workdir,
    run_benchmark_suite,
    scan_intake_dir,
    score_round,
    stage_train_workdir,
    stratified_draw,
    verify_adapter_dir,
)
from sn120_v2.sync.cli import main as cli_main
from sn120_v2.sync.scheduler import build_chat_body
from sn120_v2.types import CAP, ERROR, FAIL, NULL_MODEL, PASS


def _write_job_dir(
    root: Path,
    name: str,
    *,
    hotkey: str,
    uid: int,
    commit_time: float,
    batch_payload: dict | list | str,
    extra_job: dict | None = None,
) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if isinstance(batch_payload, str):
        batch_bytes = batch_payload.encode("utf-8")
    else:
        batch_bytes = json.dumps(batch_payload, sort_keys=True).encode("utf-8")
    (d / "batch.json").write_bytes(batch_bytes)
    job = {
        "job_id": name,
        "hotkey": hotkey,
        "uid": uid,
        "commit_time": commit_time,
        "batch_sha256": hashlib.sha256(batch_bytes).hexdigest(),
    }
    if extra_job:
        job.update(extra_job)
    (d / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    return d


# ---------------------------------------------------------------------------
# 1. Intake tests
# ---------------------------------------------------------------------------


def test_intake_latest_per_hotkey_dedup_and_cap(tmp_path: Path) -> None:
    intake_dir = tmp_path / "intake"
    intake_dir.mkdir()

    # hk_a submits twice: older (t=100) and newer (t=200) -> keep t=200
    _write_job_dir(intake_dir, "j1", hotkey="hk_a", uid=1, commit_time=100.0, batch_payload={"rows": [1]})
    _write_job_dir(intake_dir, "j2", hotkey="hk_a", uid=1, commit_time=200.0, batch_payload={"rows": [2]})

    # hk_b submits byte-identical batch to hk_a's latest at later time t=250 -> rejected as duplicate
    _write_job_dir(intake_dir, "j3", hotkey="hk_b", uid=2, commit_time=250.0, batch_payload={"rows": [2]})

    # hk_c submits unique batch at t=150 -> accepted (earlier than hk_a's latest t=200)
    _write_job_dir(intake_dir, "j4", hotkey="hk_c", uid=3, commit_time=150.0, batch_payload={"rows": [3]})

    # hk_d submits unique batch at t=300 -> capped when max_candidates=2
    _write_job_dir(intake_dir, "j5", hotkey="hk_d", uid=4, commit_time=300.0, batch_payload={"rows": [4]})

    # Corrupt submission: invalid JSON batch
    _write_job_dir(
        intake_dir,
        "j6_bad",
        hotkey="hk_e",
        uid=5,
        commit_time=50.0,
        batch_payload="{not json",
    )

    # Mismatched sha256
    _write_job_dir(
        intake_dir,
        "j7_sha",
        hotkey="hk_f",
        uid=6,
        commit_time=60.0,
        batch_payload={"rows": [6]},
        extra_job={"batch_sha256": "0" * 64},
    )

    res = scan_intake_dir(intake_dir, max_candidates=2)
    assert res.total_scanned == 7
    assert [c.hotkey for c in res.accepted] == ["hk_c", "hk_a"]
    assert res.accepted[1].job_id == "j2"

    reasons = {Path(r.job_dir).name: r.reason for r in res.rejected}
    assert reasons["j1"] == "superseded_by_newer_hotkey_submission"
    assert reasons["j3"] == "duplicate_batch_bytes"
    assert reasons["j5"] == "exceeded_max_candidates_2"
    assert reasons["j6_bad"].startswith("invalid batch.json")
    assert reasons["j7_sha"].startswith("batch_sha256 mismatch")


def test_intake_duplicate_tiebreak_earliest_commit_then_hotkey(tmp_path: Path) -> None:
    intake_dir = tmp_path / "intake"
    intake_dir.mkdir()
    same_batch = {"rows": ["identical"]}
    # Same commit_time=100.0, different hotkeys -> lexicographically earlier hotkey wins
    _write_job_dir(intake_dir, "b1", hotkey="hk_z", uid=10, commit_time=100.0, batch_payload=same_batch)
    _write_job_dir(intake_dir, "b2", hotkey="hk_a", uid=11, commit_time=100.0, batch_payload=same_batch)

    res = scan_intake_dir(intake_dir, max_candidates=7)
    assert [c.hotkey for c in res.accepted] == ["hk_a"]
    assert len(res.rejected) == 1
    assert res.rejected[0].duplicate_of == "hk_a"


# ---------------------------------------------------------------------------
# 2. Scoring, tie-break, convex credit, decay & burn fallback tests
# ---------------------------------------------------------------------------


def test_scoring_paired_delta_se_convex_credit_and_tiebreak() -> None:
    # 10 tasks, k=1. King passes first 4 tasks (0.4).
    king = [[PASS]] * 4 + [[FAIL]] * 4 + [[CAP]] * 2
    # cand_1 passes first 8 tasks (0.8) -> diffs: 4 zeros, 4 ones, 2 zeros -> mean 0.4
    c1 = [[PASS]] * 8 + [[FAIL]] * 2
    # cand_2 has identical diffs to cand_1 (tie on Delta=0.4), but earlier commit_time -> wins tie-break!
    c2 = [[PASS]] * 8 + [[FAIL]] * 2
    # cand_3 worse than king (0.2)
    c3 = [[PASS]] * 2 + [[FAIL]] * 8

    metas = [
        CandidateMeta("m1", "hk_a", 1, commit_time=200.0),
        CandidateMeta("m2", "hk_z", 2, commit_time=100.0),
        CandidateMeta("m3", "hk_b", 3, commit_time=50.0),
    ]
    res = score_round(
        king_codes=king,
        candidate_metas=metas,
        candidate_codes={"m1": c1, "m2": c2, "m3": c3},
        config=ScoringConfig(z=1.5, p=1.5),
    )

    assert res.n_paired_tasks == 10
    assert res.winner is not None
    assert res.winner.hotkey == "hk_z"  # earlier commit_time wins tie-break
    assert math.isclose(res.winner.delta, 0.4, rel_tol=1e-9)

    # Expected SE: 4 ones and 6 zeros -> sample var = (4*0.36 + 6*0.16)/9 = 2.4/9, SE = sqrt(2.4/90)
    expected_se = math.sqrt((2.4 / 9.0) / 10.0)
    assert math.isclose(res.winner.se, expected_se, rel_tol=1e-9)

    # Within-round mean rarity credit, normalized to sum to 1.0 per paying round.
    credits_by_hk = {m.hotkey: m.credit for m in res.models}
    mean_pass = sum(m.pass_rate for m in res.models) / len(res.models)
    mean_r = sum(m.rarity_score for m in res.models) / len(res.models)
    raw = {
        m.hotkey: max(0.0, m.pass_rate - mean_pass) * max(0.0, (m.rarity_score - mean_r) / res.n_valid_tasks)
        for m in res.models
    }
    raw_sum = sum(raw.values())
    for m in res.models:
        expected = raw[m.hotkey] / raw_sum if raw_sum > 0 else 0.0
        assert math.isclose(m.credit, expected, rel_tol=1e-9, abs_tol=1e-15)
    assert credits_by_hk["hk_z"] > 0.0
    assert credits_by_hk["hk_a"] > 0.0  # multi-earner: runner-up also earns
    assert credits_by_hk["hk_b"] == 0.0
    assert math.isclose(res.credit, 1.0, rel_tol=1e-9)
    assert res.promoted is True


def test_scoring_tiebreak_same_commit_time_uses_hotkey() -> None:
    king = [[FAIL]] * 6
    c_win = [[PASS]] * 6
    metas = [
        CandidateMeta("m_b", "hk_b", 2, commit_time=100.0),
        CandidateMeta("m_a", "hk_a", 1, commit_time=100.0),
    ]
    res = score_round(
        king_codes=king,
        candidate_metas=metas,
        candidate_codes={"m_b": c_win, "m_a": c_win},
    )
    assert res.winner is not None
    assert res.winner.hotkey == "hk_a"
    assert res.promoted is True


def test_scoring_small_positive_delta_is_crowned_without_z_gate() -> None:
    # Small gain: Delta = 0.1 that would fail the legacy z gate is crowned and earns credit.
    king = [[PASS]] * 5 + [[FAIL]] * 5
    cand = [[PASS]] * 6 + [[FAIL]] * 4
    res = score_round(
        king_codes=king,
        candidate_metas=[CandidateMeta("m1", "hk_1", 1, 10.0)],
        candidate_codes={"m1": cand},
        config=ScoringConfig(z=1.5, p=1.5),
    )
    assert res.promoted is True
    assert res.winner is not None and res.winner.delta > 0.0
    assert res.models[0].credit > 0.0


def test_scoring_k_greater_than_1_and_variance_decomposition() -> None:
    # 8 tasks, k=2 samples per task
    king = [[PASS, FAIL], [FAIL, FAIL], [PASS, PASS], [FAIL, PASS]] * 2
    cand = [[PASS, PASS], [PASS, FAIL], [PASS, PASS], [PASS, PASS]] * 2
    res = score_round(
        king_codes=king,
        candidate_metas=[CandidateMeta("m1", "hk_1", 1, 10.0)],
        candidate_codes={"m1": cand},
    )
    assert res.samples_per_task == 2
    assert res.winner is not None
    assert res.winner.total_rollouts == 16
    assert res.winner.delta > 0.0

    var = analyze_variance(king, cand, budget_rollouts_per_model=16)
    assert var["k_observed"] == 2
    assert "budget_projections" in var
    assert "k=1" in var["budget_projections"]
    assert "k=2" in var["budget_projections"]


def test_backtest_scoring_defaults_and_drought_burn_cutoff() -> None:
    cfg = ScoringConfig()
    assert cfg.z == 2.0
    assert cfg.p == 1.5
    assert cfg.half_life_hours == 6.0
    assert cfg.drought_half_lives == 5.0
    assert cfg.burn_credit_floor == 1e-9

    now = 1_000_000.0
    # 1. Empty credits -> 100% burn UID 0 (reason: no_credits)
    w_empty = compute_decayed_weights([], now_ts=now, half_life_hours=6.0, drought_half_lives=5.0, burn_credit_floor=1e-9)
    assert w_empty.is_burn_fallback is True
    assert w_empty.burn_reason == "no_credits"
    assert w_empty.weights_by_uid == {0: 1.0}

    # 2. Credit older than L=5 half-lives (30.1h > 5 * 6h) -> ignored, 100% burn UID 0
    old_only = [CreditEntry("r_old", "hk_1", 11, 1.0, now - 30.1 * 3600.0)]
    w_drought = compute_decayed_weights(old_only, now_ts=now, half_life_hours=6.0, drought_half_lives=5.0)
    assert w_drought.is_burn_fallback is True
    assert "drought_cutoff" in w_drought.burn_reason
    assert w_drought.expired_credits_count == 1
    assert w_drought.active_credits_count == 0
    assert w_drought.weights_by_uid == {0: 1.0}

    # 3. Credit within window but decayed total <= burn_credit_floor -> 100% burn UID 0
    tiny = [CreditEntry("r_tiny", "hk_1", 11, 1e-12, now - 1.0 * 3600.0)]
    w_floor = compute_decayed_weights(tiny, now_ts=now, half_life_hours=6.0, drought_half_lives=5.0, burn_credit_floor=1e-9)
    assert w_floor.is_burn_fallback is True
    assert "below_floor" in w_floor.burn_reason
    assert w_floor.weights_by_uid == {0: 1.0}

    # 4. Normal decay with H=6h: hk_1 got 1.0 exactly 6h ago (decays to 0.5); hk_2 got 1.0 now (stays 1.0)
    entries = [
        CreditEntry("r1", "hk_1", 11, 1.0, now - 6.0 * 3600.0),
        CreditEntry("r2", "hk_2", 22, 1.0, now),
    ]
    w = compute_decayed_weights(entries, now_ts=now, half_life_hours=6.0, drought_half_lives=5.0)
    assert w.is_burn_fallback is False
    assert w.burn_reason == ""
    assert math.isclose(w.decayed_scores["hk_1"], 0.5, rel_tol=1e-9)
    assert math.isclose(w.decayed_scores["hk_2"], 1.0, rel_tol=1e-9)
    assert math.isclose(w.weights_by_uid[11], 1.0 / 3.0, rel_tol=1e-9)
    assert math.isclose(w.weights_by_uid[22], 2.0 / 3.0, rel_tol=1e-9)


def test_rewrite_job_for_workdir_and_bf16_base_guard(tmp_path: Path) -> None:
    work = tmp_path / "train_work"
    work.mkdir()
    batch_bytes = b'{"rows": [1, 2, 3]}'
    (work / "batch.json").write_bytes(batch_bytes)
    (work / "irt.json").write_text("{}", encoding="utf-8")
    good_sha = hashlib.sha256(batch_bytes).hexdigest()

    stored_job = {
        "job_id": "j_av",
        "hotkey": "hk_1",
        "batch_sha256": good_sha,
        "batch_path": "/home/const/subnet120/old_batch.json",
        "irt_snapshot_path": "/home/const/subnet120/old_irt.json",
        "head_links_path": "/home/const/subnet120/links.json",
        "irt_snapshot": {"stale": True},
        "task_start": 50,
        "task_stop": 2000,
    }
    (work / "job.json").write_text(json.dumps(stored_job), encoding="utf-8")

    rewritten = json.loads(rewrite_job_for_workdir(work).decode("utf-8"))
    assert rewritten["batch_path"] == str(work / "batch.json")
    assert rewritten["irt_snapshot_path"] == str(work / "irt.json")
    assert rewritten["head_links_path"] == ""
    assert rewritten["irt_snapshot"] is None
    assert rewritten["task_start"] == 0
    assert rewritten["task_stop"] == 2000

    # Tampered batch.json fails SHA check
    (work / "batch.json").write_bytes(b'{"rows": [999]}')
    with pytest.raises(ValueError, match="sha256 mismatch"):
        rewrite_job_for_workdir(work)

    # Serving bf16 base vs fp32 master guard
    cfg = SyncConfig(work_dir=tmp_path / "w")
    assert cfg.base_hash == "788e24b506cf6abb7dacb892b331fcb3c22b60294a32f721a2d356c70614b8ac"
    assert cfg.base_model_dir.name == cfg.base_hash
    assert cfg.target_paired_tasks == 2000
    assert cfg.max_candidates == 7
    with pytest.raises(ValueError, match="bf16 serving base"):
        SyncConfig(work_dir=tmp_path / "w2", base_hash=cfg.fp32_master_digest)


# ---------------------------------------------------------------------------
# 3. Reply parsing, Prometheus metrics & Adaptive concurrency tests
# ---------------------------------------------------------------------------


def test_final_answer_reasoning_only_and_cap_hit() -> None:
    # Normal content delegates to sn120_v2.gpu.evaluator.read_reply (strips <|im_end|> on stop)
    text, cap, tok = final_answer(
        {
            "choices": [
                {
                    "message": {"reasoning_content": "2+2=4", "content": "\\boxed{4}<|im_end|>"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 123},
        }
    )
    assert text == "\\boxed{4}"
    assert cap is False
    assert tok == 123

    # Reasoning-only stop => empty answer, NOT an error (matches gpu_worker.final_answer)
    text_rstop, cap_rstop, tok_rstop = final_answer(
        {
            "choices": [
                {
                    "message": {"reasoning_content": "stopped mid-thought", "content": None},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 999},
        }
    )
    assert text_rstop == ""
    assert cap_rstop is False
    assert tok_rstop == 999

    # Reasoning-only completion hitting token cap => cap_hit=True (grades as C)
    text2, cap2, tok2 = final_answer(
        {
            "choices": [
                {
                    "message": {"reasoning_content": "long thought...", "content": ""},
                    "finish_reason": "length",
                }
            ],
            "usage": {"completion_tokens": 65536},
        }
    )
    assert text2 == ""
    assert cap2 is True
    assert tok2 == 65536


def test_request_parity_chat_body_defaults() -> None:
    cfg = VllmServeConfig()
    assert cfg.first_port == 8300
    assert cfg.temperature == 1.0
    assert cfg.top_p == 0.95
    assert cfg.top_k == 20
    assert cfg.max_output_tokens == 65536

    task = TaskItem(task_id="t1", prompt="What is 2+2?", reference="4")
    body = build_chat_body(NULL_MODEL, task, 12345, cfg)
    assert body["model"] == NULL_MODEL
    assert body["seed"] == 12345
    assert body["temperature"] == 1.0
    assert body["top_p"] == 0.95
    assert body["top_k"] == 20
    assert body["max_tokens"] == 65536
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1] == {"role": "user", "content": "What is 2+2?"}


def test_trainer_env_workdir_staging_and_adapter_verification(tmp_path: Path) -> None:
    intake_dir = tmp_path / "intake"
    jdir = _write_job_dir(intake_dir, "j1", hotkey="hk_1", uid=1, commit_time=10.0, batch_payload={"rows": [1]})
    (jdir / "irt.json").write_text('{"tasks": []}', encoding="utf-8")
    cand = scan_intake_dir(intake_dir).accepted[0]

    train_work = stage_train_workdir(cand, tmp_path / "train_work")
    assert (train_work / "job.json").is_file()
    assert (train_work / "batch.json").is_file()
    assert (train_work / "irt.json").is_file()

    cfg = SyncConfig(work_dir=tmp_path / "w")
    env = build_liquid_train_env(cfg, gpu_id=3, code_v2_path=Path("/root/liq/code/v2"))
    assert env["SN120_LIQUID_SHARED"] == "/root/liq/fleet/shared"
    assert env["SN120_RESERVE_DIR"] == "/root/liq/reserve-live"
    assert env["SN120_LIQUID_ADMITTED_ON_AV"] == "1"
    assert env["SN120_EPOCH_DEFER_KING"] == "1"
    assert env["SN120_PERSIST_TRAIN_CACHE"] == "1"
    assert env["SN120_SEQ_NO_EARLY_STOP"] == "1"
    assert env["SN120_SEQ_CLAIM_WINDOW"] == "0"
    assert env["SN120_LIQUID_TRAIN_GPUS"] == "3"
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["PYTHONPATH"] == "/root/liq/code/v2"

    # Build a valid adapter directory and verify manifest_digest + required files
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter_dir / "train_report.json").write_text('{"ok": true}', encoding="utf-8")
    files = {
        name: file_sha256(adapter_dir / name)
        for name in ("adapter_config.json", "adapter_model.safetensors", "train_report.json")
    }
    lora_hash = manifest_digest(files)

    ok, err = verify_adapter_dir(adapter_dir, expected_files=files, expected_lora_hash=lora_hash)
    assert ok is True
    assert err == ""

    # Tampered file fails verification
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"corrupt")
    ok2, err2 = verify_adapter_dir(adapter_dir, expected_files=files, expected_lora_hash=lora_hash)
    assert ok2 is False
    assert "sha256 mismatch" in err2


def test_live_catalog_adapter_uses_allow_retired_and_properties_no_fallback(tmp_path: Path) -> None:
    calls: list[tuple[Path | None, bool]] = []

    class StubLiveCatalog:
        def __init__(self, root=None, *, allow_retired: bool) -> None:
            calls.append((root, allow_retired))
            self._tasks = {"t1": type("T", (), {"problem": "1+1", "answer": "2"})()}

        @property
        def task_ids(self) -> tuple[str, ...]:
            return ("t1",)

        @property
        def sha256(self) -> str:
            return "abc123catalogsha"

        def task(self, task_id: str):
            return self._tasks[task_id]

    adapter = LiveCatalogAdapter(reserve_dir=tmp_path, allow_retired=True, catalog_cls=StubLiveCatalog)
    assert calls == [(tmp_path, True)]
    assert tuple(adapter.task_ids()) == ("t1",)
    assert adapter.snapshot_id() == "abc123catalogsha"
    assert adapter.get_task("t1").reference == "2"

    # Must NOT silently fall back when LiveCatalog raises TypeError
    class BrokenLiveCatalog:
        def __init__(self, root=None, *, allow_retired: bool) -> None:
            raise TypeError("bad catalog init")

    with pytest.raises(TypeError, match="bad catalog init"):
        LiveCatalogAdapter(reserve_dir=tmp_path, catalog_cls=BrokenLiveCatalog)


def test_live_catalog_adapter_excludes_withdrawn_from_draw_but_resolves_them(tmp_path: Path) -> None:
    class StubLiveCatalog:
        def __init__(self, root=None, *, allow_retired: bool) -> None:
            self._tasks = {
                tid: type("T", (), {"problem": "1+1", "answer": "2"})()
                for tid in ("dapo:1", "dapo:2", "gen:3")
            }

        @property
        def task_ids(self) -> tuple[str, ...]:
            return ("dapo:1", "dapo:2", "gen:3")

        @property
        def sha256(self) -> str:
            return "abc123catalogsha"

        def task(self, task_id: str):
            return self._tasks[task_id]

    (tmp_path / "withdrawn.jsonl").write_text(
        '{"added_at":"2026-12-04","id":"dapo:2","reason":"quality:bad_key"}\n', encoding="utf-8"
    )
    adapter = LiveCatalogAdapter(reserve_dir=tmp_path, allow_retired=True, catalog_cls=StubLiveCatalog)
    assert tuple(adapter.task_ids()) == ("dapo:1", "gen:3")
    # A saved draw from an earlier round may still reference a withdrawn task.
    assert adapter.get_task("dapo:2").reference == "2"
    assert adapter.snapshot_id() == "abc123catalogsha"


def test_math_grader_backend_timeout_retry_and_main_thread_guard() -> None:
    calls: list[dict[str, object]] = []

    class FakeGradeObj:
        def __init__(self, code: str, rule: str, machine_cause: str | None = None) -> None:
            self.code = code
            self.cap_hit = False
            self.answer = "4" if code == PASS else None
            self.rule = rule
            self.machine_cause = machine_cause

    class StubGraderMod:
        GRADER_VERSION = "math-verify-0.9.0+lenient-v3"

        def grade(self, target, text, cap_hit, *, parse_timeout: int = 5, verify_timeout: int = 5):
            calls.append({"parse_timeout": parse_timeout, "verify_timeout": verify_timeout})
            if len(calls) == 1:
                return FakeGradeObj(ERROR, "grader-timeout", machine_cause="time-limit")
            return FakeGradeObj(PASS, "live")

    backend = MathGraderBackend(
        require_main_thread=True,
        retry_parse_timeout_s=30,
        retry_verify_timeout_s=30,
        grader_mod=StubGraderMod(),
    )
    task = TaskItem(task_id="t1", prompt="2+2", reference="4")
    res = backend.grade(task, "\\boxed{4}", False)
    assert res.code == PASS
    assert res.reward == 1.0
    assert len(calls) == 2
    assert calls[1] == {"parse_timeout": 30, "verify_timeout": 30}

    # Verify non-main-thread guard raises RuntimeError
    thread_err: list[Exception] = []

    def _bg() -> None:
        try:
            backend.grade(task, "\\boxed{4}", False)
        except Exception as exc:  # noqa: BLE001
            thread_err.append(exc)

    t = threading.Thread(target=_bg)
    t.start()
    t.join()
    assert len(thread_err) == 1
    assert isinstance(thread_err[0], RuntimeError)


def test_symmetric_drop_rule_within_and_above_half_percent() -> None:
    # 200 tasks: 1 ungradable task = 0.5% (exactly at threshold) -> symmetrically scored F for all models
    king = [[PASS]] * 200
    cand = [[PASS]] * 200
    cand[10] = [ERROR]  # challenger has E on task 10; king had P on task 10

    clean_k, clean_c, dropped = apply_symmetric_drop(king, {"m1": cand}, max_ungradable_fraction=0.005)
    assert dropped == (10,)
    assert clean_k[10] == [FAIL]
    assert clean_c["m1"][10] == [FAIL]

    # Through score_round: king and challenger both get F on task 10 -> Delta == 0.0 (no bias against challenger!)
    res = score_round(
        king_codes=king,
        candidate_metas=[CandidateMeta("m1", "hk_1", 1, 10.0)],
        candidate_codes={"m1": cand},
        config=ScoringConfig(max_ungradable_fraction=0.005),
    )
    assert res.symmetric_dropped_tasks == (10,)
    assert res.winner is not None
    assert res.winner.delta == 0.0

    # 2 ungradable tasks out of 200 = 1.0% > 0.5% -> raises UngradableThresholdError
    cand_bad = [[PASS]] * 200
    cand_bad[10] = [ERROR]
    cand_bad[20] = [ERROR]
    with pytest.raises(UngradableThresholdError):
        score_round(
            king_codes=king,
            candidate_metas=[CandidateMeta("m1", "hk_1", 1, 10.0)],
            candidate_codes={"m1": cand_bad},
            config=ScoringConfig(max_ungradable_fraction=0.005),
        )


def test_prometheus_parser_and_adaptive_concurrency() -> None:
    sample_text = """
# HELP vllm:kv_cache_usage_perc KV-cache usage
vllm:kv_cache_usage_perc{model_name="null"} 0.72
vllm:num_requests_running{model_name="null"} 384
vllm:num_requests_waiting{model_name="null"} 0
vllm:num_preemptions_total{model_name="null"} 0
vllm:generation_tokens_total{model_name="null"} 500000
"""
    s = parse_prometheus_metrics(sample_text, gpu_id=0)
    assert math.isclose(s.kv_cache_usage, 0.72)
    assert s.requests_running == 384.0
    assert s.requests_waiting == 0.0
    assert s.preemptions_total == 0.0
    assert s.generation_tokens_total == 500000.0

    ctrl = AdaptiveConcurrencyController(
        [0],
        initial=384,
        minimum=64,
        maximum=640,
        adaptive=True,
        kv_high_water=0.88,
        kv_low_water=0.75,
    )
    # Low KV -> ramps up
    lim1 = ctrl.update_from_metrics(0, kv_usage=0.60, preemptions_total=0.0)
    assert lim1 > 384
    # High KV -> backs off
    lim2 = ctrl.update_from_metrics(0, kv_usage=0.92, preemptions_total=0.0)
    assert lim2 < lim1
    # Preemption -> sharper back-off
    lim3 = ctrl.update_from_metrics(0, kv_usage=0.80, preemptions_total=2.0)
    assert lim3 < lim2


def test_vllm_argv_contains_required_qwen4_flags_and_no_mtp(tmp_path: Path) -> None:
    cfg = VllmServeConfig()
    argv = build_vllm_argv(staged_base_dir=tmp_path / "base", port=8300, cfg=cfg, max_loras=7)
    joined = " ".join(argv)
    for required in (
        "--port 8300",
        "--enable-lora",
        "--max-lora-rank 16",
        "--served-model-name null",
        "--dtype bfloat16",
        "--kv-cache-dtype nvfp4",
        "--max-model-len 69632",
        "--enable-prefix-caching",
        "--max-num-seqs 512",
        "--gpu-memory-utilization 0.90",
        "--trust-remote-code",
        "--reasoning-parser qwen4",
        "--enable-auto-tool-choice",
        "--tool-call-parser qwen4",
        "--attention-config.indexer_kv_dtype fp8",
        "--scheduling-policy priority",
        '--limit-mm-per-prompt {"image":0,"video":0}',
        "--cudagraph-capture-sizes 1 2 4 8 16 24 32 48 64 96 128 192 256 384 512 768 1024 1536 2048 3072 4096 6144 8192",
    ):
        assert required in joined
    assert "--compilation-config" not in joined
    assert "speculative" not in joined
    assert "mtp" not in joined.lower()


# ---------------------------------------------------------------------------
# 4. Scheduler Layout A vs Layout B vs Hybrid tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", [LAYOUT_STATIC, LAYOUT_SHARED, LAYOUT_HYBRID])
def test_scheduler_layouts_cover_exact_same_paired_set_and_main_thread_grading(
    tmp_path: Path,
    layout: str,
) -> None:
    catalog = SyntheticCatalog(n_tasks=40)
    draw = build_round_draw(
        round_id="r_test",
        head_version_id="head_0",
        catalog=catalog,
        n_tasks=16,
        samples_per_task=1,
        entropy="fixed_entropy",
    )
    adapters = {f"cand_{i}": tmp_path / f"a_{i}" for i in range(3)}
    cfg = SyncConfig(
        work_dir=tmp_path / f"w_{layout}",
        n_gpus=4,
        n_tasks=16,
        samples_per_task=1,
        layout=layout,
        hybrid_groups=2,
        queue_order=QUEUE_TASK_MAJOR,
        client_concurrency_per_gpu=8,
        metrics_poll_interval_s=0.2,
    )
    plan = build_schedule_plan(config=cfg, draw=draw, model_adapters=adapters)
    pool = FakeVllmPool(n_gpus=4, base_latency_s=0.0002, cold_start_s=0.0, lora_swap_s=0.0)
    pool.ensure_ready(
        head_version_id="head_0",
        base_model_dir=tmp_path,
        gpu_loras=plan.gpu_loras,
        max_loras_per_gpu=plan.max_loras_per_gpu,
    )

    grader_threads: set[int] = set()
    base_grader = FakeGraderBackend()

    class ThreadCheckingGrader:
        version = base_grader.version

        def grade(self, task, text, cap_hit):
            grader_threads.add(threading.get_ident())
            return base_grader.grade(task, text, cap_hit)

    all_models = [NULL_MODEL, *adapters.keys()]
    sched = EvalScheduler(config=cfg, pool=pool, grader=ThreadCheckingGrader())
    res = sched.run(round_id="r_test", draw=draw, plan=plan, all_models=all_models)

    assert res.completed_paired_tasks == 16
    assert res.total_rollouts_executed == 4 * 16
    # Every grade ran strictly on the main thread
    assert grader_threads == {threading.main_thread().ident}
    # Every model saw the exact same seeds for each task_idx
    seeds_by_model: dict[str, list[int]] = {}
    for _gpu, model, seed in pool.requests_seen:
        seeds_by_model.setdefault(model, []).append(seed)
    expected_seeds = sorted(draw.seed_for(j, 0) for j in range(16))
    for m in all_models:
        assert sorted(seeds_by_model[m]) == expected_seeds


def test_layout_b_work_stealing_reduces_straggler_tail_vs_layout_a(tmp_path: Path) -> None:
    """When one model is 8x slower, Layout A suffers a huge per-GPU tail while Layout B balances all GPUs."""
    catalog = SyntheticCatalog(n_tasks=40)
    draw = build_round_draw(
        round_id="r_tail",
        head_version_id="head_0",
        catalog=catalog,
        n_tasks=24,
        samples_per_task=1,
        entropy="tail_test",
    )
    adapters = {"cand_fast1": tmp_path / "a1", "cand_fast2": tmp_path / "a2", "cand_slow": tmp_path / "a3"}
    all_models = [NULL_MODEL, *adapters.keys()]
    latencies = {
        NULL_MODEL: 0.0005,
        "cand_fast1": 0.0005,
        "cand_fast2": 0.0005,
        "cand_slow": 0.008,  # 16x slower straggler model
    }

    def _run_layout(layout: str):
        cfg = SyncConfig(
            work_dir=tmp_path / f"tail_{layout}",
            n_gpus=4,
            n_tasks=24,
            layout=layout,
            client_concurrency_per_gpu=2,
            metrics_poll_interval_s=0.5,
        )
        plan = build_schedule_plan(config=cfg, draw=draw, model_adapters=adapters)
        pool = FakeVllmPool(
            n_gpus=4,
            model_latency_s=latencies,
            cold_start_s=0.0,
            lora_swap_s=0.0,
        )
        pool.ensure_ready(
            head_version_id="head_0",
            base_model_dir=tmp_path,
            gpu_loras=plan.gpu_loras,
            max_loras_per_gpu=plan.max_loras_per_gpu,
        )
        sched = EvalScheduler(config=cfg, pool=pool, grader=FakeGraderBackend())
        return sched.run(round_id="r_tail", draw=draw, plan=plan, all_models=all_models)

    res_a = _run_layout(LAYOUT_STATIC)
    res_b = _run_layout(LAYOUT_SHARED)

    assert res_a.completed_paired_tasks == 24
    assert res_b.completed_paired_tasks == 24
    # Layout B finishes faster and has much smaller straggler tail than Layout A
    assert res_b.tail_s < res_a.tail_s
    assert res_b.eval_wall_s < res_a.eval_wall_s


def test_wall_clock_budget_preserves_paired_prefix(tmp_path: Path) -> None:
    catalog = SyntheticCatalog(n_tasks=100)
    draw = build_round_draw(
        round_id="r_budget",
        head_version_id="head_0",
        catalog=catalog,
        n_tasks=60,
        samples_per_task=1,
        entropy="budget",
    )
    adapters = {"cand_1": tmp_path / "a1"}
    cfg = SyncConfig(
        work_dir=tmp_path / "w_budget",
        n_gpus=2,
        n_tasks=60,
        layout=LAYOUT_SHARED,
        queue_order=QUEUE_INTERLEAVED,
        client_concurrency_per_gpu=2,
        eval_budget_s=0.04,  # Tight wall-clock budget -> stops mid-draw
        metrics_poll_interval_s=0.5,
    )
    plan = build_schedule_plan(config=cfg, draw=draw, model_adapters=adapters)
    pool = FakeVllmPool(n_gpus=2, base_latency_s=0.005, cold_start_s=0.0, lora_swap_s=0.0)
    pool.ensure_ready(
        head_version_id="head_0",
        base_model_dir=tmp_path,
        gpu_loras=plan.gpu_loras,
        max_loras_per_gpu=plan.max_loras_per_gpu,
    )
    sched = EvalScheduler(config=cfg, pool=pool, grader=FakeGraderBackend())
    res = sched.run(round_id="r_budget", draw=draw, plan=plan, all_models=[NULL_MODEL, "cand_1"])
    assert res.budget_hit is True
    assert 0 < res.completed_paired_tasks < 60
    # Every task in 0..completed_paired_tasks-1 has both null and cand_1 outcomes
    for j in range(res.completed_paired_tasks):
        assert (NULL_MODEL, j, 0) in res.outcomes
        assert ("cand_1", j, 0) in res.outcomes


# ---------------------------------------------------------------------------
# 5. End-to-end SyncEvalServer, SQLite restart resume & warm loop tests
# ---------------------------------------------------------------------------


def test_end_to_end_round_resume_and_warm_loop(tmp_path: Path) -> None:
    intake_dir = tmp_path / "intake"
    intake_dir.mkdir()
    _write_job_dir(intake_dir, "j_strong", hotkey="hk_strong", uid=10, commit_time=100.0, batch_payload={"rows": [1]})
    _write_job_dir(intake_dir, "j_weak", hotkey="hk_weak", uid=20, commit_time=110.0, batch_payload={"rows": [2]})

    work_dir = tmp_path / "work"
    cfg = SyncConfig(
        work_dir=work_dir,
        n_gpus=4,
        n_tasks=20,
        samples_per_task=1,
        layout=LAYOUT_SHARED,
        pipeline_vllm_start=False,
        client_concurrency_per_gpu=4,
        metrics_poll_interval_s=0.5,
        vllm=VllmServeConfig(keep_warm_between_rounds=True),
    )
    intake = scan_intake_dir(intake_dir)
    strong_id = next(c.model_id for c in intake.accepted if c.hotkey == "hk_strong")
    weak_id = next(c.model_id for c in intake.accepted if c.hotkey == "hk_weak")

    pool = FakeVllmPool(
        n_gpus=4,
        model_pass_rates={NULL_MODEL: 0.25, strong_id: 0.95, weak_id: 0.30},
        base_latency_s=0.0001,
        cold_start_s=0.005,
        lora_swap_s=0.001,
        keep_warm=True,
    )
    server = SyncEvalServer(
        config=cfg,
        catalog=SyntheticCatalog(n_tasks=50),
        trainer=FakeTrainBackend(),
        pool=pool,
        grader=FakeGraderBackend(),
    )
    try:
        # Round 1: cold start, hk_strong wins & gets promoted
        r1 = server.run_round(round_id="r001", intake_dir=intake_dir, entropy="ent_1", now_ts=10000.0)
        assert r1["scoring"]["winner"]["hotkey"] == "hk_strong"
        assert r1["scoring"]["promoted"] is True
        assert r1["promotion"]["mode"] == "shadow_plan_only"
        assert Path(r1["promotion"]["plan_path"]).is_file()
        w1 = r1["weights"]["weights_by_uid"]
        assert w1["10"] > 0.5
        assert math.isclose(sum(w1.values()), 1.0, rel_tol=1e-9)
        shares = server.state._conn.execute(
            "SELECT hotkey, credit FROM credit_shares WHERE round_id='r001'"
        ).fetchall()
        assert {row[0] for row in shares} <= {"hk_strong", "hk_weak"}
        assert any(row[0] == "hk_strong" and row[1] > 0 for row in shares)
        assert r1["burn"]["triggered"] is False
        assert r1["burn"]["reason"] == ""
        assert r1["throughput"]["paired_tasks"] == 20
        assert r1["throughput"]["target_paired_tasks"] == 2000
        assert r1["throughput"]["below_target_paired_tasks"] is True
        assert r1["scoring"]["below_target_paired_tasks"] is True
        assert "below target_paired_tasks=2000" in r1["scoring"]["paired_tasks_warning"]
        assert pool.cold_starts == 1
        assert pool.warm_reuses == 0

        # Round 2 on SAME head version -> warm server reuse (0 cold starts!)
        r2 = server.run_round(
            round_id="r002",
            intake_dir=intake_dir,
            entropy="ent_2",
            now_ts=13600.0,
            head_version_id=r1["head_version_id"],
        )
        assert r2["serving"]["warm_reused_gpus"] == 4.0
        assert r2["timings"]["server_start_s"] == 0.0
        assert pool.warm_reuses == 1

        # Re-run r001 to verify SQLite resume skips all already-persisted rollouts
        r1_resumed = server.run_round(round_id="r001", intake_dir=intake_dir, entropy="ent_1", now_ts=10000.0)
        assert r1_resumed["throughput"]["resumed_rollouts"] == 3 * 20
        assert r1_resumed["throughput"]["total_rollouts_executed"] == 0
    finally:
        server.close(shutdown_pool=True)


# ---------------------------------------------------------------------------
# 6. Benchmark harness & CLI tests
# ---------------------------------------------------------------------------


def test_benchmark_harness_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    intake_dir = tmp_path / "intake"
    intake_dir.mkdir()
    _write_job_dir(intake_dir, "j1", hotkey="hk_1", uid=1, commit_time=10.0, batch_payload={"rows": [1]})
    _write_job_dir(intake_dir, "j2", hotkey="hk_2", uid=2, commit_time=20.0, batch_payload={"rows": [2]})

    out_dir = tmp_path / "bench_out"
    base_cfg = SyncConfig(
        work_dir=tmp_path / "bench_work",
        n_gpus=4,
        n_tasks=10,
        client_concurrency_per_gpu=4,
        metrics_poll_interval_s=0.5,
    )
    cases = [
        BenchCase(name="a_static", layout=LAYOUT_STATIC, client_concurrency_per_gpu=4, n_tasks=10, samples_per_task=1),
        BenchCase(name="b_shared", layout=LAYOUT_SHARED, client_concurrency_per_gpu=4, n_tasks=10, samples_per_task=1, n_rounds=2),
        BenchCase(name="b_k2", layout=LAYOUT_SHARED, client_concurrency_per_gpu=4, n_tasks=5, samples_per_task=2),
    ]
    summary = run_benchmark_suite(
        base_config=base_cfg,
        intake_dir=intake_dir,
        out_dir=out_dir,
        cases=cases,
        catalog=SyntheticCatalog(n_tasks=40),
        trainer=FakeTrainBackend(),
        pool_factory=lambda c: FakeVllmPool(n_gpus=c.n_gpus, base_latency_s=0.0001, cold_start_s=0.0, lora_swap_s=0.0),
        grader=FakeGraderBackend(),
    )
    assert summary["n_cases"] == 3
    assert (out_dir / "bench_summary.json").is_file()
    for c in cases:
        assert (out_dir / f"bench_{c.name}.json").is_file()

    # CLI smoke test: run-round --fake, status, score
    cli_work = tmp_path / "cli_work"
    rc = cli_main(
        [
            "run-round",
            "--fake",
            "--work-dir",
            str(cli_work),
            "--intake-dir",
            str(intake_dir),
            "--round-id",
            "cli_r1",
            "--n-gpus",
            "2",
            "--n-tasks",
            "8",
            "--concurrency",
            "4",
        ]
    )
    assert rc == 0
    out_round = json.loads(capsys.readouterr().out)
    assert out_round["round_id"] == "cli_r1"

    rc2 = cli_main(["status", "--work-dir", str(cli_work)])
    assert rc2 == 0
    out_status = json.loads(capsys.readouterr().out)
    assert len(out_status["rounds"]) == 1

    rollouts_file = cli_work / "rounds" / "cli_r1" / "rollouts.jsonl"
    rc3 = cli_main(["score", "--rollouts", str(rollouts_file)])
    assert rc3 == 0
    out_score = json.loads(capsys.readouterr().out)
    assert out_score["scoring"]["n_paired_tasks"] == 8

    rc4 = cli_main(["analyze", "--rollouts", str(rollouts_file)])
    assert rc4 == 0
    out_analyze = json.loads(capsys.readouterr().out)
    assert out_analyze["n_complete_paired_tasks"] == 8
    assert "concordance" in out_analyze
    assert "tail_diagnostics" in out_analyze


# ---------------------------------------------------------------------------
# 7. Optimization Cycle 1 tests
# ---------------------------------------------------------------------------


def test_multi_env_grader_routes_swe_and_if_without_touching_math_grader() -> None:
    calls: list[str] = []

    class StubMath:
        GRADER_VERSION = "math-verify-0.9.0+lenient-v3"

        def grade(self, target, text, cap_hit):
            calls.append(f"math:{target.task_id}")
            return type("G", (), {"code": PASS, "cap_hit": False, "answer": "4", "rule": "live", "machine_cause": None})()

    class StubSwe:
        def grade(self, target, text, cap_hit):
            calls.append(f"swe:{target.task_id}")
            return {"code": PASS, "rule": "swe_passed"}

    class StubIf:
        def score(self, target, text, cap_hit):
            calls.append(f"if:{target.task_id}")
            return {"code": FAIL, "rule": "if_failed"}

    grader = MathGraderBackend(
        require_main_thread=True,
        grader_mod=StubMath(),
        swe_scorer=StubSwe(),
        if_scorer=StubIf(),
    )
    t_swe = TaskItem(task_id="swe:184", prompt="fix bug", reference="")
    t_if = TaskItem(task_id="if:42", prompt="follow instructions", reference="")
    t_math = TaskItem(task_id="math:1", prompt="2+2", reference="4")

    assert grader.grade(t_swe, "diff --git ...", False).code == PASS
    assert grader.grade(t_if, "hello", False).code == FAIL
    assert grader.grade(t_math, "\\boxed{4}", False).code == PASS
    assert calls == ["swe:swe:184", "if:if:42", "math:math:1"]


def test_fair_share_and_task_affinity_use_all_8_gpus_and_co_locate_models(tmp_path: Path) -> None:
    """With concurrency=768 and M=16 tasks across 8 GPUs, fair-share ensures ALL 8 GPUs
    get work (2 tasks * 4 models = 8 rollouts each) and task-affinity routes all models
    for a task to the same GPU for prefix-cache hits.
    """
    catalog = SyntheticCatalog(n_tasks=32)
    draw = build_round_draw(
        round_id="r_fair",
        head_version_id="head_0",
        catalog=catalog,
        n_tasks=16,
        samples_per_task=1,
        entropy="fair_entropy",
    )
    adapters = {f"cand_{i}": tmp_path / f"a_{i}" for i in range(3)}
    all_models = [NULL_MODEL, *adapters.keys()]
    cfg = SyncConfig(
        work_dir=tmp_path / "w_fair",
        n_gpus=8,
        n_tasks=16,
        layout=LAYOUT_SHARED,
        queue_order=QUEUE_TASK_MAJOR,
        task_affinity_dispatch=True,
        client_concurrency_per_gpu=768,  # Much larger than total rollouts (64)!
        metrics_poll_interval_s=0.5,
    )
    plan = build_schedule_plan(config=cfg, draw=draw, model_adapters=adapters)
    pool = FakeVllmPool(n_gpus=8, base_latency_s=0.0005, cold_start_s=0.0, lora_swap_s=0.0)
    pool.ensure_ready(
        head_version_id="head_0",
        base_model_dir=tmp_path,
        gpu_loras=plan.gpu_loras,
        max_loras_per_gpu=plan.max_loras_per_gpu,
    )
    sched = EvalScheduler(config=cfg, pool=pool, grader=FakeGraderBackend())
    res = sched.run(round_id="r_fair", draw=draw, plan=plan, all_models=all_models)

    assert res.completed_paired_tasks == 16
    # Every single GPU got work (no 0-rollout idle GPUs!)
    assert all(res.per_gpu_rollouts[g] > 0 for g in range(8))
    # Task affinity: every model for a given task_idx executed on the SAME GPU
    gpus_by_task: dict[int, set[int]] = {}
    for (_model, task_idx, _sample), outcome in res.outcomes.items():
        gpus_by_task.setdefault(task_idx, set()).add(outcome.gpu_id)
    assert all(len(gpus) == 1 for gpus in gpus_by_task.values())


def test_longest_first_non_leaking_ordering_and_stratified_draw(tmp_path: Path) -> None:
    t_short = TaskItem(task_id="t_short", prompt="1+1", reference="2", env_id="if_verify_v1")
    t_long = TaskItem(task_id="t_long", prompt="x" * 2000, reference="999", env_id="swe_patch_v1")
    t_hist = TaskItem(task_id="t_hist", prompt="2+2", reference="4", env_id="math_v1")

    history = {"t_hist": 55000.0}
    assert predict_task_length_score(t_hist, history) > predict_task_length_score(t_long, history)
    assert predict_task_length_score(t_long, history) > predict_task_length_score(t_short, history)

    # Build a plan with QUEUE_LONGEST_FIRST and verify task order starts with t_hist, then t_long, then t_short
    from sn120_v2.sync.draw import RoundDraw

    draw = RoundDraw(
        round_id="r_lf",
        head_version_id="h0",
        entropy="e",
        round_seed="s",
        snapshot_id="snap",
        tasks=(t_short, t_long, t_hist),
        samples_per_task=1,
    )
    cfg = SyncConfig(work_dir=tmp_path / "w_lf", n_gpus=2, n_tasks=3, queue_order=QUEUE_LONGEST_FIRST)
    plan = build_schedule_plan(
        config=cfg,
        draw=draw,
        model_adapters={"c1": tmp_path / "c1"},
        history_lengths=history,
    )
    ordered_task_ids = [item.task_id for item in plan.queue_items[0]]
    assert ordered_task_ids == ["t_hist", "t_hist", "t_long", "t_long", "t_short", "t_short"]

    # Difficulty-stratified draw selects proportionally across difficulty strata
    pool_ids = [f"task_{i:03d}" for i in range(100)]
    diffs = {f"task_{i:03d}": i / 100.0 for i in range(100)}
    chosen = stratified_draw(pool_ids, diffs, "snap", "seed_123", n_tasks=20, n_strata=5)
    assert len(chosen) == 20
    assert len(set(chosen)) == 20
    # Each quintile [0..19], [20..39], ..., [80..99] must have exactly 4 tasks
    bins = [0] * 5
    for tid in chosen:
        idx = int(tid.split("_")[1])
        bins[idx // 20] += 1
    assert bins == [4, 4, 4, 4, 4]


def test_bench_warm_pool_reuse_and_pipelined_prewarm(tmp_path: Path) -> None:
    intake_dir = tmp_path / "intake"
    intake_dir.mkdir()
    _write_job_dir(intake_dir, "j1", hotkey="hk_1", uid=1, commit_time=10.0, batch_payload={"rows": [1]})
    _write_job_dir(intake_dir, "j2", hotkey="hk_2", uid=2, commit_time=20.0, batch_payload={"rows": [2]})

    pools_created: list[FakeVllmPool] = []

    def pool_factory(c: SyncConfig) -> FakeVllmPool:
        p = FakeVllmPool(n_gpus=c.n_gpus, base_latency_s=0.0001, cold_start_s=0.005, lora_swap_s=0.0, keep_warm=True)
        pools_created.append(p)
        return p

    base_cfg = SyncConfig(
        work_dir=tmp_path / "bw",
        n_gpus=4,
        n_tasks=8,
        client_concurrency_per_gpu=4,
        pipeline_vllm_start=True,
        metrics_poll_interval_s=0.5,
    )
    cases = [
        BenchCase(name="c1_static", layout=LAYOUT_STATIC, client_concurrency_per_gpu=4, n_tasks=8),
        BenchCase(name="c2_shared", layout=LAYOUT_SHARED, client_concurrency_per_gpu=8, n_tasks=8),
    ]
    run_benchmark_suite(
        base_config=base_cfg,
        intake_dir=intake_dir,
        out_dir=tmp_path / "bout",
        cases=cases,
        catalog=SyntheticCatalog(n_tasks=30),
        trainer=FakeTrainBackend(),
        pool_factory=pool_factory,
        grader=FakeGraderBackend(),
    )
    # Only ONE pool was created and reused warmly across both compatible cases!
    assert len(pools_created) == 1
    assert pools_created[0].warm_reuses >= 1
    # Pipelined prewarm ran on all 4 GPUs (2 idle GPUs + 2 training GPUs)
    assert pools_created[0].prewarmed_gpus == {0, 1, 2, 3}


def test_offline_analysis_all_pass_all_fail_and_mx1_vs_halfmx2() -> None:
    # 8 tasks, k=2 samples, king + 1 challenger
    # Tasks 0,1: all-pass; Tasks 2,3: all-fail; Tasks 4..7: discordant
    rows = []
    for t in range(8):
        for s in range(2):
            if t in (0, 1):
                k_code, c_code = PASS, PASS
            elif t in (2, 3):
                k_code, c_code = FAIL, FAIL
            else:
                k_code = PASS if (t + s) % 2 == 0 else FAIL
                c_code = PASS
            tok = 40000 if t == 7 else 5000
            rows.append(
                {
                    "model_id": NULL_MODEL,
                    "task_idx": t,
                    "sample_idx": s,
                    "code": k_code,
                    "completion_tokens": tok,
                    "latency_s": 100.0 if t == 7 else 10.0,
                    "cap_hit": False,
                }
            )
            rows.append(
                {
                    "model_id": "cand_1",
                    "task_idx": t,
                    "sample_idx": s,
                    "code": c_code,
                    "completion_tokens": tok,
                    "latency_s": 120.0 if t == 7 else 12.0,
                    "cap_hit": False,
                }
            )
    out = analyze_rollouts(rows, heavy_token_threshold=30000)
    assert out["n_complete_paired_tasks"] == 8
    assert out["samples_per_task_k"] == 2
    assert math.isclose(out["concordance"]["all_pass_fraction"], 0.25)
    assert math.isclose(out["concordance"]["all_fail_fraction"], 0.25)
    assert math.isclose(out["concordance"]["discordant_fraction"], 0.50)
    assert "empirical_mx1_vs_halfmx2" in out["per_model"]["cand_1"]
    assert "M=2000" in out["per_model"]["cand_1"]["se_projections_at_observed_k"]
    assert out["tail_diagnostics"]["heavy_tasks_count"] == 1
    assert out["tail_diagnostics"]["heavy_tasks_token_share"] > 0.5

    soft, hard = ensure_fd_limit(4096)
    assert soft > 0 and (hard == -1 or soft <= hard)
