"""Shadow synchronous parallel eval server orchestrator.

Executes full synchronous rounds on 8xB300 (or fake backends for CPU tests):
intake -> parallel LoRA training -> warm/cold vLLM serving -> paired evaluation
with main-thread grading -> winner-take-all convex scoring & exponential decay ->
shadow promotion -> SQLite persistence & machine-readable JSON round report.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..types import ERROR, NULL_MODEL
from .config import SyncConfig
from .draw import RoundDraw, TaskCatalog, build_round_draw
from .grading import GraderBackend
from .intake import Candidate, IntakeResult, scan_intake_dir
from .promotion import PromotionRecord, promote_winner
from .scheduler import EvalRunResult, EvalScheduler, RolloutOutcome, build_schedule_plan
from .scoring import (
    CandidateMeta,
    RoundScoreResult,
    WeightsResult,
    analyze_variance,
    compute_decayed_weights,
    score_round,
)
from .state import SyncStateStore
from .trainer import TrainBackend, TrainJobResult, train_candidates_parallel
from .vllm_pool import ServerPoolProtocol


class SyncEvalServer:
    """Orchestrates single and multi-round synchronous evaluations."""

    def __init__(
        self,
        *,
        config: SyncConfig,
        catalog: TaskCatalog,
        trainer: TrainBackend,
        pool: ServerPoolProtocol,
        grader: GraderBackend,
        state: SyncStateStore | None = None,
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.trainer = trainer
        self.pool = pool
        self.grader = grader
        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        self.state = state if state is not None else SyncStateStore(config.work_dir / "sync_state.db")
        self._owns_state = state is None

        self.state.ensure_head(
            head_version_id=config.king_head_version,
            base_hash=config.base_hash,
            fp32_master_digest=config.fp32_master_digest,
            metadata={"genesis": True},
        )

    def close(self, *, shutdown_pool: bool = True) -> None:
        if shutdown_pool:
            self.pool.shutdown()
        if self._owns_state:
            self.state.close()

    def _current_head_version(self) -> str:
        latest = self.state.latest_head()
        if latest and latest.get("head_version_id"):
            return str(latest["head_version_id"])
        return self.config.king_head_version

    def _head_record(self, head_version_id: str) -> dict[str, Any] | None:
        getter = getattr(self.state, "get_head", None)
        if callable(getter):
            return getter(head_version_id)
        latest = self.state.latest_head()
        if latest and latest.get("head_version_id") == head_version_id:
            return latest
        return None

    def _base_dir_for_head(self, head_version_id: str) -> Path:
        """bf16 serving directory of ``head_version_id`` (folded heads live under their own base hash)."""
        rec = self._head_record(head_version_id)
        base_hash = str(rec["base_hash"]) if rec and rec.get("base_hash") else self.config.base_hash
        return Path(self.config.cache_root) / base_hash

    def _activate_head_for_training(self, head_version_id: str) -> None:
        """Point the training subprocess at the active head manifest (live fold mode only)."""
        if self.config.promotion_mode != "live_fold":
            os.environ.pop("SN120_SYNC_HEAD_MANIFEST", None)
            return
        manifest = self.config.work_dir / "heads" / f"{head_version_id}.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"missing head manifest for active head {head_version_id[:12]}: {manifest}")
        os.environ["SN120_SYNC_HEAD_MANIFEST"] = str(manifest)

    def _load_resumed_outcomes(self, round_id: str) -> dict[tuple[str, int, int], RolloutOutcome]:
        raw = self.state.load_rollouts(round_id)
        out: dict[tuple[str, int, int], RolloutOutcome] = {}
        for key, row in raw.items():
            # An 'E' row is a request/grader fault (for example the client dropping a
            # generation at request_timeout_s), not a graded answer. Re-run it on resume
            # instead of replaying the fault into scoring forever.
            if str(row["code"]) == ERROR:
                continue
            out[key] = RolloutOutcome(
                model_id=row["model_id"],
                task_idx=int(row["task_idx"]),
                sample_idx=int(row["sample_idx"]),
                task_id=row["task_id"],
                code=row["code"],
                reward=float(row["reward"]),
                completion_tokens=int(row["completion_tokens"]),
                latency_s=float(row["latency_s"]),
                gpu_id=int(row["gpu_id"]),
                cap_hit=bool(row["cap_hit"]),
                rule=str(row["rule"]),
            )
        return out

    def run_round(
        self,
        *,
        round_id: str,
        intake_dir: Path,
        entropy: str | None = None,
        now_ts: float | None = None,
        head_version_id: str | None = None,
    ) -> dict[str, Any]:
        """Run (or resume) one synchronous round and emit its machine-readable JSON report."""
        t_round_start = time.monotonic()
        active_head = head_version_id or self._current_head_version()

        # Phase 1: Intake
        t_intake0 = time.monotonic()
        intake: IntakeResult = scan_intake_dir(
            intake_dir,
            max_candidates=self.config.max_candidates,
        )
        intake_s = time.monotonic() - t_intake0

        # Use first candidate's irt.json if present for draw_for_job compatibility.
        irt_path = next((c.irt_path for c in intake.accepted if c.irt_path is not None), None)

        # Phase 1b: Draw (reuse existing draw on resume if round already exists in SQLite)
        existing_round = self.state.get_round(round_id)
        if existing_round and existing_round.get("draw_json"):
            saved_draw = json.loads(existing_round["draw_json"])
            tasks = tuple(self.catalog.get_task(tid) for tid in saved_draw["task_ids"])
            draw = RoundDraw(
                round_id=round_id,
                head_version_id=saved_draw["head_version_id"],
                entropy=saved_draw["entropy"],
                round_seed=saved_draw["round_seed"],
                snapshot_id=saved_draw["snapshot_id"],
                tasks=tasks,
                samples_per_task=int(saved_draw["samples_per_task"]),
                composition=saved_draw.get("composition"),
            )
            active_head = draw.head_version_id
        else:
            draw = build_round_draw(
                round_id=round_id,
                head_version_id=active_head,
                catalog=self.catalog,
                n_tasks=self.config.n_tasks,
                samples_per_task=self.config.samples_per_task,
                entropy=entropy,
                irt_path=irt_path,
                regression_easy_frac=self.config.regression_easy_frac,
            )

        self.state.upsert_round(
            round_id=round_id,
            head_version_id=active_head,
            round_seed=draw.round_seed,
            entropy=draw.entropy,
            layout=self.config.layout,
            status="training",
            config=self.config.to_dict(),
            draw=draw.to_dict(),
        )
        self.state.save_candidates(round_id, intake.accepted)

        self._activate_head_for_training(active_head)

        # Phase 2: Parallel Training (resume skips candidates already marked trained with existing adapter)
        t_train0 = time.monotonic()
        saved_cands = {r["model_id"]: r for r in self.state.get_candidates(round_id)}
        to_train: list[Candidate] = []
        train_results: list[TrainJobResult] = []
        for cand in intake.accepted:
            prev = saved_cands.get(cand.model_id)
            if (
                prev
                and prev.get("status") == "trained"
                and prev.get("adapter_path")
                and Path(prev["adapter_path"]).is_dir()
            ):
                train_results.append(
                    TrainJobResult(
                        model_id=cand.model_id,
                        hotkey=cand.hotkey,
                        gpu_id=int(prev.get("gpu_id") or 0),
                        ok=True,
                        adapter_path=Path(prev["adapter_path"]),
                        adapter_hash="",
                        wall_s=float(prev.get("train_wall_s") or 0.0),
                        reused_prebuilt=True,
                    )
                )
            elif prev and prev.get("status") == "train_timeout":
                # A candidate that hit the hard training timeout stays out of this round on resume.
                train_results.append(
                    TrainJobResult(
                        model_id=cand.model_id,
                        hotkey=cand.hotkey,
                        gpu_id=int(prev.get("gpu_id") or 0),
                        ok=False,
                        adapter_path=None,
                        adapter_hash="",
                        wall_s=float(prev.get("train_wall_s") or 0.0),
                        error="train timed out",
                    )
                )
            else:
                to_train.append(cand)

        if to_train:
            # Warm vLLM servers from the previous round hold ~240 GiB per GPU and make
            # training OOM. Release them before training; eval starts fresh servers
            # (pipelined prewarm overlaps startup with training).
            stop = getattr(self.pool, "_stop_server", None)
            handles = getattr(self.pool, "_handles", None)
            if callable(stop) and isinstance(handles, dict) and handles:
                released = sorted(handles)
                for gpu_id in released:
                    try:
                        stop(gpu_id)
                    except Exception:  # noqa: BLE001
                        pass
                print(json.dumps({"event": "released_warm_servers_for_training", "round": round_id, "gpus": released}), flush=True)
                time.sleep(3)
            adapters_root = self.config.work_dir / "rounds" / round_id / "adapters"
            # Pipeline vLLM server startup with training: start vLLM immediately on
            # idle GPUs and on each training GPU as soon as its LoRA finishes.
            prewarm_fn = getattr(self.pool, "prewarm_gpu_async", None)
            can_pipeline = (
                self.config.pipeline_vllm_start
                and callable(prewarm_fn)
                and not self.config.skip_train
            )
            max_loras_est = max(1, len(intake.accepted))
            if can_pipeline:
                busy_gpus = set(range(min(len(to_train), self.config.n_gpus)))
                for idle_gpu in range(self.config.n_gpus):
                    if idle_gpu not in busy_gpus:
                        prewarm_fn(
                            gpu_id=idle_gpu,
                            head_version_id=active_head,
                            base_model_dir=self._base_dir_for_head(active_head),
                            max_loras=max_loras_est,
                        )

            def _on_train_gpu_done(gpu_id: int, _res: TrainJobResult) -> None:
                if can_pipeline:
                    prewarm_fn(
                        gpu_id=gpu_id,
                        head_version_id=active_head,
                        base_model_dir=self._base_dir_for_head(active_head),
                        max_loras=max_loras_est,
                    )

            fresh_results = train_candidates_parallel(
                candidates=to_train,
                round_id=round_id,
                round_seed=draw.round_seed,
                adapters_root=adapters_root,
                config=self.config,
                backend=self.trainer,
                on_gpu_done=_on_train_gpu_done if can_pipeline else None,
            )
            for res in fresh_results:
                self.state.update_candidate_train(
                    round_id,
                    res.model_id,
                    status=("trained" if res.ok else "train_timeout" if "timed out" in (res.error or "") else "train_failed"),
                    adapter_path=str(res.adapter_path) if res.adapter_path else None,
                    train_wall_s=res.wall_s,
                    gpu_id=res.gpu_id,
                    error=res.error or None,
                )
            train_results.extend(fresh_results)
        train_s = time.monotonic() - t_train0

        trained_by_id = {r.model_id: r for r in train_results if r.ok and r.adapter_path is not None}
        active_candidates = [c for c in intake.accepted if c.model_id in trained_by_id]
        model_adapters = {c.model_id: trained_by_id[c.model_id].adapter_path for c in active_candidates}
        # type narrowing
        model_adapters_clean: dict[str, Path] = {k: v for k, v in model_adapters.items() if v is not None}
        all_models = [NULL_MODEL, *(c.model_id for c in active_candidates)]

        # Phase 3: Serve / Warm LoRA Hot-Swap & Paired Evaluation
        self.state.set_round_status(round_id, "evaluating")
        resumed_outcomes = self._load_resumed_outcomes(round_id)
        history_lengths = self.state.load_task_length_history(exclude_round_id=round_id)
        plan = build_schedule_plan(
            config=self.config,
            draw=draw,
            model_adapters=model_adapters_clean,
            already_done=resumed_outcomes,
            history_lengths=history_lengths,
        )

        serve_timings = self.pool.ensure_ready(
            head_version_id=active_head,
            base_model_dir=self._base_dir_for_head(active_head),
            gpu_loras=plan.gpu_loras,
            max_loras_per_gpu=plan.max_loras_per_gpu,
        )

        scheduler = EvalScheduler(
            config=self.config,
            pool=self.pool,
            grader=self.grader,
            state=self.state,
        )
        eval_res: EvalRunResult = scheduler.run(
            round_id=round_id,
            draw=draw,
            plan=plan,
            all_models=all_models,
            resumed_outcomes=resumed_outcomes,
        )

        # Phase 4: Scoring, Decay, Weights, Promotion
        self.state.set_round_status(round_id, "scoring")
        m_paired = eval_res.completed_paired_tasks
        k = draw.samples_per_task

        king_codes = [
            [eval_res.outcomes[(NULL_MODEL, j, s)].code for s in range(k)]
            for j in range(m_paired)
        ]
        cand_metas = [
            CandidateMeta(
                model_id=c.model_id,
                hotkey=c.hotkey,
                uid=c.uid,
                commit_time=c.commit_time,
            )
            for c in active_candidates
        ]
        cand_codes = {
            c.model_id: [
                [eval_res.outcomes[(c.model_id, j, s)].code for s in range(k)]
                for j in range(m_paired)
            ]
            for c in active_candidates
        }

        score_res: RoundScoreResult = score_round(
            king_codes=king_codes,
            candidate_metas=cand_metas,
            candidate_codes=cand_codes,
            config=self.config.scoring,
        )

        # Variance diagnostics for the winner (or first candidate if no winner).
        variance_diag: dict[str, Any] = {}
        if score_res.winner is not None and score_res.winner.model_id in cand_codes:
            variance_diag = analyze_variance(king_codes, cand_codes[score_res.winner.model_id])

        # Promotion if the best challenger has delta > 0
        t_promo0 = time.monotonic()
        promotion: PromotionRecord | None = None
        new_head_id: str | None = None
        if score_res.promoted and score_res.winner is not None:
            w = score_res.winner
            tr = trained_by_id[w.model_id]
            assert tr.adapter_path is not None
            if self.config.promotion_mode == "live_fold":
                from .promotion import fold_winner_live

                parent_manifest_path = self.config.work_dir / "heads" / f"{active_head}.json"
                promotion = fold_winner_live(
                    round_id=round_id,
                    config=self.config,
                    parent_head_version_id=active_head,
                    parent_manifest=json.loads(parent_manifest_path.read_text(encoding="utf-8")),
                    winner_hotkey=w.hotkey,
                    winner_uid=w.uid,
                    winner_model_id=w.model_id,
                    adapter_path=tr.adapter_path,
                    credit=w.credit,
                    delta=w.delta,
                    se=w.se,
                )
                new_head_id = promotion.new_head_version_id
                child = json.loads((self.config.work_dir / "heads" / f"{new_head_id}.json").read_text(encoding="utf-8"))
                self.state.ensure_head(
                    head_version_id=new_head_id,
                    parent_head_version_id=active_head,
                    base_hash=child["head"]["base_hash"],
                    fp32_master_digest=child["head"]["base_fp32_master_digest"],
                    adapter_path=promotion.adapter_path,
                    round_id=round_id,
                    metadata=promotion.to_dict(),
                )
            else:
                promotion = promote_winner(
                    round_id=round_id,
                    config=self.config,
                    parent_head_version_id=active_head,
                    winner_hotkey=w.hotkey,
                    winner_uid=w.uid,
                    winner_model_id=w.model_id,
                    adapter_path=tr.adapter_path,
                    adapter_hash=tr.adapter_hash,
                    credit=w.credit,
                    delta=w.delta,
                    se=w.se,
                )
                new_head_id = promotion.new_head_version_id
                # In shadow plan_only mode, keep the base weights unchanged unless folded.
                self.state.ensure_head(
                    head_version_id=new_head_id,
                    parent_head_version_id=active_head,
                    base_hash=self.config.base_hash,
                    fp32_master_digest=self.config.fp32_master_digest,
                    adapter_path=promotion.adapter_path,
                    round_id=round_id,
                    metadata=promotion.to_dict(),
                )
        promotion_s = time.monotonic() - t_promo0

        finished_ts = time.time() if now_ts is None else now_ts
        # Multi-earner ledger: every challenger with c_i > 0 earns its c_i credit.
        for ms in score_res.models:
            if ms.credit > 0.0:
                is_crowned = (
                    score_res.promoted
                    and score_res.winner is not None
                    and ms.model_id == score_res.winner.model_id
                )
                self.state.record_credit_share(
                    round_id=round_id,
                    hotkey=ms.hotkey,
                    uid=ms.uid,
                    credit=ms.credit,
                    awarded_at=finished_ts,
                    promoted=is_crowned,
                    new_head_version_id=new_head_id if is_crowned else None,
                )

        all_credits = self.state.load_credits()
        weights_res: WeightsResult = compute_decayed_weights(
            all_credits,
            now_ts=finished_ts,
            half_life_hours=self.config.scoring.half_life_hours,
            drought_half_lives=self.config.scoring.drought_half_lives,
            burn_credit_floor=self.config.scoring.burn_credit_floor,
            burn_uid=self.config.scoring.burn_uid,
        )

        total_s = time.monotonic() - t_round_start
        n_models = len(all_models)
        samples_per_model = m_paired * k
        samples_per_model_per_hour = (samples_per_model / total_s) * 3600.0 if total_s > 0 else 0.0
        target_m = self.config.target_paired_tasks
        below_target_m = m_paired < target_m
        paired_tasks_per_model = {m: m_paired for m in all_models}
        paired_tasks_warning = (
            f"paired tasks M={m_paired} is below target_paired_tasks={target_m} "
            f"(backtest critical noise threshold: SE <= ~1.10pp at M=2000)"
            if below_target_m
            else ""
        )

        scoring_dict = score_res.to_dict()
        scoring_dict["target_paired_tasks"] = target_m
        scoring_dict["below_target_paired_tasks"] = below_target_m
        scoring_dict["paired_tasks_warning"] = paired_tasks_warning

        report: dict[str, Any] = {
            "round_id": round_id,
            "head_version_id": active_head,
            "base_model_dir": str(self._base_dir_for_head(active_head)),
            "round_seed": draw.round_seed,
            "entropy": draw.entropy,
            "snapshot_id": draw.snapshot_id,
            "layout": self.config.layout,
            "queue_order": self.config.queue_order,
            "grader_version": self.grader.version,
            "finished_at": finished_ts,
            "intake": intake.to_dict(),
            "training": {
                "wall_s": train_s,
                "jobs": [r.to_dict() for r in train_results],
            },
            "scoring": scoring_dict,
            "variance_analysis": variance_diag,
            "promotion": promotion.to_dict() if promotion is not None else None,
            "weights": weights_res.to_dict(),
            "burn": {
                "triggered": weights_res.is_burn_fallback,
                "reason": weights_res.burn_reason,
                "burn_uid": weights_res.burn_uid,
                "drought_half_lives": weights_res.drought_half_lives,
                "burn_credit_floor": weights_res.burn_credit_floor,
                "total_decayed_score": weights_res.total_decayed_score,
                "active_credits_count": weights_res.active_credits_count,
                "expired_credits_count": weights_res.expired_credits_count,
            },
            "timings": {
                "intake_s": intake_s,
                "train_s": train_s,
                "stage_s": serve_timings.get("stage_s", 0.0),
                "server_start_s": serve_timings.get("server_start_s", 0.0),
                "lora_load_s": serve_timings.get("lora_load_s", 0.0),
                "eval_s": eval_res.eval_wall_s,
                "grade_cpu_s": eval_res.grade_cpu_s,
                "tail_s": eval_res.tail_s,
                "promotion_s": promotion_s,
                "total_s": total_s,
            },
            "serving": {
                "warm_reused_gpus": serve_timings.get("warm_reused_gpus", 0.0),
                "cold_started_gpus": serve_timings.get("cold_started_gpus", 0.0),
                "max_loras_per_gpu": plan.max_loras_per_gpu,
                "effective_concurrency_per_gpu": eval_res.effective_concurrency_per_gpu,
            },
            "throughput": {
                "n_models": n_models,
                "n_gpus": self.config.n_gpus,
                "paired_tasks": m_paired,
                "paired_tasks_per_model": paired_tasks_per_model,
                "target_paired_tasks": target_m,
                "below_target_paired_tasks": below_target_m,
                "paired_tasks_warning": paired_tasks_warning,
                "samples_per_task": k,
                "samples_per_model": samples_per_model,
                "total_rollouts_executed": eval_res.total_rollouts_executed,
                "resumed_rollouts": eval_res.resumed_rollouts,
                "total_completion_tokens": eval_res.total_completion_tokens,
                "tok_per_s_total": eval_res.tok_per_s_total,
                "tok_per_s_per_gpu": eval_res.tok_per_s_per_gpu,
                "samples_per_model_per_hour": samples_per_model_per_hour,
                "budget_hit": eval_res.budget_hit,
                "per_gpu_wall_s": {str(g): v for g, v in sorted(eval_res.per_gpu_wall_s.items())},
                "per_gpu_rollouts": {str(g): v for g, v in sorted(eval_res.per_gpu_rollouts.items())},
                "per_gpu_tokens": {str(g): v for g, v in sorted(eval_res.per_gpu_tokens.items())},
            },
            "kv_metrics": eval_res.kv_metrics,
        }

        round_dir = self.config.work_dir / "rounds" / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        report_path = round_dir / f"round_{round_id}_report.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

        # Also dump compact rollouts JSONL for offline variance/SE analysis.
        rollouts_path = round_dir / "rollouts.jsonl"
        with rollouts_path.open("w", encoding="utf-8") as fh:
            for key in sorted(eval_res.outcomes.keys()):
                o = eval_res.outcomes[key]
                fh.write(
                    json.dumps(
                        {
                            "model_id": o.model_id,
                            "task_idx": o.task_idx,
                            "sample_idx": o.sample_idx,
                            "task_id": o.task_id,
                            "code": o.code,
                            "reward": o.reward,
                            "completion_tokens": o.completion_tokens,
                            "latency_s": o.latency_s,
                            "gpu_id": o.gpu_id,
                            "cap_hit": o.cap_hit,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

        self.state.set_round_status(round_id, "completed", finished_at=finished_ts, report=report)
        return report

    def run_loop(
        self,
        *,
        round_specs: Sequence[tuple[str, Path, str | None]],
    ) -> list[dict[str, Any]]:
        """Run multiple sequential rounds keeping vLLM servers warm between rounds."""
        reports: list[dict[str, Any]] = []
        for round_id, intake_dir, entropy in round_specs:
            reports.append(
                self.run_round(
                    round_id=round_id,
                    intake_dir=intake_dir,
                    entropy=entropy,
                )
            )
        return reports
