"""Benchmark harness for A/B optimization of the shadow synchronous eval server.

Sweeps configurable combinations of:
- Layout A (``static_per_gpu``) vs Layout B (``shared_multilora``) vs Hybrid (``hybrid``)
- Client concurrency per GPU (e.g. 384 vs 512 vs 640 vs adaptive)
- ``k`` rollouts per task vs unique tasks ``M`` (under fixed rollout budget ``M * k``)
- Queue ordering (``task_major`` vs ``model_major`` vs ``interleaved``)
- Warm LoRA hot-swap vs cold server restart

Writes one JSON metrics file per benchmark case (``bench_<case_name>.json``)
plus an aggregate comparison file (``bench_summary.json``).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .config import (
    LAYOUT_HYBRID,
    LAYOUT_SHARED,
    LAYOUT_STATIC,
    QUEUE_TASK_MAJOR,
    SyncConfig,
)
from .draw import TaskCatalog
from .grading import GraderBackend
from .server import SyncEvalServer
from .trainer import TrainBackend
from .vllm_pool import ServerPoolProtocol


@dataclass(frozen=True)
class BenchCase:
    """One A/B benchmark configuration."""

    name: str
    layout: str = LAYOUT_SHARED
    hybrid_groups: int = 2
    queue_order: str = QUEUE_TASK_MAJOR
    client_concurrency_per_gpu: int = 512
    adaptive_concurrency: bool = False
    n_tasks: int = 1000
    samples_per_task: int = 1
    eval_budget_s: float | None = None
    keep_warm_between_rounds: bool = True
    n_rounds: int = 1

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def default_ab_matrix(*, n_tasks: int = 1000, eval_budget_s: float | None = None) -> list[BenchCase]:
    """Standard A/B sweep covering the primary SN120 throughput & variance hypotheses."""
    half_tasks = max(2, n_tasks // 2)
    return [
        BenchCase(
            name="layoutA_static_c384_k1",
            layout=LAYOUT_STATIC,
            client_concurrency_per_gpu=384,
            n_tasks=n_tasks,
            samples_per_task=1,
            eval_budget_s=eval_budget_s,
        ),
        BenchCase(
            name="layoutB_shared_c384_k1",
            layout=LAYOUT_SHARED,
            client_concurrency_per_gpu=384,
            n_tasks=n_tasks,
            samples_per_task=1,
            eval_budget_s=eval_budget_s,
        ),
        BenchCase(
            name="layoutB_shared_c512_k1",
            layout=LAYOUT_SHARED,
            client_concurrency_per_gpu=512,
            n_tasks=n_tasks,
            samples_per_task=1,
            eval_budget_s=eval_budget_s,
        ),
        BenchCase(
            name="layoutB_shared_adaptive_k1",
            layout=LAYOUT_SHARED,
            client_concurrency_per_gpu=512,
            adaptive_concurrency=True,
            n_tasks=n_tasks,
            samples_per_task=1,
            eval_budget_s=eval_budget_s,
        ),
        BenchCase(
            name="layoutHybrid_g2_c512_k1",
            layout=LAYOUT_HYBRID,
            hybrid_groups=2,
            client_concurrency_per_gpu=512,
            n_tasks=n_tasks,
            samples_per_task=1,
            eval_budget_s=eval_budget_s,
        ),
        BenchCase(
            name="layoutB_shared_c512_k2_halfM",
            layout=LAYOUT_SHARED,
            client_concurrency_per_gpu=512,
            n_tasks=half_tasks,
            samples_per_task=2,
            eval_budget_s=eval_budget_s,
        ),
    ]


def _extract_case_summary(case: BenchCase, reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    last = reports[-1]
    total_eval_s = sum(r["timings"]["eval_s"] for r in reports)
    total_tail_s = sum(r["timings"]["tail_s"] for r in reports)
    total_wall_s = sum(r["timings"]["total_s"] for r in reports)
    total_start_s = sum(r["timings"]["server_start_s"] for r in reports)
    total_tokens = sum(r["throughput"]["total_completion_tokens"] for r in reports)
    avg_tok_per_s_gpu = sum(r["throughput"]["tok_per_s_per_gpu"] for r in reports) / len(reports)
    avg_samples_hr = sum(r["throughput"]["samples_per_model_per_hour"] for r in reports) / len(reports)

    winner = last["scoring"].get("winner")
    winner_se = winner.get("se") if isinstance(winner, dict) else None
    winner_corr = winner.get("paired_corr_r") if isinstance(winner, dict) else None
    kv_agg = last.get("kv_metrics", {}).get("aggregate", {})

    return {
        "case": case.to_dict(),
        "n_rounds": len(reports),
        "total_wall_s": total_wall_s,
        "total_server_start_s": total_start_s,
        "total_eval_s": total_eval_s,
        "total_tail_s": total_tail_s,
        "tail_fraction": (total_tail_s / total_eval_s) if total_eval_s > 0 else 0.0,
        "total_completion_tokens": total_tokens,
        "avg_tok_per_s_per_gpu": avg_tok_per_s_gpu,
        "avg_samples_per_model_per_hour": avg_samples_hr,
        "paired_tasks_last_round": last["throughput"]["paired_tasks"],
        "samples_per_task": case.samples_per_task,
        "winner_se": winner_se,
        "winner_paired_corr_r": winner_corr,
        "kv_cache_peak": kv_agg.get("kv_cache_peak", 0.0),
        "kv_cache_mean": kv_agg.get("kv_cache_mean", 0.0),
        "waiting_peak": kv_agg.get("waiting_peak", 0.0),
        "preemptions_total_delta": kv_agg.get("preemptions_total_delta", 0.0),
        "warm_reused_gpus_last_round": last["serving"].get("warm_reused_gpus", 0.0),
    }


def _pool_compat_key(cfg: SyncConfig) -> tuple[Any, ...]:
    """Server-level parameters that require a cold restart if changed between benchmark cases."""
    return (
        cfg.n_gpus,
        cfg.base_hash,
        cfg.vllm.max_num_seqs,
        cfg.vllm.max_num_batched_tokens,
        cfg.vllm.gpu_memory_utilization,
        cfg.vllm.enable_chunked_prefill,
        cfg.vllm.allow_runtime_lora_updating,
    )


def run_benchmark_suite(
    *,
    base_config: SyncConfig,
    intake_dir: Path,
    out_dir: Path,
    cases: Sequence[BenchCase],
    catalog: TaskCatalog,
    trainer: TrainBackend,
    pool_factory: Callable[[SyncConfig], ServerPoolProtocol],
    grader: GraderBackend,
) -> dict[str, Any]:
    """Run all benchmark cases and write a JSON metrics file per run + summary.

    Reuses the warm ``VllmPool`` across consecutive benchmark cases whenever
    ``keep_warm_between_rounds=True`` and server-level vLLM flags are compatible,
    eliminating unnecessary 135s cold restarts between cases.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    # Use a single high-water max_num_seqs across warm cases so Layout A / B / c384 / c512
    # can share the exact same warm vLLM pool without cold restarts.
    shared_max_seqs = max(
        [base_config.vllm.max_num_seqs, *(c.client_concurrency_per_gpu for c in cases)],
        default=base_config.vllm.max_num_seqs,
    )

    active_pool: ServerPoolProtocol | None = None
    active_key: tuple[Any, ...] | None = None

    try:
        for case in cases:
            case_work = out_dir / f"work_{case.name}"
            vllm_cfg = dataclasses.replace(
                base_config.vllm,
                keep_warm_between_rounds=case.keep_warm_between_rounds,
                max_num_seqs=shared_max_seqs if case.keep_warm_between_rounds else max(
                    base_config.vllm.max_num_seqs, case.client_concurrency_per_gpu
                ),
            )
            cfg = dataclasses.replace(
                base_config,
                work_dir=case_work,
                layout=case.layout,
                hybrid_groups=case.hybrid_groups,
                queue_order=case.queue_order,
                client_concurrency_per_gpu=case.client_concurrency_per_gpu,
                adaptive_concurrency=case.adaptive_concurrency,
                n_tasks=case.n_tasks,
                samples_per_task=case.samples_per_task,
                eval_budget_s=case.eval_budget_s,
                vllm=vllm_cfg,
            )

            compat_key = _pool_compat_key(cfg)
            if (
                active_pool is None
                or not case.keep_warm_between_rounds
                or compat_key != active_key
            ):
                if active_pool is not None:
                    active_pool.shutdown()
                active_pool = pool_factory(cfg)
                active_key = compat_key

            server = SyncEvalServer(
                config=cfg,
                catalog=catalog,
                trainer=trainer,
                pool=active_pool,
                grader=grader,
            )
            try:
                specs = [
                    (f"{case.name}_r{r_idx}", intake_dir, f"bench:{case.name}:r{r_idx}")
                    for r_idx in range(case.n_rounds)
                ]
                reports = server.run_loop(round_specs=specs)
            finally:
                # Keep active_pool alive for warm reuse by subsequent compatible cases.
                server.close(shutdown_pool=False)

            summary = _extract_case_summary(case, reports)
            summaries.append(summary)

            case_file = out_dir / f"bench_{case.name}.json"
            case_file.write_text(
                json.dumps({"summary": summary, "rounds": reports}, indent=2, sort_keys=True),
                encoding="utf-8",
            )
    finally:
        if active_pool is not None:
            active_pool.shutdown()

    aggregate = {
        "n_cases": len(summaries),
        "cases": summaries,
        "best_by_samples_per_hour": (
            max(summaries, key=lambda s: s["avg_samples_per_model_per_hour"])["case"]["name"]
            if summaries
            else None
        ),
        "lowest_tail_fraction": (
            min(summaries, key=lambda s: s["tail_fraction"])["case"]["name"]
            if summaries
            else None
        ),
    }
    summary_path = out_dir / "bench_summary.json"
    summary_path.write_text(json.dumps(aggregate, indent=2, sort_keys=True), encoding="utf-8")
    return aggregate
