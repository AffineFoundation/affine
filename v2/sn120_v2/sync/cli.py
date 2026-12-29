"""CLI entrypoint for the shadow synchronous parallel eval server.

Usage:
    python -m sn120_v2.sync run-round --work-dir ... --intake-dir ... --round-id r001
    python -m sn120_v2.sync run-loop  --work-dir ... --intake-dirs d1 d2 --prefix shadow
    python -m sn120_v2.sync bench     --work-dir ... --intake-dir ... --out-dir ...
    python -m sn120_v2.sync status    --work-dir ...
    python -m sn120_v2.sync score     --rollouts ... --candidates ...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from ..types import NULL_MODEL
from .analysis import analyze_rollouts_file
from .bench import BenchCase, default_ab_matrix, run_benchmark_suite
from .config import (
    DEFAULT_BASE_HASH,
    DEFAULT_CACHE_ROOT,
    DEFAULT_CODE_V2_PATH,
    DEFAULT_FP32_MASTER_DIGEST,
    DEFAULT_KING_HEAD_VERSION,
    DEFAULT_LIQUID_SHARED,
    DEFAULT_RESERVE_DIR,
    DEFAULT_STAGE_DIR,
    DEFAULT_VLLM_PYTHON,
    LAYOUT_SHARED,
    QUEUE_LONGEST_FIRST,
    ScoringConfig,
    SyncConfig,
    VALID_LAYOUTS,
    VALID_QUEUE_ORDERS,
    VllmServeConfig,
)
from .draw import JsonlCatalog, LiveCatalogAdapter, SyntheticCatalog, TaskCatalog
from .grading import FakeGraderBackend, GraderBackend, MathGraderBackend, ProcessPoolGrader
from .scoring import CandidateMeta, analyze_variance, compute_decayed_weights, score_round
from .server import SyncEvalServer
from .state import SyncStateStore
from .trainer import FakeTrainBackend, LiquidTrainBackend, TrainBackend
from .vllm_pool import FakeVllmPool, ServerPoolProtocol, VllmPool


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--work-dir", type=Path, required=True, help="Shadow state & output directory")
    p.add_argument("--cache-root", type=Path, default=Path(DEFAULT_CACHE_ROOT))
    p.add_argument("--liquid-shared-dir", type=Path, default=Path(DEFAULT_LIQUID_SHARED))
    p.add_argument("--reserve-dir", type=Path, default=Path(DEFAULT_RESERVE_DIR))
    p.add_argument("--king-head", default=DEFAULT_KING_HEAD_VERSION)
    p.add_argument("--base-hash", default=DEFAULT_BASE_HASH)
    p.add_argument("--fp32-master-digest", default=DEFAULT_FP32_MASTER_DIGEST)
    p.add_argument("--n-gpus", type=int, default=8)
    p.add_argument("--max-candidates", type=int, default=7)
    p.add_argument("--n-tasks", type=int, default=1200)
    p.add_argument("--target-paired-tasks", type=int, default=2000, help="Critical paired-task threshold (flags report if M < target)")
    p.add_argument("--samples-per-task", type=int, default=1)
    p.add_argument("--regression-easy-frac", type=float, default=0.05, help="Fraction of draw reserved for retired-easy ('high') regression tasks (default 0.05)")
    p.add_argument("--eval-budget-s", type=float, default=None, help="Optional wall-clock eval budget in seconds")
    p.add_argument("--layout", choices=VALID_LAYOUTS, default=LAYOUT_SHARED)
    p.add_argument("--hybrid-groups", type=int, default=2)
    p.add_argument("--queue-order", choices=VALID_QUEUE_ORDERS, default=QUEUE_LONGEST_FIRST)
    p.add_argument("--no-task-affinity", action="store_true", help="Disable per-task GPU affinity bundling on shared queues")
    p.add_argument("--no-pipeline-vllm-start", action="store_true", help="Disable pipelining vLLM startup with training")
    p.add_argument("--grade-workers", type=int, default=8, help="Process-pool grading workers (1 = main-thread only)")
    p.add_argument("--concurrency", type=int, default=512, help="Client concurrency per GPU")
    p.add_argument("--adaptive-concurrency", action="store_true")
    p.add_argument("--max-concurrency", type=int, default=768)
    p.add_argument("--max-num-seqs", type=int, default=512, help="vLLM --max-num-seqs")
    p.add_argument("--max-num-batched-tokens", type=int, default=None, help="Optional vLLM --max-num-batched-tokens")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--no-chunked-prefill", action="store_true")
    p.add_argument("--first-port", type=int, default=8300, help="Shadow base port (non-overlapping with live 8100+gpu)")
    p.add_argument("--stage-dir", default=DEFAULT_STAGE_DIR)
    p.add_argument("--vllm-python", default=DEFAULT_VLLM_PYTHON)
    p.add_argument("--code-v2-path", type=Path, default=Path(DEFAULT_CODE_V2_PATH), help="Path to /root/liq/code/v2")
    p.add_argument("--cold-restart", action="store_true", help="Disable warm vLLM reuse between rounds")
    p.add_argument("--no-runtime-lora-updating", action="store_true", help="Disable /v1/load_lora_adapter and always restart with --lora-modules")
    p.add_argument("--skip-train", action="store_true", help="Reuse prebuilt adapters from job dirs if present")
    p.add_argument("--promotion-mode", choices=("plan_only", "fold", "live_fold"), default="plan_only")
    p.add_argument("--publish-mode", choices=("dry-run", "live"), default="dry-run",
                   help="dry-run never touches production R2; live lets the validator publisher publish new heads")
    p.add_argument("--z", type=float, default=2.0)
    p.add_argument("--p", type=float, default=1.5)
    p.add_argument("--half-life-hours", type=float, default=6.0)
    p.add_argument("--drought-half-lives", type=float, default=5.0, help="Ignore credit events older than L half-lives (e.g. 4-6)")
    p.add_argument("--burn-credit-floor", type=float, default=1e-9, help="Burn 100%% to UID 0 when total decayed credit <= floor")
    p.add_argument("--tasks-jsonl", type=Path, default=None, help="Optional JSONL task file instead of LiveCatalog")
    p.add_argument("--fake", action="store_true", help="Run with CPU-only fake trainer/vLLM/grader for dry-run testing")


def _build_config(args: argparse.Namespace) -> SyncConfig:
    vllm_cfg = VllmServeConfig(
        python_bin=args.vllm_python,
        stage_dir=args.stage_dir,
        first_port=args.first_port,
        max_num_seqs=max(args.max_num_seqs, args.concurrency),
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_chunked_prefill=not args.no_chunked_prefill,
        keep_warm_between_rounds=not args.cold_restart,
        allow_runtime_lora_updating=not args.no_runtime_lora_updating,
    )
    scoring_cfg = ScoringConfig(
        z=args.z,
        p=args.p,
        half_life_hours=args.half_life_hours,
        drought_half_lives=args.drought_half_lives,
        burn_credit_floor=args.burn_credit_floor,
    )
    return SyncConfig(
        work_dir=args.work_dir,
        cache_root=args.cache_root,
        liquid_shared_dir=args.liquid_shared_dir,
        reserve_dir=args.reserve_dir,
        code_v2_path=args.code_v2_path,
        king_head_version=args.king_head,
        base_hash=args.base_hash,
        fp32_master_digest=args.fp32_master_digest,
        n_gpus=args.n_gpus,
        max_candidates=args.max_candidates,
        n_tasks=args.n_tasks,
        target_paired_tasks=args.target_paired_tasks,
        samples_per_task=args.samples_per_task,
        regression_easy_frac=getattr(args, "regression_easy_frac", 0.05),
        eval_budget_s=args.eval_budget_s,
        layout=args.layout,
        hybrid_groups=args.hybrid_groups,
        queue_order=args.queue_order,
        task_affinity_dispatch=not args.no_task_affinity,
        pipeline_vllm_start=not args.no_pipeline_vllm_start,
        grade_workers=args.grade_workers,
        client_concurrency_per_gpu=args.concurrency,
        adaptive_concurrency=args.adaptive_concurrency,
        max_concurrency_per_gpu=max(args.max_concurrency, args.concurrency),
        promotion_mode=args.promotion_mode,
        publish_mode=args.publish_mode,
        skip_train=args.skip_train,
        scoring=scoring_cfg,
        vllm=vllm_cfg,
    )


def _build_backends(
    args: argparse.Namespace,
    cfg: SyncConfig,
) -> tuple[TaskCatalog, TrainBackend, ServerPoolProtocol, GraderBackend]:
    if args.fake:
        catalog: TaskCatalog = (
            JsonlCatalog(args.tasks_jsonl)
            if args.tasks_jsonl is not None
            else SyntheticCatalog(n_tasks=max(cfg.n_tasks * 2, 200))
        )
        trainer: TrainBackend = FakeTrainBackend()
        pool: ServerPoolProtocol = FakeVllmPool(
            n_gpus=cfg.n_gpus,
            keep_warm=cfg.vllm.keep_warm_between_rounds,
        )
        grader: GraderBackend = FakeGraderBackend()
        return catalog, trainer, pool, grader

    catalog = (
        JsonlCatalog(args.tasks_jsonl)
        if args.tasks_jsonl is not None
        else LiveCatalogAdapter(reserve_dir=cfg.reserve_dir)
    )
    trainer = LiquidTrainBackend(python_bin=args.vllm_python, code_v2_path=args.code_v2_path)
    pool = VllmPool(cfg.vllm, cfg.work_dir / "vllm_logs")
    if cfg.grade_workers > 1:
        grader = ProcessPoolGrader(max_workers=cfg.grade_workers, swe_refs_path=cfg.swe_grade_refs_path)
    else:
        grader = MathGraderBackend(require_main_thread=True, swe_refs_path=cfg.swe_grade_refs_path)
    return catalog, trainer, pool, grader


def _cmd_run_round(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    catalog, trainer, pool, grader = _build_backends(args, cfg)
    server = SyncEvalServer(config=cfg, catalog=catalog, trainer=trainer, pool=pool, grader=grader)
    try:
        report = server.run_round(
            round_id=args.round_id,
            intake_dir=args.intake_dir,
            entropy=args.entropy,
        )
    finally:
        server.close(shutdown_pool=True)
        if hasattr(grader, "close"):
            grader.close()  # type: ignore[attr-defined]
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_run_loop(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    catalog, trainer, pool, grader = _build_backends(args, cfg)
    server = SyncEvalServer(config=cfg, catalog=catalog, trainer=trainer, pool=pool, grader=grader)
    try:
        specs = [
            (f"{args.prefix}_{idx:04d}", d, f"{args.prefix}:entropy:{idx:04d}")
            for idx, d in enumerate(args.intake_dirs)
        ]
        reports = server.run_loop(round_specs=specs)
    finally:
        server.close(shutdown_pool=True)
    summary = [
        {
            "round_id": r["round_id"],
            "winner": r["scoring"]["winner"]["hotkey"] if r["scoring"]["winner"] else None,
            "credit": r["scoring"]["credit"],
            "promoted": r["scoring"]["promoted"],
            "eval_s": r["timings"]["eval_s"],
            "server_start_s": r["timings"]["server_start_s"],
            "tok_per_s_per_gpu": r["throughput"]["tok_per_s_per_gpu"],
        }
        for r in reports
    ]
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    cfg = _build_config(args)
    if args.fake:
        catalog: TaskCatalog = SyntheticCatalog(n_tasks=max(cfg.n_tasks * 2, 200))
        trainer: TrainBackend = FakeTrainBackend()
        grader: GraderBackend = FakeGraderBackend()

        def pool_factory(case_cfg: SyncConfig) -> ServerPoolProtocol:
            return FakeVllmPool(
                n_gpus=case_cfg.n_gpus,
                keep_warm=case_cfg.vllm.keep_warm_between_rounds,
            )
    else:
        catalog = (
            JsonlCatalog(args.tasks_jsonl)
            if args.tasks_jsonl is not None
            else LiveCatalogAdapter(reserve_dir=cfg.reserve_dir)
        )
        trainer = LiquidTrainBackend(python_bin=args.vllm_python, code_v2_path=args.code_v2_path)
        grader = MathGraderBackend(require_main_thread=True)

        def pool_factory(case_cfg: SyncConfig) -> ServerPoolProtocol:
            return VllmPool(case_cfg.vllm, case_cfg.work_dir / "vllm_logs")

    if args.matrix_json:
        raw_cases = json.loads(args.matrix_json.read_text(encoding="utf-8"))
        cases = [BenchCase(**item) for item in raw_cases]
    else:
        cases = default_ab_matrix(n_tasks=cfg.n_tasks, eval_budget_s=cfg.eval_budget_s)

    summary = run_benchmark_suite(
        base_config=cfg,
        intake_dir=args.intake_dir,
        out_dir=args.out_dir,
        cases=cases,
        catalog=catalog,
        trainer=trainer,
        pool_factory=pool_factory,
        grader=grader,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    db_path = args.work_dir / "sync_state.db"
    if not db_path.is_file():
        print(json.dumps({"error": f"no state database at {db_path}"}))
        return 1
    store = SyncStateStore(db_path)
    try:
        credits = store.load_credits()
        weights = compute_decayed_weights(
            credits,
            now_ts=time.time(),
            half_life_hours=args.half_life_hours,
            drought_half_lives=args.drought_half_lives,
            burn_credit_floor=args.burn_credit_floor,
        )
        out = {
            "latest_head": store.latest_head(),
            "rounds": store.list_rounds(),
            "credits_count": len(credits),
            "weights": weights.to_dict(),
        }
    finally:
        store.close()
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    """Offline scoring & variance analysis from a saved ``rollouts.jsonl`` file."""
    by_model: dict[str, dict[tuple[int, int], str]] = {}
    max_task = -1
    max_sample = -1
    with args.rollouts.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            m = str(row["model_id"])
            t = int(row["task_idx"])
            s = int(row["sample_idx"])
            max_task = max(max_task, t)
            max_sample = max(max_sample, s)
            by_model.setdefault(m, {})[(t, s)] = str(row["code"])

    if NULL_MODEL not in by_model:
        print(json.dumps({"error": "rollouts file missing 'null' king entries"}))
        return 1

    n_tasks = max_task + 1
    k = max_sample + 1
    king_codes = [[by_model[NULL_MODEL][(j, s)] for s in range(k)] for j in range(n_tasks)]
    metas = []
    cand_codes = {}
    for idx, m in enumerate(sorted(k_m for k_m in by_model if k_m != NULL_MODEL)):
        metas.append(CandidateMeta(model_id=m, hotkey=m, uid=idx + 1, commit_time=float(idx)))
        cand_codes[m] = [[by_model[m][(j, s)] for s in range(k)] for j in range(n_tasks)]

    res = score_round(
        king_codes=king_codes,
        candidate_metas=metas,
        candidate_codes=cand_codes,
        config=ScoringConfig(z=args.z, p=args.p),
    )
    var = {m: analyze_variance(king_codes, codes) for m, codes in cand_codes.items()}
    print(json.dumps({"scoring": res.to_dict(), "variance": var}, indent=2, sort_keys=True))
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    """Offline variance, M x 1 vs M/2 x 2, all-pass/all-fail, and tail-latency analysis."""
    out = analyze_rollouts_file(args.rollouts, heavy_token_threshold=args.heavy_token_threshold)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sn120_v2.sync",
        description="Shadow synchronous parallel eval server for Bittensor SN120 (Affine).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_round = sub.add_parser("run-round", help="Run or resume a single synchronous round")
    _add_common_args(p_round)
    p_round.add_argument("--round-id", required=True)
    p_round.add_argument("--intake-dir", type=Path, required=True)
    p_round.add_argument("--entropy", default=None, help="Round seed entropy (e.g. block hash)")
    p_round.set_defaults(func=_cmd_run_round)

    p_loop = sub.add_parser("run-loop", help="Run sequential rounds keeping vLLM servers warm")
    _add_common_args(p_loop)
    p_loop.add_argument("--intake-dirs", type=Path, nargs="+", required=True)
    p_loop.add_argument("--prefix", default="shadow_r")
    p_loop.set_defaults(func=_cmd_run_loop)

    p_bench = sub.add_parser("bench", help="Run A/B benchmark matrix and emit JSON metrics per run")
    _add_common_args(p_bench)
    p_bench.add_argument("--intake-dir", type=Path, required=True)
    p_bench.add_argument("--out-dir", type=Path, required=True)
    p_bench.add_argument("--matrix-json", type=Path, default=None)
    p_bench.set_defaults(func=_cmd_bench)

    p_status = sub.add_parser("status", help="Show persisted rounds, king head, and decayed weights")
    p_status.add_argument("--work-dir", type=Path, required=True)
    p_status.add_argument("--half-life-hours", type=float, default=6.0)
    p_status.add_argument("--drought-half-lives", type=float, default=5.0)
    p_status.add_argument("--burn-credit-floor", type=float, default=1e-9)
    p_status.set_defaults(func=_cmd_status)

    p_score = sub.add_parser("score", help="Offline score & variance analysis on rollouts.jsonl")
    p_score.add_argument("--rollouts", type=Path, required=True)
    p_score.add_argument("--z", type=float, default=2.0)
    p_score.add_argument("--p", type=float, default=1.5)
    p_score.set_defaults(func=_cmd_score)

    p_analyze = sub.add_parser(
        "analyze",
        help="Offline M x 1 vs M/2 x 2 SE, all-pass/all-fail fractions, and tail-latency analysis",
    )
    p_analyze.add_argument("--rollouts", type=Path, required=True)
    p_analyze.add_argument("--heavy-token-threshold", type=int, default=30000)
    p_analyze.set_defaults(func=_cmd_analyze)

    p_live = sub.add_parser("serve-live", help="Persistent live synchronous-round loop over the bridged intake queue")
    _add_common_args(p_live)
    p_live.add_argument("--queue-dir", type=Path, required=True, help="Intake queue filled by the validator bridge")
    p_live.add_argument("--prefix", default="sync")
    p_live.add_argument("--poll-s", type=float, default=30.0)
    p_live.add_argument("--max-rounds", type=int, default=None, help="Stop after this many rounds (testing)")
    p_live.add_argument("--genesis-manifest", type=Path, required=True, help="Head manifest of the starting king")
    p_live.add_argument("--entropy-endpoint", default="wss://entrypoint-finney.opentensor.ai:443")
    p_live.set_defaults(func=_cmd_serve_live)

    return parser


def _cmd_serve_live(args: argparse.Namespace) -> int:
    from .live import install_genesis_manifest, serve_live

    cfg = _build_config(args)
    catalog, trainer, pool, grader = _build_backends(args, cfg)
    server = SyncEvalServer(config=cfg, catalog=catalog, trainer=trainer, pool=pool, grader=grader)
    install_genesis_manifest(server, args.genesis_manifest)
    try:
        serve_live(
            server,
            queue_dir=args.queue_dir,
            prefix=args.prefix,
            poll_s=args.poll_s,
            max_rounds=args.max_rounds,
            entropy_endpoint=args.entropy_endpoint,
        )
    finally:
        server.close(shutdown_pool=True)
        if hasattr(grader, "close"):
            grader.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))
