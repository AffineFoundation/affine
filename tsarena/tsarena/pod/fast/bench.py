"""Benchmarking and LoRA parity verification for single-GPU fast training flags.

Provides:
- ``compare_lora_tensors`` / ``compare_lora_files``: reports ``max_abs_delta_lora``
  between baseline and flagged LoRA adapters.
- ``summarize_pass``: extracts ``score_old`` and ``train`` tokens/s, phase
  durations, peak memory, and ``fast_meta.json`` from a completed job directory.
- ``run_bench_fast``: async entry point called by ``run_pod.py bench-fast`` that
  always measures FIRST-pass (fresh process) ``score_old`` and ``train`` tok/s,
  optionally measures a second pass (warm cache or persistent worker), and
  optionally runs baseline-vs-flagged LoRA parity verification.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import torch

from . import FastConfig, probe_attention_backends


def compare_lora_tensors(
    baseline: Mapping[str, torch.Tensor],
    flagged: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compare two LoRA state dicts and report ``max_abs_delta_lora`` and per-tensor diffs."""
    base_keys = set(baseline.keys())
    flag_keys = set(flagged.keys())
    if base_keys != flag_keys:
        missing = sorted(base_keys - flag_keys)
        extra = sorted(flag_keys - base_keys)
        raise ValueError(f"LoRA tensor key mismatch: missing={missing[:5]}, extra={extra[:5]}")

    max_abs = 0.0
    max_rel = 0.0
    total_abs = 0.0
    total_elems = 0
    per_tensor: list[tuple[float, str]] = []

    for name in sorted(base_keys):
        a = baseline[name].detach().float().cpu()
        b = flagged[name].detach().float().cpu()
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch for {name}: {tuple(a.shape)} vs {tuple(b.shape)}")
        diff = (b - a).abs()
        t_max = float(diff.max().item()) if diff.numel() else 0.0
        denom = a.abs().clamp(min=1e-8)
        t_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
        if t_max > max_abs:
            max_abs = t_max
        if t_rel > max_rel:
            max_rel = t_rel
        total_abs += float(diff.sum().item())
        total_elems += int(diff.numel())
        per_tensor.append((t_max, name))

    per_tensor.sort(reverse=True)
    return {
        "num_tensors": len(base_keys),
        "total_elements": total_elems,
        "max_abs_delta_lora": max_abs,
        "max_rel_delta_lora": max_rel,
        "mean_abs_delta_lora": (total_abs / total_elems) if total_elems else 0.0,
        "top_diffs": [{"tensor": name, "max_abs": val} for val, name in per_tensor[:5]],
    }


def compare_lora_files(baseline_path: Path | str, flagged_path: Path | str) -> dict[str, Any]:
    """Load two ``adapter_model.safetensors`` files and compare all LoRA tensors."""
    from safetensors.torch import load_file

    base_tensors = load_file(str(baseline_path), device="cpu")
    flag_tensors = load_file(str(flagged_path), device="cpu")
    return compare_lora_tensors(base_tensors, flag_tensors)


def summarize_pass(job_dir: Path, elapsed_s: float) -> dict[str, Any]:
    """Extract score_old / train tokens/s and diagnostics from one job directory."""
    from tsarena.pod.train_wrap import parse_progress_summary

    prog = parse_progress_summary(job_dir / "progress.jsonl")
    report_path = job_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    fast_meta_path = job_dir / "fast_meta.json"
    fast_meta = json.loads(fast_meta_path.read_text(encoding="utf-8")) if fast_meta_path.exists() else None
    return {
        "elapsed_s": round(float(elapsed_s), 3),
        "rows": report.get("rows", prog["rows"]),
        "active_rows": prog["active_rows"],
        "score_old_tok_s": prog["phase_tokens_s"].get("score_old", 0.0),
        "train_tok_s": prog["phase_tokens_s"].get("train", 0.0),
        "score_old_s": prog["phase_seconds"].get("score_old", 0.0),
        "train_s": prog["phase_seconds"].get("train", 0.0),
        "load_s": prog["phase_seconds"].get("load", 0.0),
        "warm_up_s": prog["phase_seconds"].get("warm_up", 0.0),
        "tokenize_s": prog["phase_seconds"].get("tokenize", 0.0),
        "score_old_tokens": prog["phase_tokens"].get("score_old", 0),
        "train_tokens": prog["phase_tokens"].get("train", 0),
        "peak_memory_gib": prog["peak_memory_gib"],
        "step_norm": report.get("step_norm"),
        "loss": report.get("loss"),
        "status": report.get("status"),
        "fast_meta": fast_meta,
    }


def format_bench_summary(result: Mapping[str, Any]) -> str:
    """Format a compact one-block summary of bench-fast results."""
    fp = result.get("first_pass") or {}
    lines = [
        f"seat={result.get('seat')} gpus={result.get('gpus')} rows_limit={result.get('rows_limit')} "
        f"fast={result.get('fast_config')}",
        f"  first_pass (fresh):  score_old={fp.get('score_old_tok_s', 0.0):.1f} tok/s "
        f"({fp.get('score_old_s', 0.0):.1f}s)  train={fp.get('train_tok_s', 0.0):.1f} tok/s "
        f"({fp.get('train_s', 0.0):.1f}s)  total={fp.get('elapsed_s', 0.0):.1f}s  "
        f"mem={fp.get('peak_memory_gib', 0.0):.2f}GiB",
    ]
    rp = result.get("repeat_pass")
    if rp:
        lines.append(
            f"  repeat_pass:         score_old={rp.get('score_old_tok_s', 0.0):.1f} tok/s "
            f"({rp.get('score_old_s', 0.0):.1f}s)  train={rp.get('train_tok_s', 0.0):.1f} tok/s "
            f"({rp.get('train_s', 0.0):.1f}s)  total={rp.get('elapsed_s', 0.0):.1f}s  "
            f"mem={rp.get('peak_memory_gib', 0.0):.2f}GiB"
        )
    parity = result.get("parity")
    if parity:
        lines.append(
            f"  parity vs baseline:  max_|delta_LoRA|={parity['max_abs_delta_lora']:.3e} "
            f"mean={parity['mean_abs_delta_lora']:.3e} "
            f"step_norm_diff={parity.get('step_norm_abs_diff', 0.0):.3e} "
            f"ok={parity.get('ok')}"
        )
    return "\n".join(lines)


async def _run_fresh_job(
    job_dir: Path,
    job: dict[str, Any],
    env: dict[str, str],
    train_cap_s: float,
    seat_label: str,
    gpu_label: str,
) -> dict[str, Any]:
    from tsarena.pod.run_pod import TRAIN_WRAP, _latest_progress, log, spawn, stop

    (job_dir / "lora").mkdir(parents=True, exist_ok=True)
    (job_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
    t0 = time.monotonic()
    rc = -1
    try:
        async with asyncio.timeout(train_cap_s):
            proc = await spawn([sys.executable, str(TRAIN_WRAP), str(job_dir)], env, job_dir / "log")
            try:
                while True:
                    try:
                        rc = await asyncio.wait_for(proc.wait(), 30)
                        break
                    except TimeoutError:
                        prog = _latest_progress(job_dir)
                        elapsed = time.monotonic() - t0
                        suffix = f" {prog}" if prog else ""
                        log(f"bench-fast progress gpus={gpu_label} seat={seat_label} elapsed={elapsed:.0f}s{suffix}")
            finally:
                await stop(proc)
    finally:
        (job_dir / "job.json").unlink(missing_ok=True)
    elapsed_s = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"bench-fast job {seat_label} failed with exit code {rc}")
    return summarize_pass(job_dir, elapsed_s)


async def run_bench_fast(a: Any) -> dict[str, Any]:
    """Run fresh-process first-pass benchmark (plus optional repeat pass and baseline parity)."""
    from tsarena.hparams import contract
    from tsarena.pod.gpu_lock import DEFAULT_GPU_WAIT_S, GpuLockPool
    from tsarena.pod.run_pod import (
        DEFAULT_VLLM_CACHE_DIR,
        PersistentTrainer,
        _parse_gpus,
        build_train_env,
        log,
        make_job,
    )

    gpu_ids = _parse_gpus(a.gpus)
    gpu_locks = GpuLockPool(wait_s=getattr(a, "gpu_wait_s", DEFAULT_GPU_WAIT_S), log_fn=log)
    await gpu_locks.acquire(gpu_ids)
    try:
        gpu_label = ",".join(str(g) for g in gpu_ids)
        params = contract(a.contract)
        a.out.mkdir(parents=True, exist_ok=True)
        fast_cfg = FastConfig.from_args(a)
        rows_limit = a.rows_limit
        if rows_limit is None and getattr(a, "verify_parity", False):
            rows_limit = 2

        job, recipe = make_job(
            a.batch,
            a.base,
            params,
            a.seed,
            pack=a.pack,
            rows_limit=rows_limit,
        )
        cache_root = getattr(a, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR)
        base_env = build_train_env(gpu_ids, a.out, cache_root)
        if getattr(a, "train_frac", None) is not None:
            base_env["TSARENA_TRAIN_FRAC"] = str(a.train_frac)
        flagged_env = dict(base_env)
        flagged_env.update(fast_cfg.to_env())

        log(
            f"bench-fast start seat={a.batch.name} gpus={gpu_label} rows_limit={rows_limit} "
            f"fast={fast_cfg.to_dict()}"
        )

        # 1) First pass in a fresh process (true cold-process first-pass numbers).
        first_dir = a.out / "first_pass"
        first_pass = await _run_fresh_job(
            first_dir, job, flagged_env, a.train_cap_s, f"{a.batch.name}/first", gpu_label
        )

        # 2) Optional repeat pass (either fresh process hitting shared cache, or persistent worker).
        repeat_pass = None
        if getattr(a, "repeat", False):
            repeat_dir = a.out / "repeat_pass"
            if getattr(a, "persistent_trainers", False):
                worker = PersistentTrainer(gpu_ids, flagged_env, a.out / "repeat-worker.log")
                try:
                    p1_dir = a.out / "persistent_warmup"
                    (p1_dir / "lora").mkdir(parents=True, exist_ok=True)
                    (p1_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
                    t_w = time.monotonic()
                    await asyncio.wait_for(worker.run_job(p1_dir, f"{a.batch.name}/p1", t_w), a.train_cap_s)
                    (repeat_dir / "lora").mkdir(parents=True, exist_ok=True)
                    (repeat_dir / "job.json").write_text(json.dumps(job), encoding="utf-8")
                    t_r = time.monotonic()
                    await asyncio.wait_for(worker.run_job(repeat_dir, f"{a.batch.name}/repeat", t_r), a.train_cap_s)
                    repeat_pass = summarize_pass(repeat_dir, time.monotonic() - t_r)
                finally:
                    await worker.close()
            else:
                repeat_pass = await _run_fresh_job(
                    repeat_dir, job, flagged_env, a.train_cap_s, f"{a.batch.name}/repeat", gpu_label
                )

        # 3) Optional baseline vs flagged LoRA parity verification.
        parity = None
        if getattr(a, "verify_parity", False):
            baseline_dir = a.out / "baseline"
            baseline_pass = await _run_fresh_job(
                baseline_dir, job, base_env, a.train_cap_s, f"{a.batch.name}/baseline", gpu_label
            )
            diff = compare_lora_files(
                baseline_dir / "lora" / "adapter_model.safetensors",
                first_dir / "lora" / "adapter_model.safetensors",
            )
            tol = float(getattr(a, "parity_tol", 1e-3))
            b_norm = baseline_pass.get("step_norm") or 0.0
            f_norm = first_pass.get("step_norm") or 0.0
            b_loss = baseline_pass.get("loss") or 0.0
            f_loss = first_pass.get("loss") or 0.0
            parity = {
                **diff,
                "tol": tol,
                "ok": diff["max_abs_delta_lora"] <= tol,
                "step_norm_baseline": b_norm,
                "step_norm_flagged": f_norm,
                "step_norm_abs_diff": abs(float(f_norm) - float(b_norm)),
                "loss_baseline": b_loss,
                "loss_flagged": f_loss,
                "loss_abs_diff": abs(float(f_loss) - float(b_loss)),
                "baseline_pass": baseline_pass,
            }

        result: dict[str, Any] = {
            "seat": a.batch.name,
            "gpus": gpu_ids,
            "pack": getattr(recipe, "pack", 0),
            "rows_limit": rows_limit,
            "fast_config": fast_cfg.to_dict(),
            "attn_probe": probe_attention_backends(),
            "first_pass": first_pass,
            "repeat_pass": repeat_pass,
            "parity": parity,
        }
        (a.out / "bench_fast.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        log("\n" + format_bench_summary(result))
        if parity is not None and not parity["ok"]:
            raise RuntimeError(
                f"LoRA parity failed: max_abs_delta_lora={parity['max_abs_delta_lora']:.3e} > tol={parity['tol']:.3e}"
            )
        return result
    finally:
        gpu_locks.release_all()
