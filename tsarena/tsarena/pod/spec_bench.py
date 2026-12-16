"""Speculative decoding config mapping, /metrics delta parsing, and bench-spec runner.

Supports:
- Shorthand ``--spec`` / ``--spec-config`` flags (``off``, ``mtp:K``, ``ngram:K:min:max``,
  ``suffix:K``, or raw JSON) plus batch-size-dependent ``num_speculative_tokens_per_batch_size``
  and ``rejection_sample_method``.
- Prometheus ``/metrics`` parsing for vLLM speculative decoding counters
  (``vllm:spec_decode_num_accepted_tokens_total``, ``num_draft_tokens_total``,
  ``num_drafts_total``, per-position acceptance).
- ``run_bench_spec``: single-GPU sequential benchmark across ``(spec, player, C)``
  with arena sampling, grading, latency p50/p90, tok/s, acceptance deltas, and
  ``--tail-mode`` long-answer filtering from ``outcomes.jsonl``.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Mapping, Sequence


def parse_batch_schedule(spec: str | None) -> list[list[int]] | None:
    """Parse ``min1:max1:k1,min2:max2:k2,...`` or JSON list into ``[[min_bs, max_bs, k], ...]``."""
    if spec is None:
        return None
    s = str(spec).strip()
    if not s or s.lower() in ("off", "none"):
        return None
    if s.startswith("["):
        raw = json.loads(s)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"invalid spec batch schedule JSON: {spec!r}")
        out: list[list[int]] = []
        for entry in raw:
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                raise ValueError(f"each batch schedule entry must be [min_bs, max_bs, k], got {entry!r}")
            lo, hi, k = int(entry[0]), int(entry[1]), int(entry[2])
            if lo < 1 or hi < lo or k < 0:
                raise ValueError(f"invalid batch schedule range [{lo}, {hi}, {k}]")
            out.append([lo, hi, k])
        return out

    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        pieces = part.split(":")
        if len(pieces) != 3:
            raise ValueError(f"expected min:max:k in batch schedule, got {part!r}")
        lo, hi, k = int(pieces[0]), int(pieces[1]), int(pieces[2])
        if lo < 1 or hi < lo or k < 0:
            raise ValueError(f"invalid batch schedule range {part!r}")
        out.append([lo, hi, k])
    if not out:
        raise ValueError(f"empty spec batch schedule: {spec!r}")
    return out


def parse_spec_flag(
    spec: str | None = None,
    *,
    spec_json: str | None = None,
    batch_schedule: str | None = None,
    rejection_sample_method: str | None = None,
) -> dict[str, Any] | None:
    """Map ``--spec`` / ``--spec-config`` / ``--spec-json`` to a vLLM ``--speculative-config`` dict."""
    cfg: dict[str, Any] | None = None
    if spec_json is not None and str(spec_json).strip():
        raw = str(spec_json).strip()
        if raw.startswith("@"):
            raw = Path(raw[1:]).read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("--spec-json must decode to a JSON object")
        cfg = dict(parsed)
    elif spec is not None:
        s = str(spec).strip()
        low = s.lower()
        if not low or low in ("off", "none", "0", "false"):
            cfg = None
        elif s.startswith("{"):
            parsed = json.loads(s)
            if not isinstance(parsed, dict):
                raise ValueError("--spec-config JSON must be an object")
            cfg = dict(parsed)
        elif s.startswith("@"):
            parsed = json.loads(Path(s[1:]).read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("--spec-config file must contain a JSON object")
            cfg = dict(parsed)
        else:
            parts = low.split(":")
            kind = parts[0]
            if kind in ("mtp", "qwen3_5_mtp"):
                k = int(parts[1]) if len(parts) >= 2 and parts[1] else 1
                if k < 1:
                    raise ValueError(f"mtp speculative tokens must be >= 1, got {spec!r}")
                cfg = {"method": "qwen3_5_mtp", "num_speculative_tokens": k}
            elif kind == "ngram":
                k = int(parts[1]) if len(parts) >= 2 and parts[1] else 5
                pmin = int(parts[2]) if len(parts) >= 3 and parts[2] else 2
                pmax = int(parts[3]) if len(parts) >= 4 and parts[3] else 5
                if k < 1 or pmin < 1 or pmax < pmin:
                    raise ValueError(f"invalid ngram spec: {spec!r}")
                cfg = {
                    "method": "ngram",
                    "num_speculative_tokens": k,
                    "prompt_lookup_min": pmin,
                    "prompt_lookup_max": pmax,
                }
            elif kind == "suffix":
                k = int(parts[1]) if len(parts) >= 2 and parts[1] else 5
                if k < 1:
                    raise ValueError(f"suffix speculative tokens must be >= 1, got {spec!r}")
                cfg = {"method": "suffix", "num_speculative_tokens": k}
                if len(parts) >= 3 and parts[2]:
                    depth = int(parts[2])
                    if depth < 1:
                        raise ValueError(f"invalid suffix max depth: {spec!r}")
                    cfg["suffix_decoding_max_tree_depth"] = depth
            else:
                raise ValueError(
                    f"unsupported --spec value {spec!r}; expected off, mtp:K, ngram:K:min:max, suffix[:K], or JSON"
                )

    sched = parse_batch_schedule(batch_schedule)
    if sched is not None:
        if cfg is None:
            raise ValueError("--spec-batch-schedule requires --spec / --spec-config to be enabled")
        cfg["num_speculative_tokens_per_batch_size"] = sched

    if rejection_sample_method:
        if cfg is None:
            raise ValueError("--spec-rejection-method requires --spec / --spec-config to be enabled")
        cfg["rejection_sample_method"] = str(rejection_sample_method).strip()

    return cfg


_SPEC_LINE_RE = re.compile(
    r"^(?:vllm:)?(spec_decode_num_drafts(?:_total)?|"
    r"spec_decode_num_draft_tokens(?:_total)?|"
    r"spec_decode_num_accepted_tokens(?:_total)?|"
    r"spec_decode_num_accepted_tokens_per_pos(?:_total)?|"
    r"generation_tokens_total)"
    r"(?:\{([^}]*)\})?\s+([0-9eE.+\-]+)"
)
_POS_LABEL_RE = re.compile(r'position="(\d+)"')


def parse_spec_metrics(text: str) -> dict[str, Any]:
    """Parse labelled vLLM speculative decoding Prometheus counters from ``/metrics``."""
    out: dict[str, Any] = {
        "num_drafts": 0.0,
        "num_draft_tokens": 0.0,
        "num_accepted_tokens": 0.0,
        "generation_tokens": 0.0,
        "accepted_per_pos": {},
    }
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SPEC_LINE_RE.match(line)
        if not m:
            continue
        metric, labels, raw_val = m.group(1), m.group(2) or "", m.group(3)
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if metric.startswith("spec_decode_num_accepted_tokens_per_pos"):
            pm = _POS_LABEL_RE.search(labels)
            if pm:
                pos = int(pm.group(1))
                out["accepted_per_pos"][pos] = out["accepted_per_pos"].get(pos, 0.0) + val
        elif metric.startswith("spec_decode_num_drafts"):
            out["num_drafts"] += val
        elif metric.startswith("spec_decode_num_draft_tokens"):
            out["num_draft_tokens"] += val
        elif metric.startswith("spec_decode_num_accepted_tokens"):
            out["num_accepted_tokens"] += val
        elif metric == "generation_tokens_total":
            out["generation_tokens"] += val
    return out


def compute_spec_metrics_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Compute per-run acceptance rate and mean acceptance length from ``/metrics`` snapshots."""
    drafts = max(0.0, float(after.get("num_drafts", 0.0)) - float(before.get("num_drafts", 0.0)))
    draft_toks = max(0.0, float(after.get("num_draft_tokens", 0.0)) - float(before.get("num_draft_tokens", 0.0)))
    acc_toks = max(0.0, float(after.get("num_accepted_tokens", 0.0)) - float(before.get("num_accepted_tokens", 0.0)))
    gen_toks = max(0.0, float(after.get("generation_tokens", 0.0)) - float(before.get("generation_tokens", 0.0)))

    acc_rate = (acc_toks / draft_toks) if draft_toks > 0 else 0.0
    mean_acc_len = (1.0 + acc_toks / drafts) if drafts > 0 else None

    b_pos = before.get("accepted_per_pos") or {}
    a_pos = after.get("accepted_per_pos") or {}
    per_pos = {
        str(k): round(max(0.0, float(a_pos.get(k, 0.0)) - float(b_pos.get(k, 0.0))), 3)
        for k in sorted(set(b_pos.keys()) | set(a_pos.keys()))
    }
    return {
        "num_drafts": round(drafts, 3),
        "num_draft_tokens": round(draft_toks, 3),
        "num_accepted_tokens": round(acc_toks, 3),
        "generation_tokens": round(gen_toks, 3),
        "acceptance_rate": round(acc_rate, 4),
        "mean_acceptance_length": round(mean_acc_len, 4) if mean_acc_len is not None else None,
        "accepted_per_pos": per_pos,
    }


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = min(len(xs) - 1, lo + 1)
    frac = k - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def load_tail_task_ids(outcomes_path: Path, min_output_tokens: int = 32768) -> set[str]:
    """Return task_ids whose ``output_tokens >= min_output_tokens`` in ``outcomes.jsonl``."""
    ids: set[str] = set()
    for raw in Path(outcomes_path).read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        rec = json.loads(s)
        if int(rec.get("output_tokens") or 0) >= int(min_output_tokens):
            tid = rec.get("task_id")
            if tid is not None:
                ids.add(str(tid))
    return ids


def select_bench_tasks(
    tasks_doc: Mapping[str, Any],
    limit: int | None,
    *,
    seed: int = 0,
    tail_mode: bool = False,
    tail_outcomes: Path | None = None,
    tail_min_tokens: int = 32768,
) -> list[dict[str, Any]]:
    """Deterministically select M tasks (optionally restricted to long-tail tasks)."""
    raw = list(tasks_doc.get("tasks") or [])
    if tail_mode:
        if tail_outcomes is None:
            raise ValueError("--tail-mode requires --tail-outcomes PATH (outcomes.jsonl)")
        long_ids = load_tail_task_ids(tail_outcomes, min_output_tokens=tail_min_tokens)
        raw = [r for r in raw if str(r.get("task_id")) in long_ids]
        if not raw:
            raise ValueError(f"no tasks in tasks.json matched output_tokens >= {tail_min_tokens} in {tail_outcomes}")

    order = list(range(len(raw)))
    random.Random(int(seed)).shuffle(order)
    picked = [raw[i] for i in order]
    if limit is not None:
        picked = picked[: max(1, int(limit))]
    return picked


def discover_loras(loras_dir: Path | None) -> list[tuple[str, Path]]:
    """Find ``(seat_name, lora_path)`` pairs under ``loras_dir`` (supports ``seat/lora`` or ``seat``)."""
    if loras_dir is None:
        return []
    root = Path(loras_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"loras-dir does not exist: {root}")
    out: list[tuple[str, Path]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        nested = entry / "lora"
        if (nested / "adapter_config.json").is_file():
            out.append((entry.name, nested))
        elif (entry / "adapter_config.json").is_file():
            out.append((entry.name, entry))
    return out


def format_spec_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a compact aligned table of ``(spec, player, C)`` benchmark results."""
    headers = ("spec", "player", "C", "M", "tok/s", "p50_s", "p90_s", "acc_rate", "mean_acc", "accuracy", "err")
    data: list[tuple[str, ...]] = []
    for r in rows:
        sd = r.get("spec_metrics") or {}
        acc_rate = f"{sd.get('acceptance_rate', 0.0):.3f}" if sd.get("num_draft_tokens", 0) > 0 else "-"
        mean_acc = (
            f"{sd['mean_acceptance_length']:.2f}"
            if sd.get("mean_acceptance_length") is not None
            else "-"
        )
        accuracy = f"{r['accuracy']:.3f}" if r.get("accuracy") is not None else "-"
        data.append(
            (
                str(r.get("spec_label", "off")),
                str(r.get("player", "?")),
                str(r.get("concurrency", 0)),
                str(r.get("tasks", 0)),
                f"{r.get('output_tokens_s', 0.0):.1f}",
                f"{r.get('latency_p50_s', 0.0):.2f}",
                f"{r.get('latency_p90_s', 0.0):.2f}",
                acc_rate,
                mean_acc,
                accuracy,
                str(r.get("errors", 0)),
            )
        )
    widths = [max(len(headers[i]), *(len(row[i]) for row in data)) if data else len(headers[i]) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" if i < 2 else f"{{:>{w}}}" for i, w in enumerate(widths))
    lines = [fmt.format(*headers), "  ".join("-" * w for w in widths)]
    lines.extend(fmt.format(*row) for row in data)
    return "\n".join(lines)


def grade_replies(grader: Any, to_grade: Sequence[dict[str, Any]]) -> list[bool | None]:
    """Grade non-capped, non-error replies via ``grader.grade_many``.

    Maps each ``Grade`` to ``None`` if ``g.code == "E"`` else ``bool(g.reward)``.
    """
    if not to_grade:
        return []
    jobs = [(r["task"], r["text"], False) for r in to_grade]
    grades = grader.grade_many(jobs)
    return [None if g.code == "E" else bool(g.reward) for g in grades]


async def _fetch_metrics(http: Any, port: int) -> dict[str, Any]:
    try:
        async with http.get(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
            if r.status == 200:
                return parse_spec_metrics(await r.text())
    except Exception:
        pass
    return parse_spec_metrics("")


async def run_bench_spec(a: Any) -> dict[str, Any]:
    """Single-GPU sequential speculative decoding benchmark."""
    import aiohttp

    from sn120_v2.envs.math_grader import GradePool
    from sn120_v2.gpu.evaluator import chat_body, read_reply
    from tsarena.hparams import contract
    from tsarena.pod.gpu_lock import DEFAULT_GPU_WAIT_S, GpuLockPool
    from tsarena.pod.run_pod import (
        DEFAULT_VLLM_CACHE_DIR,
        build_server_argv,
        build_server_env,
        log,
        read,
        spawn,
        stop,
    )

    gpu = int(a.gpu)
    gpu_locks = GpuLockPool(wait_s=getattr(a, "gpu_wait_s", DEFAULT_GPU_WAIT_S), log_fn=log)
    await gpu_locks.acquire([gpu])
    try:
        params = contract(a.contract)
        a.out.mkdir(parents=True, exist_ok=True)
        if getattr(a, "reserve_dir", None) is not None:
            import os

            os.environ["SN120_RESERVE_DIR"] = str(a.reserve_dir)
        if getattr(a, "swe_refs", None) is not None:
            import os

            os.environ["SN120_SWE_REFS"] = str(a.swe_refs)

        try:
            from sn120_v2.envs.mixed_grader import build_grader
            from sn120_v2.envs.registry import make_task
        except ModuleNotFoundError as exc:
            if exc.name not in ("sn120_v2.envs.registry", "sn120_v2.envs.mixed_grader"):
                raise
            from sn120_v2.envs.math_pool import Task as make_task

            def build_grader(factory):
                return factory()

        tasks_doc = read(a.tasks)
        raw_selected = select_bench_tasks(
            tasks_doc,
            a.tasks_limit,
            seed=a.seed,
            tail_mode=bool(getattr(a, "tail_mode", False)),
            tail_outcomes=getattr(a, "tail_outcomes", None),
            tail_min_tokens=int(getattr(a, "tail_min_tokens", 32768)),
        )
        tasks = [
            (make_task(r["task_id"], r["kind"], r["problem"], r["answer"]), r["seed"])
            for r in raw_selected
        ]
        loras = discover_loras(getattr(a, "loras_dir", None))
        players = ["base"] + [name for name, _ in loras]

        if getattr(a, "concurrency", None):
            concurrencies = [int(x.strip()) for x in str(a.concurrency).split(",") if x.strip()]
        elif getattr(a, "tail_mode", False):
            concurrencies = [16]
        else:
            concurrencies = [8, 64, 1024]

        # Build list of (label, spec_cfg_dict_or_None) to benchmark sequentially.
        spec_runs: list[tuple[str, dict[str, Any] | None]] = []
        if getattr(a, "spec_json", None):
            cfg = parse_spec_flag(
                spec_json=a.spec_json,
                batch_schedule=getattr(a, "spec_batch_schedule", None),
                rejection_sample_method=getattr(a, "spec_rejection_method", None),
            )
            spec_runs.append(("json", cfg))
        else:
            raw_specs = getattr(a, "spec", None) or ["off"]
            if isinstance(raw_specs, str):
                raw_specs = [raw_specs]
            for s in raw_specs:
                cfg = parse_spec_flag(
                    s,
                    batch_schedule=getattr(a, "spec_batch_schedule", None),
                    rejection_sample_method=getattr(a, "spec_rejection_method", None),
                )
                spec_runs.append((s, cfg))

        max_loras = max(len(loras) + 1, getattr(a, "max_loras", None) or 0)
        max_lora_rank = getattr(a, "max_lora_rank", None) or 64
        if loras and getattr(a, "max_lora_rank", None) is None:
            ranks = [read(lp / "adapter_config.json").get("r", 16) for _, lp in loras]
            mr = max(ranks)
            max_lora_rank = next((b for b in (16, 32, 64) if mr <= b), 64)

        port = 8100 + gpu
        all_rows: list[dict[str, Any]] = []
        grader = build_grader(lambda: GradePool(workers=getattr(a, "grade_workers", 16), timeout_s=60))
        try:
            timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
            connector = aiohttp.TCPConnector(limit=0)
            async with aiohttp.ClientSession(timeout=timeout, connector=connector) as http:
                for spec_idx, (spec_label, spec_cfg) in enumerate(spec_runs):
                    argv = build_server_argv(
                        a.base,
                        port,
                        params,
                        model_name="base",
                        merged=False,
                        max_loras=max_loras,
                        max_lora_rank=max_lora_rank,
                        max_num_seqs=getattr(a, "max_num_seqs", None),
                        max_num_batched_tokens=getattr(a, "max_num_batched_tokens", 16384),
                        enable_prefix_caching=getattr(a, "enable_prefix_caching", True),
                        enable_chunked_prefill=getattr(a, "enable_chunked_prefill", True),
                        kv_cache_dtype=getattr(a, "kv_cache_dtype", None),
                        enforce_eager=bool(getattr(a, "enforce_eager", False)),
                        mem_frac=getattr(a, "mem_frac", None),
                        vllm_extra=getattr(a, "vllm_extra", "") or "",
                        spec_config=spec_cfg,
                    )
                    env = build_server_env(gpu, a.out, getattr(a, "vllm_cache_dir", DEFAULT_VLLM_CACHE_DIR))
                    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec_label)
                    log_path = a.out / f"server-{spec_idx}-{safe_label}.log"
                    log(f"bench-spec server start gpu={gpu} port={port} spec={spec_label} cfg={spec_cfg}")
                    proc = await spawn(argv, env, log_path)
                    try:
                        async with asyncio.timeout(1200):
                            while proc.returncode is None:
                                try:
                                    async with http.get(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                                        if r.status == 200:
                                            break
                                except (aiohttp.ClientError, TimeoutError):
                                    pass
                                await asyncio.sleep(1)
                        if proc.returncode is not None:
                            raise RuntimeError(f"bench-spec server exited early (rc={proc.returncode})")

                        for name, lora_path in loras:
                            body = {"lora_name": name, "lora_path": str(lora_path)}
                            async with http.post(
                                f"http://127.0.0.1:{port}/v1/load_lora_adapter", json=body, timeout=300
                            ) as r:
                                r.raise_for_status()
                        log(f"bench-spec server ready spec={spec_label} players={players}")

                        for player in players:
                            for conc in concurrencies:
                                sem = asyncio.Semaphore(max(1, int(conc)))
                                before = await _fetch_metrics(http, port)
                                t0 = time.monotonic()

                                async def _one(task_obj, task_seed):
                                    async with sem:
                                        rt0 = time.monotonic()
                                        body = chat_body(player, task_obj.messages(), task_seed, params)
                                        if getattr(a, "max_tokens", None) is not None:
                                            body["max_tokens"] = a.max_tokens
                                        try:
                                            async with http.post(
                                                f"http://127.0.0.1:{port}/v1/chat/completions", json=body
                                            ) as r:
                                                r.raise_for_status()
                                                doc = await r.json()
                                            if doc["choices"][0]["finish_reason"] == "length":
                                                text, capped = "", True
                                            else:
                                                text, capped = read_reply(doc)
                                            toks = int(doc["usage"]["completion_tokens"])
                                            return {
                                                "task": task_obj,
                                                "text": text,
                                                "capped": capped,
                                                "output_tokens": toks,
                                                "latency_s": time.monotonic() - rt0,
                                                "error": None,
                                            }
                                        except Exception as exc:  # noqa: BLE001
                                            return {
                                                "task": task_obj,
                                                "text": None,
                                                "capped": False,
                                                "output_tokens": 0,
                                                "latency_s": time.monotonic() - rt0,
                                                "error": type(exc).__name__,
                                            }

                                replies = await asyncio.gather(*(_one(t, s) for t, s in tasks))
                                wall_s = max(1e-6, time.monotonic() - t0)
                                after = await _fetch_metrics(http, port)
                                spec_delta = compute_spec_metrics_delta(before, after)

                                # Grade all non-capped, non-error replies using the arena's grader.
                                to_grade = [r for r in replies if r["error"] is None and not r["capped"] and r["text"] is not None]
                                correct = 0
                                valid = sum(1 for r in replies if r["error"] is None and r["capped"])
                                if to_grade:
                                    verdicts = await asyncio.to_thread(grade_replies, grader, to_grade)
                                    for verdict in verdicts:
                                        if verdict is None:
                                            continue
                                        valid += 1
                                        if verdict:
                                            correct += 1

                                total_out_toks = sum(r["output_tokens"] for r in replies)
                                latencies = [r["latency_s"] for r in replies if r["error"] is None]
                                errors = sum(1 for r in replies if r["error"] is not None)
                                row = {
                                    "spec_label": spec_label,
                                    "spec_config": spec_cfg,
                                    "player": player,
                                    "concurrency": int(conc),
                                    "tasks": len(tasks),
                                    "wall_s": round(wall_s, 3),
                                    "output_tokens": total_out_toks,
                                    "output_tokens_s": round(total_out_toks / wall_s, 2),
                                    "latency_p50_s": round(percentile(latencies, 50), 3),
                                    "latency_p90_s": round(percentile(latencies, 90), 3),
                                    "spec_metrics": spec_delta,
                                    "correct": correct,
                                    "valid": valid,
                                    "accuracy": round(correct / valid, 4) if valid > 0 else None,
                                    "errors": errors,
                                }
                                all_rows.append(row)
                                log(
                                    f"bench-spec done spec={spec_label} player={player} C={conc} "
                                    f"tok/s={row['output_tokens_s']:.1f} p50={row['latency_p50_s']:.2f}s "
                                    f"p90={row['latency_p90_s']:.2f}s acc_rate={spec_delta['acceptance_rate']:.3f} "
                                    f"accuracy={row['accuracy']}"
                                )
                    finally:
                        await stop(proc)
        finally:
            with suppress(Exception):
                grader.close()

        table = format_spec_table(all_rows)
        result = {
            "gpu": gpu,
            "base": str(a.base),
            "tasks_count": len(tasks),
            "tail_mode": bool(getattr(a, "tail_mode", False)),
            "tail_min_tokens": int(getattr(a, "tail_min_tokens", 32768)) if getattr(a, "tail_mode", False) else None,
            "players": players,
            "concurrencies": concurrencies,
            "rows": all_rows,
            "table": table,
        }
        (a.out / "bench_spec.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (a.out / "bench_spec.txt").write_text(table + "\n", encoding="utf-8")
        log("\n" + table)
        return result
    finally:
        gpu_locks.release_all()
