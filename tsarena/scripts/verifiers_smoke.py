#!/usr/bin/env python3
"""End-to-end Docker ``--network=none`` smoke test for real Tier 1 Prime Hub envs.

Security workflow per env:
  1. Fetch JSON metadata from public Prime Hub API (no auth token).
  2. Download wheel/sdist bytes into a temporary directory.
  3. Run ``validate_package_archive`` BEFORE Docker build (never extracted on host).
  4. Build pinned image with ``docker build`` (no host mounts, no secret build args).
  5. Run ``VerifiersBridgeAdapter`` over ``ContainerTransport`` with hardened flags
     (``--network=none --cap-drop=ALL --security-opt=no-new-privileges --read-only``).
  6. Drive N tasks with deterministic scripted policies (+ wrong-answer control),
     and optionally a bounded SayGM proxy check (<=30 requests) via ``VLLMPolicyClient``.
  7. Clean up ONLY containers and images labeled ``tsarena.verifiers_smoke=1``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# Allow running directly as ``python tsarena/scripts/verifiers_smoke.py``
_TSARENA_ROOT = Path(__file__).resolve().parents[1]
if str(_TSARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSARENA_ROOT))

from tsarena.envs import (
    ContainerHardeningConfig,
    ContainerTransport,
    EvalContext,
    PolicyResponse,
    TaskSpec,
    ToolCall,
    VLLMPolicyClient,
    VerifiersBridgeAdapter,
    VerifiersEnvSpec,
    build_manifest,
    prepare_build_context,
    validate_package_archive,
)

PRIME_HUB_API = "https://api.primeintellect.ai/api/v1/environmentshub"
SMOKE_LABEL = "tsarena.verifiers_smoke=1"

# Excluded Prime Hub envs known to fail pre-launch qualification:
# - primeintellect/deepscaler-math: 12/12 plain-string task payload failure.
EXCLUDED_ENV_SLUGS: frozenset[str] = frozenset({"primeintellect/deepscaler-math"})


@dataclass(frozen=True)
class SmokeTarget:
    slug: str
    verifiers_pin: str
    loader_mode: str  # "legacy" | "v1" | "auto"
    strategy: str  # "reverse_text" | "alphabet_sort" | "wordle" | "tool_test" | "math500"
    extra_pip: tuple[str, ...] = ()
    env_args: Mapping[str, Any] | None = None
    max_turns: int = 6


DEFAULT_TARGETS: tuple[SmokeTarget, ...] = (
    SmokeTarget(
        slug="primeintellect/reverse-text",
        verifiers_pin="0.1.14",
        loader_mode="auto",
        strategy="reverse_text",
        extra_pip=("datasets",),
        max_turns=1,
    ),
    SmokeTarget(
        slug="primeintellect/alphabet-sort",
        verifiers_pin="0.1.14",
        loader_mode="auto",
        strategy="alphabet_sort",
        extra_pip=("datasets",),
        max_turns=4,
    ),
    SmokeTarget(
        slug="primeintellect/wordle",
        verifiers_pin="0.1.14",
        loader_mode="auto",
        strategy="wordle",
        extra_pip=("nltk>=3.9.2", "textarena==0.7.4"),
        max_turns=6,
    ),
    SmokeTarget(
        slug="primeintellect/tool-test",
        verifiers_pin="0.1.14",
        loader_mode="auto",
        strategy="tool_test",
        extra_pip=("datasets",),
        max_turns=4,
    ),
    SmokeTarget(
        slug="primeintellect/math500",
        verifiers_pin="0.4.1",
        loader_mode="auto",
        strategy="math500",
        extra_pip=("datasets",),
        max_turns=1,
    ),
    SmokeTarget(
        slug="primeintellect/math500",
        verifiers_pin="0.5.1",
        loader_mode="auto",
        strategy="math500",
        extra_pip=("datasets",),
        max_turns=1,
    ),
    SmokeTarget(
        slug="primeintellect/gsm8k",
        verifiers_pin="0.5.1",
        loader_mode="auto",
        strategy="math500",
        extra_pip=("datasets",),
        max_turns=1,
    ),
)


def select_targets(
    only: Sequence[str] | None = None,
    *,
    allow_excluded: bool = False,
) -> list[SmokeTarget]:
    """Select smoke targets, rejecting excluded env slugs unless explicitly overridden."""
    if only and not allow_excluded:
        for filt in only:
            needle = filt.strip().lower()
            if not needle:
                continue
            for excluded in EXCLUDED_ENV_SLUGS:
                short = excluded.split("/")[-1]
                if needle == excluded or needle == short or excluded in needle or short in needle:
                    raise ValueError(
                        f"Requested env filter {filt!r} matches excluded env {excluded!r} "
                        "(12/12 plain-string task payload failure); pass --allow-excluded to override."
                    )
    targets = [
        t
        for t in DEFAULT_TARGETS
        if (allow_excluded or t.slug.lower() not in EXCLUDED_ENV_SLUGS)
        and (not only or any(k in t.slug for k in only))
    ]
    return targets


class _ScriptedSmokePolicy:
    """Deterministic scripted oracle policy + wrong-answer control."""

    def __init__(self, strategy: str, *, wrong_control: bool = False) -> None:
        self.strategy = strategy
        self.wrong_control = wrong_control

    async def generate_chat(
        self,
        seat_id: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        rollout_id: str,
        family: str,
        turn: int = 0,
        max_tokens: int = 1024,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> PolicyResponse:
        if self.wrong_control:
            return PolicyResponse(text="WRONG_CONTROL_ANSWER_ZZZ", tokens=5)

        meta = metadata or {}
        oracle_answer = meta.get("oracle_answer")
        oracle_info = meta.get("oracle_info") or {}
        user_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
        last_user = user_msgs[-1] if user_msgs else ""

        if self.strategy == "reverse_text":
            if oracle_answer:
                rev = str(oracle_answer)
            else:
                text_to_rev = last_user.strip()
                m = re.search(
                    r"Reverse the following text[^:]*:\s*(.+)$",
                    text_to_rev,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                if m:
                    text_to_rev = m.group(1).strip()
                rev = text_to_rev[::-1]
            return PolicyResponse(text=f"<reversed_text>{rev}</reversed_text>", tokens=12)

        if self.strategy == "alphabet_sort":
            gts = oracle_info.get("ground_truths") if isinstance(oracle_info, Mapping) else None
            if isinstance(gts, list) and turn < len(gts):
                expected_lines = "\n".join(str(x) for x in gts[turn])
                tag = "alphabetical_sorted" if turn == 0 else "combined_alphabetical_sorted"
                return PolicyResponse(text=f"<{tag}>\n{expected_lines}\n</{tag}>", tokens=20)
            return PolicyResponse(text="<alphabetical_sorted>\n</alphabetical_sorted>", tokens=6)

        if self.strategy == "wordle":
            if oracle_answer:
                return PolicyResponse(text=f"<guess>[{oracle_answer}]</guess>", tokens=6)
            guesses = ["crane", "sloth", "bumpy", "fjord", "waltz", "quick"]
            g = guesses[min(turn, len(guesses) - 1)]
            return PolicyResponse(text=f"<guess>[{g}]</guess>", tokens=6)

        if self.strategy == "tool_test":
            if turn == 0 and tools:
                expected_names = []
                if isinstance(oracle_info, Mapping) and isinstance(oracle_info.get("tool_names"), list):
                    expected_names = [str(n) for n in oracle_info["tool_names"]]
                if not expected_names:
                    expected_names = [str(tools[0].get("function", {}).get("name", ""))]
                tool_by_name = {
                    str(t.get("function", {}).get("name", "")): t.get("function", {})
                    for t in tools
                }
                calls: list[dict[str, Any]] = []
                for idx, tname in enumerate(expected_names):
                    fn = tool_by_name.get(tname, {})
                    props = (fn.get("parameters") or {}).get("properties") or {}
                    args: dict[str, Any] = {}
                    for k, schema in props.items():
                        stype = schema.get("type", "string") if isinstance(schema, Mapping) else "string"
                        if stype == "integer":
                            args[k] = 1
                        elif stype == "number":
                            args[k] = 1.5
                        elif stype == "boolean":
                            args[k] = True
                        else:
                            args[k] = "test"
                    tc = ToolCall(id=f"call_{turn}_{idx}", name=tname, arguments=json.dumps(args))
                    calls.append(tc.to_dict())
                return PolicyResponse(
                    text="",
                    finish_reason="tool_calls",
                    tool_calls=calls,
                    tokens=10 * len(calls),
                )
            tool_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "tool"]
            summary = tool_msgs[-1] if tool_msgs else "done"
            return PolicyResponse(text=f"Tool result: {summary}", tokens=10)

        if self.strategy == "math500":
            ans = str(oracle_answer) if oracle_answer is not None else "42"
            return PolicyResponse(text=f"\\boxed{{{ans}}}", tokens=8)

        return PolicyResponse(text="ok", tokens=2)


def _fetch_hub_metadata(slug: str) -> dict[str, Any]:
    url = f"{PRIME_HUB_API}/{slug}/@latest"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "tsarena-smoke/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    return dict(raw.get("data") or raw)


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tsarena-smoke/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _docker_build(ctx_dir: Path, image_tag: str) -> tuple[bool, str]:
    cmd = [
        "docker",
        "build",
        "--progress=plain",
        "--label",
        SMOKE_LABEL,
        "-t",
        image_tag,
        str(ctx_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout)[-3000:]
        return False, tail
    return True, ""


def _cleanup_smoke_docker() -> dict[str, int]:
    removed_containers = 0
    removed_images = 0
    ps = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={SMOKE_LABEL}"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    cids = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip()]
    if cids:
        subprocess.run(["docker", "rm", "-f", *cids], capture_output=True, text=True, timeout=60)
        removed_containers = len(cids)

    imgs = subprocess.run(
        ["docker", "images", "-q", "--filter", f"label={SMOKE_LABEL}"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    iids = sorted(set(ln.strip() for ln in imgs.stdout.splitlines() if ln.strip()))
    if iids:
        subprocess.run(["docker", "rmi", "-f", *iids], capture_output=True, text=True, timeout=120)
        removed_images = len(iids)

    return {"removed_containers": removed_containers, "removed_images": removed_images}


async def _run_target(
    target: SmokeTarget,
    *,
    num_tasks: int,
    work_root: Path,
    saygm_client: VLLMPolicyClient | None,
    saygm_budget: dict[str, int],
) -> dict[str, Any]:
    t0 = time.monotonic()
    record: dict[str, Any] = {
        "slug": target.slug,
        "verifiers_pin": target.verifiers_pin,
        "requested_loader_mode": target.loader_mode,
        "status": "pending",
        "tasks_run": 0,
        "rewards_scripted": [],
        "reward_wrong_control": None,
        "saygm_check": None,
        "verifiers_version": None,
        "loader_mode": None,
        "env_class": None,
        "wall_s": 0.0,
        "error": None,
    }

    try:
        meta = _fetch_hub_metadata(target.slug)
        dl_url = meta.get("wheel_url") or meta.get("package_url")
        if not dl_url:
            raise RuntimeError("No wheel_url or package_url in Prime Hub metadata")
        version = str(meta.get("version") or "latest")
        filename = Path(dl_url.split("?", 1)[0]).name or f"{target.slug.split('/')[-1]}.whl"

        archive_bytes = _download_bytes(str(dl_url))
        validated_members = validate_package_archive(archive_bytes)
        record["validated_members"] = len(validated_members)

        spec = VerifiersEnvSpec(
            package=target.slug,
            version=version,
            verifiers_pin=target.verifiers_pin,
            loader_mode=target.loader_mode,
            extra_pip=target.extra_pip,
            env_args=dict(target.env_args or {}),
            max_turns=target.max_turns,
            call_timeout_s=45.0,
        )
        manifest = build_manifest(
            spec,
            package_filename=filename,
            package_archive_bytes=archive_bytes,
            prebake_env_init=True,
        )
        ctx_dir = work_root / f"{target.slug.replace('/', '_')}_{target.verifiers_pin}"
        prepare_build_context(
            manifest,
            ctx_dir,
            package_archive_bytes=archive_bytes,
            package_filename=filename,
        )

        ok, build_err = _docker_build(ctx_dir, manifest.image_tag)
        if not ok:
            record["status"] = "build_failed"
            record["error"] = build_err
            record["wall_s"] = round(time.monotonic() - t0, 2)
            return record

        run_spec = VerifiersEnvSpec(
            package=target.slug,
            version=version,
            verifiers_pin=target.verifiers_pin,
            loader_mode=target.loader_mode,
            extra_pip=target.extra_pip,
            env_args=dict(target.env_args or {}),
            image=manifest.image_tag,
            image_digest=manifest.manifest_sha256,
            max_turns=target.max_turns,
            call_timeout_s=45.0,
        )
        hardening = ContainerHardeningConfig(
            network="none",
            pids_limit=256,
            memory="2g",
            cpus="2",
            read_only=True,
            user="1000:1000",
            labels={"tsarena.verifiers_smoke": "1"},
        )
        adapter = VerifiersBridgeAdapter(
            run_spec,
            transport_factory=lambda: ContainerTransport(manifest.image_tag, hardening=hardening),
        )
        try:
            listing = await adapter.list_tasks(limit=max(num_tasks + 1, 5))
            total_avail = int(listing.get("total", 0))
            n_run = min(num_tasks, total_avail)
            ctx = EvalContext(seat_id="smoke-seat", epoch_id=1, max_restart_retries=0)

            scripted = _ScriptedSmokePolicy(target.strategy, wrong_control=False)
            for idx in range(n_run):
                task = TaskSpec(
                    task_id=f"{target.slug}:{idx}",
                    family=adapter.family,
                    prompt="",
                    metadata={"task_index": idx, "expose_oracle_info": True},
                )
                rollout = await adapter.rollout(task, scripted, ctx)
                grade = await adapter.grade(task, rollout, ctx)
                if rollout.status != "ok":
                    raise RuntimeError(f"task {idx} rollout failed: {rollout.error}")
                record["verifiers_version"] = rollout.metadata.get("verifiers_version")
                record["loader_mode"] = rollout.metadata.get("loader_mode")
                record["env_class"] = rollout.metadata.get("env_class")
                record["rewards_scripted"].append(
                    {
                        "task_index": idx,
                        "reward": grade.score,
                        "raw_reward": rollout.metadata.get("raw_reward"),
                        "turns": rollout.turns,
                        "tool_calls": rollout.metadata.get("tool_calls_count", 0),
                    }
                )
                record["tasks_run"] += 1

            # Wrong-answer control on task 0
            wrong_policy = _ScriptedSmokePolicy(target.strategy, wrong_control=True)
            ctrl_task = TaskSpec(
                task_id=f"{target.slug}:wrong_ctrl",
                family=adapter.family,
                prompt="",
                metadata={"task_index": 0},
            )
            ctrl_rollout = await adapter.rollout(ctrl_task, wrong_policy, ctx)
            ctrl_grade = await adapter.grade(ctrl_task, ctrl_rollout, ctx)
            record["reward_wrong_control"] = ctrl_grade.score

            # Optional bounded live SayGM check (tool_test & reverse_text only, <=30 total reqs)
            if (
                saygm_client is not None
                and saygm_budget["remaining"] > 0
                and target.strategy in ("tool_test", "reverse_text")
            ):
                try:
                    live_task = TaskSpec(
                        task_id=f"{target.slug}:saygm_live",
                        family=adapter.family,
                        prompt="",
                        metadata={"task_index": 0, "max_tokens": 256},
                    )
                    live_rollout = await adapter.rollout(live_task, saygm_client, ctx)
                    live_grade = await adapter.grade(live_task, live_rollout, ctx)
                    saygm_budget["remaining"] -= max(1, live_rollout.turns)
                    record["saygm_check"] = {
                        "status": live_rollout.status,
                        "reward": live_grade.score,
                        "turns": live_rollout.turns,
                        "tool_calls": live_rollout.metadata.get("tool_calls_count", 0),
                        "error": live_rollout.error,
                    }
                except Exception as exc:
                    record["saygm_check"] = {"status": "skipped_error", "error": str(exc)[:200]}

            record["status"] = "ok"
        finally:
            await adapter.close()
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"

    record["wall_s"] = round(time.monotonic() - t0, 2)
    return record


async def _main(args: argparse.Namespace) -> int:
    artifacts_dir = _TSARENA_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_path = artifacts_dir / "verifiers_smoke_report.json"

    selected = select_targets(args.only, allow_excluded=getattr(args, "allow_excluded", False))

    saygm_client: VLLMPolicyClient | None = None
    if args.with_saygm:
        saygm_client = VLLMPolicyClient(
            "http://127.0.0.1:38888/v1",
            model="gpt-6.3-astra",
            timeout_s=20.0,
            max_retries=1,
        )
    saygm_budget = {"remaining": min(30, int(args.max_saygm_requests))}

    work_root = Path(tempfile.mkdtemp(prefix="tsarena_vf_smoke_"))
    results: list[dict[str, Any]] = []
    cleanup_stats: dict[str, int] = {}
    try:
        for target in selected:
            print(f"=== Smoke: {target.slug} (verifiers=={target.verifiers_pin}) ===", flush=True)
            rec = await _run_target(
                target,
                num_tasks=args.tasks,
                work_root=work_root,
                saygm_client=saygm_client,
                saygm_budget=saygm_budget,
            )
            results.append(rec)
            print(
                f"  status={rec['status']} vf={rec['verifiers_version']} "
                f"loader={rec['loader_mode']} tasks={rec['tasks_run']} "
                f"wrong_ctrl={rec['reward_wrong_control']} wall={rec['wall_s']}s",
                flush=True,
            )
            if rec.get("error"):
                print(f"  error={rec['error'][:300]}", flush=True)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
        if not args.keep_images:
            cleanup_stats = _cleanup_smoke_docker()

    payload = {
        "results": results,
        "cleanup": cleanup_stats,
    }
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nReport written to {report_path}")
    print(f"Docker cleanup: {cleanup_stats}")
    return 0 if all(r["status"] == "ok" for r in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real Tier 1 Prime Hub envs in Docker --network=none")
    parser.add_argument("--tasks", type=int, default=3, help="Number of tasks per env (default: 3)")
    parser.add_argument("--only", nargs="*", help="Filter env slugs by substring")
    parser.add_argument("--with-saygm", action="store_true", help="Also run bounded SayGM proxy check (<=30 reqs)")
    parser.add_argument("--max-saygm-requests", type=int, default=10, help="Max SayGM requests (capped at 30)")
    parser.add_argument("--keep-images", action="store_true", help="Skip docker rmi cleanup")
    parser.add_argument(
        "--allow-excluded",
        action="store_true",
        help="Allow running env slugs listed in EXCLUDED_ENV_SLUGS",
    )
    args = parser.parse_args()
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
