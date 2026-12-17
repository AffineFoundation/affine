# Mock SN120 End-to-End Subnet & Multi-Category Eval Framework

This document describes the CPU-only, deterministic, fault-tolerant mock SN120 subnet (`tsarena.mock_subnet`) and pluggable multi-category evaluation environment framework (`tsarena.envs`).

All simulations run in-process over `asyncio` with a seeded RNG and a discrete-event virtual clock (`SimClock`) — no network calls, no GPU, no cloud/Lium/R2 dependencies, and no wall-clock sleeps.

## Architecture

```text
MockChainQueue (2–6/hr, 1/reg/hotkey, SHA-256 dedupe, corruption rejection)
       │
       ▼  snapshot eligible seats at epoch open
EpochController (atomic versioned JSON checkpoints, stall trim 30m, seat timeout 200m, auto-close)
  ├── TaskGeneratorService (continuous background task gen + validation on low-priority generator lane)
  │     └── pushes epoch manifest (required_now / required_next) + grading pre_create via FleetManifestProtocol
  ├── MockEvalCluster (2× 8×B300 boxes, 1/M LoRA sharding, L_max=8/GPU, sticky rollout routing,
  │                    engine crash/restart retry on same box, sleep_reload king swap ~21.8s)
  ├── MockSandboxFleet (SandboxFleetProtocol + FleetManifestProtocol: cache-first routing, 2-replica HRW,
  │                     minimum-movement delta pre-pull + retired-image GC, degraded create-rate curve,
  │                     dedicated grading pods, eval>generator preemption, leak accounting)
  ├── EnvRegistry (9 pluggable EnvAdapter families: swe, terminal, primerl, math, code, ifeval,
  │                llm_judge, structured_output, tool_use)
  │     └── JudgePool (concurrency cap, exp backoff + jitter, per-call timeout, circuit breaker,
  │                    pairwise A/B position-bias swap, structured JSONL audit trail)
  ├── Common-task cohort scoring (score_mixed_cohort: per-family z-score/rank normalization + weighted sum)
  ├── Speculative top-2 crown handoff (stage top 2, commit winner via sleep_reload)
  └── KingLedger (5-epoch emission hold window, NO crown bar)
```

### Key Fault-Tolerance Invariants

1. **Zero false disqualifications**: Infrastructure failures (`SandboxLost`, `PreemptedError`, container OOM/hang, exhausted judge retries) return `Grade(score=None, status="infra_error")`, never `0.0`.
2. **Common-task scoring**: `score_mixed_cohort` restricts each family to tasks where every eligible seat completed with `status == "ok"`, so infra-dropped tasks never bias any seat.
3. **Command-log replay + turn-0 fallback**: Containerized agentic envs (`SWEEnv`, `TerminalEnv`, `PrimeRLEnv`) record every executed tool command; on `SandboxLost`/`PreemptedError`, they acquire a fresh sandbox and replay `command_log` (bounded retries) before falling back to a turn-0 restart.
4. **Separate grading container**: Agentic `grade()` always acquires a fresh container on the dedicated `grading` lane.
5. **Cancellation-safe container accounting**: Every `acquire()` and replay path releases handles on `BaseException` (including `asyncio.CancelledError`), guaranteeing `leaked_containers == 0` even after mid-epoch crashes or stall trimming.
6. **Atomic checkpoint + idempotent resume**: `EpochController` writes versioned JSON checkpoints via `tmp` + `fsync` + `os.replace` at `OPENED`, `EVAL_PROGRESS`, `GRADED`, `SCORED`, and `CLOSED`. A fresh controller resuming from a checkpoint skips already-completed `(seat_id, task_id)` pairs without double counting.

## File Layout

```text
tsarena/
├── MOCK_SUBNET.md
├── tsarena/
│   ├── envs/
│   │   ├── __init__.py            # Exports & auto-registers built-in families
│   │   ├── fleet_protocol.py      # SandboxFleetProtocol, FleetManifestProtocol, local handle/error mirrors
│   │   ├── base.py                # TaskSpec, Rollout, Grade, PolicyClientProtocol, EvalContext, EnvAdapter, EnvRegistry
│   │   ├── agentic.py             # SWEEnv, TerminalEnv, PrimeRLEnv (multi-turn replay + grading container)
│   │   ├── verifiers.py           # MathEnv, CodeVerifierEnv, IFEvalEnv
│   │   ├── judge.py               # JudgePool, MockJudgeBackend, LLMJudgeEnv (rubric/pairwise/multi_sample)
│   │   ├── extra.py               # StructuredOutputEnv, ToolUseEnv
│   │   └── mixing.py              # FamilyMixConfig, score_mixed_cohort (common tasks + zscore/rank/raw)
│   └── mock_subnet/
│       ├── __init__.py
│       ├── clock.py               # Deterministic discrete-event SimClock
│       ├── chaos.py               # ChaosConfig, FaultInjector (10 fault types, inject/recover counters)
│       ├── submissions.py         # QualityProfile, SyntheticLoRABundle, MockChainQueue, KingLedger
│       ├── mock_fleet.py          # MockSandboxFleet (implements SandboxFleetProtocol + FleetManifestProtocol)
│       ├── cluster.py             # MockEvalCluster (2×8×B300, 1/M sharding, sticky routing, sleep_reload)
│       ├── generator.py           # TaskGeneratorService (background pool + manifest push)
│       ├── orchestrator.py        # EpochController (stall trim, timeout, common-task scoring, checkpoint/resume)
│       └── soak.py                # Multi-epoch soak runner & CLI
└── tests/
    ├── test_envs_protocol_and_registry.py
    ├── test_envs_families.py
    ├── test_envs_judge.py
    ├── test_mock_subnet_submissions.py
    ├── test_mock_subnet_fleet_and_cluster.py
    ├── test_mock_subnet_orchestrator.py
    └── test_mock_subnet_soak.py
```

## How to Add a New Env Family

Adding a new evaluation category requires one file implementing `EnvAdapter` and decorated with `@register_env("my_family")`:

```python
from tsarena.envs.base import EvalContext, Grade, PolicyClientProtocol, Rollout, TaskSpec, register_env

@register_env("my_family")
class MyFamilyEnv:
    family = "my_family"

    def resource_profile(self) -> dict:
        return {"gpu_tokens_est": 1024, "sandbox_needed": False, "judge_calls": 0, "cpu_s": 0.1}

    def image_requirements(self, task: TaskSpec) -> list[str]:
        return list(task.images)

    async def rollout(self, task: TaskSpec, policy_client: PolicyClientProtocol, ctx: EvalContext) -> Rollout:
        resp = await policy_client.generate(
            ctx.seat_id, task.prompt, rollout_id=f"{ctx.epoch_id}:{ctx.seat_id}:{task.task_id}", family=self.family
        )
        return Rollout(task_id=task.task_id, family=self.family, seat_id=ctx.seat_id, output=resp.text)

    async def grade(self, task: TaskSpec, rollout: Rollout, ctx: EvalContext) -> Grade:
        if rollout.status != "ok":
            return Grade(task_id=task.task_id, family=self.family, seat_id=rollout.seat_id, score=None, status="infra_error")
        score = 1.0 if str(task.expected) in rollout.output else 0.0
        return Grade(task_id=task.task_id, family=self.family, seat_id=rollout.seat_id, score=score, status="ok")
```

Import the module in `tsarena/tsarena/envs/__init__.py` (or before epoch start) and add `"my_family"` to `FamilyMixConfig.weights` and `FamilyMixConfig.tasks_per_family`.

## Integration Seams (Real AFF-221 Fleet & Real 2×8×B300 Eval Boxes)

| Seam | Protocol / Interface | Mock Implementation | Real Production Drop-In |
|---|---|---|---|
| Sandbox execution & leasing | `tsarena.envs.fleet_protocol.SandboxFleetProtocol` | `MockSandboxFleet` | AFF-221 `tsarena.sandbox_fleet.client.SandboxFleetClient` (`acquire`, `exec`, `release`, `sandbox`, `ensure_capacity`, `status`) |
| Manifest pre-pull & warm grading | `FleetManifestProtocol` (optional, checked via `hasattr`) | `MockSandboxFleet.push_manifest` / `pre_create` | Thin adapter mapping `push_manifest` -> `SandboxFleetClient.apply_manifest` and `pre_create` -> `schedule_warm` |
| Multi-LoRA inference & king swap | `PolicyClientProtocol` (`generate`) + `load_epoch_seats` / `sleep_reload_king` | `MockEvalCluster` | Real 2×8×B300 vLLM multi-LoRA boxes (`eval_dispatch.py` + `tsarena.pipeline.handoff.swap_king(..., method="sleep_reload")`) |
| LLM-as-a-judge backend | `JudgeBackendProtocol` (`evaluate`) | `MockJudgeBackend` | Async HTTP client calling judge model endpoint inside `JudgePool` |
| Chain intake & king ledger | `MockChainQueue` / `KingLedger` | In-memory synthetic queue & 5-epoch hold ledger | Bittensor SN120 chain commitment reader + R2 write-once `crown.json` publisher (`tsarena.multibox`) |

## Fault Model

`FaultInjector` (`tsarena.mock_subnet.chaos`) injects 10 seeded fault types with independent injection and recovery accounting:

1. `sandbox_pod_kill_rollout`: Abrupt eval pod loss during multi-turn rollout -> `SandboxLost` -> command-log replay on fresh sandbox, falling back to turn-0 restart.
2. `sandbox_pod_kill_grading`: Abrupt grading pod loss during `grade()` -> `SandboxLost` -> retry on healthy grading pod; if exhausted, `status="infra_error"` (never `0.0`).
3. `container_oom`: Container exits with code `137` -> treated as `SandboxLost` and retried.
4. `container_hang`: Container exec hits timeout (`timed_out=True`) -> treated as `SandboxLost` and retried.
5. `vllm_engine_restart`: Eval GPU engine crashes & restarts (`12.0 s` sim-time) -> in-flight rollout waits and retries on the **same** box/engine (sticky routing preserved).
6. `judge_http_500`: Transient judge HTTP 500 -> `JudgePool` retries with exponential backoff + seeded jitter; circuit breaker guards sustained outages.
7. `judge_timeout`: Judge call exceeds `call_timeout_s` -> `JudgeTimeoutError` -> retried; exhausted returns `infra_error`.
8. `corrupted_lora`: Bad SHA-256 checksum, truncated blob, or invalid rank -> rejected cleanly at `MockChainQueue.submit()`.
9. `duplicate_hotkey`: Byte-identical LoRA blob submitted under a later hotkey -> excluded on blob hash (earliest-queued wins).
10. `orchestrator_crash`: Abrupt mid-epoch `OrchestratorCrashError` -> all in-flight tasks cancelled (zero leaked containers), durable atomic checkpoint written, fresh `EpochController` resumes idempotently via `resume_from_checkpoint()`.

## Measured Mock Soak Metrics

All metrics below are **measured in mock soak** via:

```sh
cd tsarena
python -m tsarena.mock_subnet.soak --epochs 10 --seed <S> --chaos <off|heavy> --out <DIR>
```

Each run executes 10 consecutive epochs across all 9 families (`swe`, `terminal`, `primerl`, `math`, `code`, `ifeval`, `llm_judge`, `structured_output`, `tool_use`) with 4–5 seats/epoch (including alternating stalling seats) and continuous background task generation.

| Mode | Seed | Epochs | Crown Acc | Faults Inj | Faults Rec | Ckpt Resumes | Pod Kills | Eng Restarts | Cache Hits (Warm) | Cold Pulls | False DQs | Leaked Ctrs | Unhandled | Sim Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` | 1 | 10/10 | 1.000 (10/10) | 0 | 0 | 0 | 0 | 0 | 852 (124) | 9 | 0 | 0 | 0 | 9345.5 |
| `off` | 2 | 10/10 | 1.000 (10/10) | 0 | 0 | 0 | 0 | 0 | 852 (124) | 9 | 0 | 0 | 0 | 9345.5 |
| `off` | 3 | 10/10 | 1.000 (10/10) | 0 | 0 | 0 | 0 | 0 | 852 (124) | 9 | 0 | 0 | 0 | 9345.5 |
| `off` | 4 | 10/10 | 1.000 (10/10) | 0 | 0 | 0 | 0 | 0 | 852 (124) | 9 | 0 | 0 | 0 | 9345.5 |
| `off` | 5 | 10/10 | 1.000 (10/10) | 0 | 0 | 0 | 0 | 0 | 852 (124) | 9 | 0 | 0 | 0 | 9345.5 |
| `heavy` | 1 | 10/10 | 1.000 (10/10) | 375 | 511 | 7 | 124 | 57 | 1378 (92) | 16 | 0 | 0 | 0 | 9520.1 |
| `heavy` | 2 | 10/10 | 1.000 (10/10) | 381 | 481 | 6 | 128 | 66 | 1357 (103) | 16 | 0 | 0 | 0 | 9505.1 |
| `heavy` | 3 | 10/10 | 1.000 (10/10) | 352 | 500 | 6 | 135 | 41 | 1361 (102) | 16 | 0 | 0 | 0 | 9492.1 |
| `heavy` | 4 | 10/10 | 1.000 (10/10) | 342 | 494 | 5 | 132 | 42 | 1332 (97) | 16 | 0 | 0 | 0 | 9495.0 |
| `heavy` | 5 | 10/10 | 1.000 (10/10) | 379 | 484 | 8 | 119 | 55 | 1365 (94) | 19 | 0 | 0 | 0 | 9512.1 |

*(Note: `Faults Rec` can exceed `Faults Inj` in heavy chaos because a single pod kill invalidates multiple concurrently active containers on that pod, each of which independently replays/recovers.)*
