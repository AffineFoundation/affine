# Mock SN120 End-to-End Subnet & Multi-Category Eval Framework

This document describes the CPU-only, deterministic, fault-tolerant mock SN120 subnet (`tsarena.mock_subnet`) and pluggable multi-category evaluation environment framework (`tsarena.envs`).

All simulations run in-process over `asyncio` with a seeded RNG and a discrete-event virtual clock (`SimClock`) — no network calls, no GPU, no cloud/Lium/R2 dependencies, and no wall-clock sleeps.

## Architecture

```text
MockChainQueue (2–6/hr, 1/reg/hotkey, SHA-256 dedupe, corruption rejection)
       │
       ▼  snapshot eligible seats at epoch open
EpochController (bounded worker pool, atomic versioned JSON checkpoints, stall trim 30m,
                 seat timeout 200m, auto-close, idempotent checkpoint resume)
  ├── TaskGeneratorService (continuous background task gen + validation on low-priority generator lane)
  │     └── pushes epoch manifest (required_now / required_next) + grading pre_create via FleetManifestProtocol
  ├── MockEvalCluster (2× 8×B300 boxes, 1/M LoRA sharding, L_max=8/GPU, sticky rollout routing,
  │                    engine crash/restart retry on same box, sleep_reload king swap ~21.8s)
  ├── MockSandboxFleet (SandboxFleetProtocol + FleetManifestProtocol: cache-first routing, 2-replica HRW,
  │                     minimum-movement delta pre-pull + retired-image GC, degraded create-rate curve,
  │                     dedicated grading pods, eval>generator preemption, peak & leak accounting)
  ├── EnvRegistry (14 built-in EnvAdapter families + synthetic 50+ family factory:
  │                swe, terminal, primerl, web_browse, math, code, ifeval, long_context_qa,
  │                sql_data, llm_judge, translation, safety, structured_output, tool_use)
  │     └── JudgePool (concurrency cap, exp backoff + jitter, per-call timeout, circuit breaker,
  │                    pairwise A/B position-bias swap, structured JSONL audit trail)
  ├── Common-task cohort scoring (score_mixed_cohort: per-family z-score/rank/raw normalization + weighted sum)
  ├── Speculative top-2 crown handoff (stage top 2, commit winner via sleep_reload)
  └── KingLedger (5-epoch emission hold window, overlapping holds, exact expiry at epoch+5, NO crown bar)
```

### Key Fault-Tolerance Invariants

1. **Zero false disqualifications**: Infrastructure failures (`SandboxLost`, `PreemptedError`, container OOM/hang, exhausted judge retries) return `Grade(score=None, status="infra_error")`, never `0.0`.
2. **Common-task scoring**: `score_mixed_cohort` restricts each family to tasks where every eligible seat completed with `status == "ok"`, so infra-dropped tasks never bias any seat.
3. **Strict 1:1 fault accounting**: Every injected fault receives a unique `fault_id` and transitions to **exactly one** terminal outcome in `{recovered, absorbed_infra_error, rejected_at_validation, trimmed}`. `injected == sum(outcomes)` and `unaccounted == 0` hold per fault type and in aggregate. Retry counts are reported separately in `retries`.
4. **Command-log replay + turn-0 fallback**: Containerized agentic envs (`SWEEnv`, `TerminalEnv`, `PrimeRLEnv`, `WebBrowseEnv`) record every executed tool command; on `SandboxLost`/`PreemptedError`, they acquire a fresh sandbox and replay `command_log` (bounded retries) before falling back to a turn-0 restart.
5. **Separate grading container**: Agentic `grade()` always acquires a fresh container on the dedicated `grading` lane.
6. **Cancellation-safe container accounting**: Every `acquire()` and replay path releases handles on `BaseException` (including `asyncio.CancelledError`), guaranteeing `leaked_containers == 0` even after mid-epoch crashes or stall trimming.
7. **Atomic checkpoint + idempotent resume**: `EpochController` writes versioned JSON checkpoints via `tmp` + `fsync` + `os.replace` at `OPENED`, `EVAL_PROGRESS`, `GRADED`, `SCORED`, and `CLOSED`. A fresh controller resuming from a checkpoint skips already-completed `(seat_id, task_id)` pairs without double counting.

## File Layout

```text
tsarena/
├── MOCK_SUBNET.md
├── pytest.ini
├── tsarena/
│   ├── envs/
│   │   ├── __init__.py            # Exports & auto-registers all 14 built-in families
│   │   ├── fleet_protocol.py      # SandboxFleetProtocol, FleetManifestProtocol, local handle/error mirrors
│   │   ├── base.py                # TaskSpec, Rollout, Grade, PolicyClientProtocol, EvalContext, EnvAdapter, EnvRegistry
│   │   ├── agentic.py             # SWEEnv, TerminalEnv, PrimeRLEnv (multi-turn replay + grading container)
│   │   ├── verifiers.py           # MathEnv, CodeVerifierEnv, IFEvalEnv
│   │   ├── judge.py               # JudgePool, MockJudgeBackend, LLMJudgeEnv (rubric/pairwise/multi_sample)
│   │   ├── extra.py               # StructuredOutputEnv, ToolUseEnv
│   │   ├── extended.py            # LongContextQAEnv, TranslationJudgeEnv, SafetyJudgeEnv, SQLDataVerifierEnv,
│   │   │                          # WebBrowseEnv, register_synthetic_families (50+ family stress factory)
│   │   └── mixing.py              # FamilyMixConfig, score_mixed_cohort (common tasks + zscore/rank/raw)
│   └── mock_subnet/
│       ├── __init__.py
│       ├── clock.py               # Deterministic discrete-event SimClock
│       ├── chaos.py               # ChaosConfig (off/heavy/extreme), FaultInjector (1:1 fault_id accounting)
│       ├── submissions.py         # QualityProfile, SyntheticLoRABundle, MockChainQueue, KingLedger
│       ├── mock_fleet.py          # MockSandboxFleet (SandboxFleetProtocol + FleetManifestProtocol)
│       ├── cluster.py             # MockEvalCluster (2×8×B300, 1/M sharding, sticky routing, sleep_reload)
│       ├── generator.py           # TaskGeneratorService (background pool + manifest push across all families)
│       ├── orchestrator.py        # EpochController (bounded worker pool, stall trim, timeout, checkpoint/resume)
│       └── soak.py                # Multi-epoch soak CLI (default & scale profiles) + close-race study
└── tests/
    ├── test_envs_protocol_and_registry.py
    ├── test_envs_families.py
    ├── test_envs_judge.py
    ├── test_mock_subnet_submissions.py
    ├── test_mock_subnet_fleet_and_cluster.py
    ├── test_mock_subnet_orchestrator.py
    ├── test_mock_subnet_soak.py
    ├── test_mock_subnet_crown_races.py
    └── test_mock_subnet_scale.py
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

## Fault Model & 1:1 Accounting

`FaultInjector` (`tsarena.mock_subnet.chaos`) injects 10 seeded fault types. Every injected fault receives a unique `fault_id` and resolves to exactly one terminal outcome:
- `recovered`: Retry/replay/restart/checkpoint-resume succeeded cleanly.
- `absorbed_infra_error`: Bounded retries exhausted -> task recorded `status="infra_error"` and dropped from the common task set (zero seat penalty).
- `rejected_at_validation`: Corrupted or byte-identical duplicate submission rejected cleanly at `MockChainQueue.submit()`.
- `trimmed`: In-flight fault cancelled when a stalling seat was trimmed or mid-epoch crash aborted an in-flight worker.

Modes:
- `off`: No faults injected.
- `heavy`: Realistic chaos with guaranteed `corrupted_lora` and `duplicate_hotkey` every epoch plus pod kills, OOMs, hangs, engine restarts, judge 500s/timeouts, and 50% mid-epoch orchestrator crashes.
- `extreme`: High fault rates + tighter retry caps designed to exhaust retries on a subset of tasks and exercise `absorbed_infra_error` common-task exclusion.

## Measured Mock Soak Metrics

All tables below are **measured in mock soak** via:

```sh
cd tsarena
python -m tsarena.mock_subnet.soak --profile <default|scale> --epochs <N> --seed <S> --chaos <off|heavy|extreme> --out <DIR>
```

### 1. Default Profile (14 families, 36 tasks/epoch, 10 consecutive epochs × seeds 1..5)

| Chaos | Seed | Epochs | Crown Acc | Inj | Rec | Abs Infra | Rej Val | Trim | Unacc | Retries | Resumes | Peak Ctrs | Cache Hit | False DQs | Leaked | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` | 1–5 (each) | 10/10 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 21 | 0.990 | 0 | 0 | 0.41 |
| `heavy` | 1 | 10/10 | 1.000 | 501 | 437 | 0 | 20 | 44 | 0 | 667 | 9 | 21 | 0.989 | 0 | 0 | 0.51 |
| `heavy` | 2 | 10/10 | 1.000 | 515 | 445 | 0 | 20 | 50 | 0 | 654 | 6 | 21 | 0.989 | 0 | 0 | 0.49 |
| `heavy` | 3 | 10/10 | 1.000 | 465 | 427 | 8 | 20 | 10 | 0 | 628 | 3 | 21 | 0.989 | 0 | 0 | 0.48 |
| `heavy` | 4 | 10/10 | 1.000 | 487 | 436 | 0 | 20 | 31 | 0 | 677 | 5 | 21 | 0.989 | 0 | 0 | 0.49 |
| `heavy` | 5 | 10/10 | 1.000 | 516 | 462 | 0 | 20 | 34 | 0 | 704 | 6 | 21 | 0.989 | 0 | 0 | 0.50 |
| `extreme` | 1 | 10/10 | 1.000 | 1080 | 309 | 716 | 20 | 35 | 0 | 829 | 7 | 21 | 0.986 | 0 | 0 | 0.49 |
| `extreme` | 2 | 10/10 | 1.000 | 948 | 261 | 647 | 20 | 20 | 0 | 835 | 4 | 21 | 0.985 | 0 | 0 | 0.48 |
| `extreme` | 3 | 10/10 | 1.000 | 1079 | 325 | 719 | 20 | 15 | 0 | 855 | 4 | 21 | 0.987 | 0 | 0 | 0.47 |
| `extreme` | 4 | 10/10 | 1.000 | 1083 | 330 | 692 | 20 | 41 | 0 | 849 | 8 | 21 | 0.988 | 0 | 0 | 0.50 |
| `extreme` | 5 | 10/10 | 1.000 | 1082 | 324 | 721 | 20 | 17 | 0 | 869 | 3 | 21 | 0.987 | 0 | 0 | 0.47 |

### 2. Scale Profile (32 seats/epoch, 14 families, 1,050 tasks/epoch = 33,600 rollouts/epoch, 2 epochs)

| Chaos | Seed | Epochs | Crown Acc | Inj | Rec | Abs Infra | Rej Val | Trim | Unacc | Retries | Resumes | Peak Ctrs | Cache Hit | False DQs | Leaked | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` | 1 | 2/2 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 257 | 1.000 | 0 | 0 | 7.57 |
| `off` | 2 | 2/2 | 1.000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 257 | 1.000 | 0 | 0 | 7.60 |
| `heavy` | 1 | 2/2 | 1.000 | 25166 | 24556 | 520 | 4 | 86 | 0 | 71342 | 2 | 257 | 0.999 | 0 | 0 | 11.94 |
| `heavy` | 2 | 2/2 | 1.000 | 26258 | 25425 | 780 | 4 | 49 | 0 | 76843 | 1 | 257 | 0.999 | 0 | 0 | 11.59 |

### 3. Per-Fault-Type 1:1 Outcome Table (Measured in Mock Soak, Seed 1)

| Fault Type | `heavy` (10 ep) Inj / Rec / Abs / Rej / Trim | `extreme` (10 ep) Inj / Rec / Abs / Rej / Trim | `scale heavy` (2 ep) Inj / Rec / Abs / Rej / Trim | Unacc |
|---|---:|---:|---:|---:|
| `sandbox_pod_kill_rollout` | 127 / 115 / 0 / 0 / 12 | 366 / 49 / 308 / 0 / 9 | 7433 / 7165 / 241 / 0 / 27 | 0 |
| `sandbox_pod_kill_grading` | 28 / 28 / 0 / 0 / 0 | 56 / 22 / 34 / 0 / 0 | 1384 / 1374 / 10 / 0 / 0 | 0 |
| `container_oom` | 109 / 100 / 0 / 0 / 9 | 159 / 20 / 135 / 0 / 4 | 5375 / 5212 / 152 / 0 / 11 | 0 |
| `container_hang` | 71 / 64 / 0 / 0 / 7 | 126 / 17 / 106 / 0 / 3 | 3954 / 3838 / 102 / 0 / 14 | 0 |
| `vllm_engine_restart` | 65 / 49 / 0 / 0 / 16 | 121 / 102 / 0 / 0 / 19 | 3414 / 3380 / 0 / 0 / 34 | 0 |
| `judge_http_500` | 54 / 54 / 0 / 0 / 0 | 159 / 67 / 92 / 0 / 0 | 2432 / 2422 / 10 / 0 / 0 | 0 |
| `judge_timeout` | 18 / 18 / 0 / 0 / 0 | 66 / 25 / 41 / 0 / 0 | 1168 / 1163 / 5 / 0 / 0 | 0 |
| `corrupted_lora` | 10 / 0 / 0 / 10 / 0 | 10 / 0 / 0 / 10 / 0 | 2 / 0 / 0 / 2 / 0 | 0 |
| `duplicate_hotkey` | 10 / 0 / 0 / 10 / 0 | 10 / 0 / 0 / 10 / 0 | 2 / 0 / 0 / 2 / 0 | 0 |
| `orchestrator_crash` | 9 / 9 / 0 / 0 / 0 | 7 / 7 / 0 / 0 / 0 | 2 / 2 / 0 / 0 / 0 | 0 |
| **TOTAL** | **501 / 437 / 0 / 20 / 44** | **1080 / 309 / 716 / 20 / 35** | **25166 / 24556 / 520 / 4 / 86** | **0** |

### 4. Close-Race Crown Accuracy by Gap (Measured in Mock Soak, 200 Tasks/Epoch, 20 Seeds)

Challenger at `0.65 + gap` vs 3 peers at `0.65` across 4 families (`swe`, `math`, `code`, `llm_judge`, 50 tasks/family). Measured score margin std against max-of-3 peers is `~0.042`; the derived `>= 2.5σ` separation threshold is `gap >= 0.15` (`0.1097 / 0.0362 = 3.03σ`).

| Quality Gap | Clean Acc (20 seeds) | Clean Margin Mean ± Std | Heavy Acc (20 seeds) | Heavy Margin Mean ± Std | Chaos == Clean Seat |
|---:|---:|---:|---:|---:|---:|
| `0.01` | 0.30 | −0.0210 ± 0.0426 | 0.30 | −0.0205 ± 0.0426 | 1.00 |
| `0.02` | 0.45 | −0.0094 ± 0.0445 | 0.45 | −0.0089 ± 0.0445 | 1.00 |
| `0.05` | 0.75 | +0.0192 ± 0.0460 | 0.75 | +0.0197 ± 0.0460 | 1.00 |
| `0.10` | 0.90 | +0.0657 ± 0.0417 | 0.90 | +0.0662 ± 0.0419 | 1.00 |
| `0.15` | **1.00** | **+0.1097 ± 0.0362** | **1.00** | **+0.1102 ± 0.0363** | **1.00** |
