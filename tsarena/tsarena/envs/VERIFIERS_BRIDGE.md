# VerifiersBridgeAdapter (Tier 1 Prime Intellect Hub Envs)

`VerifiersBridgeAdapter` runs pinned Tier 1 Prime Intellect `verifiers` Hub environments
(pure Python + dataset: `SingleTurnEnv`, `MultiTurnEnv`, `ToolEnv`, `StatefulToolEnv`,
custom `Environment` subclasses, and `verifiers.v1` single-agent `Taskset`s) inside
tsarena's `EnvAdapter` protocol (`rollout` / `grade`) with zero per-env code.

## Architecture

```
+------------------------------------------------------------------------------+
|  tsarena Orchestrator / EpochController / Eval Server (Trusted Host)         |
|                                                                              |
|  +-----------------------+    +-------------------------+                    |
|  | VerifiersBridgeAdapter|--->| ChatPolicyClientProtocol|--> VLLMPolicyClient|
|  | (EnvAdapter protocol) |    | (PromptToChat adapter)  |    (LoRA + tools)  |
|  +-----------+-----------+    +-------------------------+                    |
|              |                                                               |
|              |  newline-delimited JSON-RPC 2.0 (stdin/stdout)                |
|              |  <-- reverse-RPC "judge" --> JudgePoolRedirectHandler         |
|              |                                 -> JudgePool (pinned model,   |
|              |                                    A/B swap, breaker, JSONL)  |
|              v                                                               |
|  +-----------------------+                                                   |
|  | ContainerTransport    |  docker run --network=none --cap-drop=ALL         |
|  | (or SubprocessTransp. |  --security-opt=no-new-privileges --read-only     |
|  |  for mock CPU tests)  |  --tmpfs /tmp --pids-limit --memory --cpus        |
|  +-----------+-----------+  --user 1000:1000  (ZERO host mounts / secrets)   |
+--------------|---------------------------------------------------------------+
               |
               v
+------------------------------------------------------------------------------+
|  Isolated Env Container (Untrusted Hub Package Code)                         |
|                                                                              |
|  /opt/tsarena/verifiers_worker.py (stdlib + verifiers ONLY, zero tsarena)    |
|    - loader_mode=auto: detects legacy (0.1.x) vs v1 (0.4.x / 0.5+)           |
|    - ReverseRPCJudgeClient: patches JudgeRubric -> reverse-RPC "judge"       |
|    - Read-only /opt/tsarena/hf_cache symlinked into writable /tmp overlay    |
|    - HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1, TRANSFORMERS_OFFLINE=1         |
|    - stdout: strictly JSON-RPC 2.0 frames | stderr: diagnostics only         |
+------------------------------------------------------------------------------+
```

## JSON-RPC 2.0 Protocol (v1.0)

Framing: newline-delimited JSON-RPC 2.0 over stdin/stdout, bounded by `max_line_bytes`
(default 8 MiB). Diagnostic output from the worker goes strictly to `stderr`.

### Orchestrator -> Worker Methods

| Method | Params | Result |
| --- | --- | --- |
| `init` (alias `load`) | `{env_id, package, env_args, loader_mode, eval_split, max_turns}` | `{protocol_version: "1.0", verifiers_version, loader_mode, env_class, dataset_size, max_turns, tools}` |
| `list_tasks` | `{offset, limit}` | `{total, tasks: [{index, id, ...}]}` |
| `reset` | `{task_index, seed, rollout_id}` | `{rollout_id, messages, tools, max_turns, info}` |
| `step` (alias `env_response`) | `{rollout_id, assistant_message: {role, content, tool_calls?}}` | `{messages: [...], done: bool, info}` |
| `score` | `{rollout_id}` | `{reward: float, metrics: {...}, info}` |
| `close` | `{}` | `{ok: true}` |

### Worker -> Orchestrator Reverse-RPC Methods

| Method | Params | Result |
| --- | --- | --- |
| `judge` | `{model, messages, mode?, candidate_a?, candidate_b?, kwargs?}` | `{content, score, raw_label, model, retries, swaps}` |

The orchestrator's `JudgePoolRedirectHandler` ignores any `model` requested by untrusted
env code and pins judging to `JudgeRedirectConfig.pinned_model` through tsarena's
`JudgePool` (with retries, circuit breaker, optional A/B pairwise swap, and JSONL audit log).

### Error & Recovery Semantics

- Per-call timeouts raise `WorkerTimeoutError`.
- Worker process death raises `WorkerCrashedError`; container death / docker CLI errors
  (`"is not running"`, `"No such container"`, `"is restarting"`, SIGKILL exit 137) map to
  the unified `SandboxLost` exception so kill-and-replay triggers cleanly.
- Oversized output frames, malformed JSON, or protocol version mismatches raise
  `WorkerProtocolError`.
- After `ctx.max_restart_retries` exhausted (or when `JudgePool`'s circuit breaker trips),
  `rollout()` returns `status="infra_error"` and `grade()` returns `score=None, status="infra_error"`
  so no miner seat is ever penalized with `0.0` for infrastructure faults.

## Security Model

1. **Zero host execution of untrusted packages**: Hub wheels/sdists are NEVER imported,
   unpacked, or pip-installed in the validator/orchestrator process or on the host.
2. **Hostile archive validation**: `validate_package_archive()` inspects tar/zip/wheel
   archives before Docker build and rejects symlinks (e.g. `-> /etc/passwd`), hardlinks,
   `..` path traversal, absolute paths, device/FIFO nodes, duplicate member names,
   oversized entries, and zip/tar compression bombs.
3. **Hardened runtime container**: `ContainerTransport` runs `docker run --network=none
   --cap-drop=ALL --security-opt=no-new-privileges --read-only --tmpfs /tmp
   --pids-limit=256 --memory=2g --cpus=2 --user 1000:1000` with zero host mounts and
   zero host secret env vars (`OPENAI_API_KEY`, `HF_TOKEN`, etc. explicitly rejected by
   `sanitize_worker_env` / `assert_clean_worker_env`).
4. **Offline execution**: HuggingFace datasets and env resources are pre-baked at build
   time (`HF_HOME=/opt/tsarena/hf_cache`), and runtime executes with `HF_HUB_OFFLINE=1`
   and `HF_DATASETS_OFFLINE=1`. Under `--read-only`, `verifiers_worker.py` symlinks the
   read-only cache files into writable `/tmp` so HuggingFace `.lock` files succeed with
   zero extra tmpfs memory.
5. **vLLM tool-calling flags**: When serving Qwen/Hermes LoRAs for `VLLMPolicyClient`,
   start vLLM with:
   ```bash
   vllm serve <base_model> --enable-lora --enable-auto-tool-choice --tool-call-parser hermes
   # (or --tool-call-parser qwen3 / qwen3_xml for Qwen3)
   ```

## How to Pin & Add a Tier 1 Env

Adding a new Tier 1 Hub env requires only a `VerifiersEnvSpec` (no per-env adapter code):

```python
from tsarena.envs import (
    ENV_REGISTRY,
    VerifiersBridgeAdapter,
    VerifiersEnvSpec,
    build_manifest,
    prepare_build_context,
    validate_package_archive,
)

spec = VerifiersEnvSpec(
    package="primeintellect/reverse-text",
    version="0.1.3",
    verifiers_pin="0.1.14",       # "0.1.14" for legacy 0.1.x, "0.5.1" for v1
    loader_mode="auto",           # "legacy" | "v1" | "auto"
    hf_datasets=(),               # optional extra HF datasets to pre-bake
    extra_pip=("datasets",),      # pinned extra dependencies
    resource_lane="cpu",
    env_args={},
    max_turns=1,
    family_name="verifiers_reverse_text",
)

# 1. Validate downloaded wheel/sdist bytes and build content-addressed image
validate_package_archive(archive_bytes)
manifest = build_manifest(
    spec,
    base_image_digest="sha256:...",
    package_filename="reverse_text-0.1.3-py3-none-any.whl",
    package_archive_bytes=archive_bytes,
)
prepare_build_context(
    manifest,
    build_dir,
    package_archive_bytes=archive_bytes,
    package_filename="reverse_text-0.1.3-py3-none-any.whl",
)
# docker build -t <manifest.image_tag> <build_dir>

# 2. Register into ENV_REGISTRY for EpochController / MockSubnetOrchestrator
pinned_spec = VerifiersEnvSpec(
    **{**spec.__dict__, "image": manifest.image_tag, "image_digest": manifest.manifest_sha256}
)
ENV_REGISTRY.register(
    pinned_spec.resolved_family,
    lambda: VerifiersBridgeAdapter(pinned_spec),
)
```

## What Tier 2 Still Needs

Tier 1 covers ~1,104 pure-Python + dataset Hub environments that run completely offline
under `--network=none`. Tier 2 environments (agentic SWE/terminal, browser, MCP, web
search, and multi-container harnesses) will require:

1. **PrimeSandbox -> SandboxFleet shim**: translate `verifiers`'s `PrimeSandbox` /
   `DockerRuntime` lifecycle calls (`create`, `exec`, `upload`, `download`, `destroy`)
   onto tsarena's `SandboxFleetProtocol` (HRW image-affinity routing, preemption,
   and `SandboxLost` kill-and-replay).
2. **In-sandbox model gateway**: local Unix-socket or loopback interception proxy inside
   the sandbox network namespace so autonomous CLI harnesses (e.g. OpenCode, mini-swe-agent,
   pi) can call the miner's pinned vLLM LoRA without ever receiving host network access
   or API keys.
3. **MCP server lifecycle & sandboxing**: sidecar/in-container MCP tool servers with
   strict stdio or loopback-only transport and deterministic teardown.
4. **Headless browser isolation**: dedicated Chromium/Playwright container profile with
   seccomp, memory/PID caps, and blocked private-IP egress (SSRF protection).
5. **Offline web corpus / replay proxy**: pinned WARC/search-index replay server for
   web-research benchmarks so evaluation remains deterministic, reproducible, and free
   of live-internet drift or prompt-injection exfiltration.
