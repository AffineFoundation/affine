"""Comprehensive CPU tests for VerifiersBridgeAdapter, chat+tools+vision policy,
exception alignment, JudgePool reverse-RPC redirect, pinned image builder,
hostile archive validator, and EpochController integration.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import random
import stat
import sys
import tarfile
import textwrap
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from tsarena.envs import (
    ENV_REGISTRY,
    AcquireTimeoutError,
    ArchiveValidationError,
    ChatPolicyClientProtocol,
    ChatToPromptPolicyAdapter,
    ContainerHardeningConfig,
    ContainerTransport,
    EvalContext,
    FamilyMixConfig,
    HTTPResponse,
    JudgeCircuitOpenError,
    JudgePool,
    JudgePoolConfig,
    JudgePoolRedirectHandler,
    JudgeRedirectConfig,
    MockJudgeBackend,
    PolicyClientProtocol,
    PolicyConnectionError,
    PolicyHTTPStatusError,
    PolicyResponse,
    PreemptedError,
    PromptToChatPolicyAdapter,
    SandboxFleetError,
    SandboxLost,
    SubprocessTransport,
    TaskSpec,
    ToolCall,
    VLLMPolicyClient,
    VerifiersBridgeAdapter,
    VerifiersEnvSpec,
    WorkerCrashedError,
    WorkerProtocolError,
    WorkerTimeoutError,
    assert_clean_worker_env,
    build_manifest,
    classify_container_lost_error,
    ensure_chat_policy,
    extract_validated_archive,
    parse_tool_calls_from_text,
    prepare_build_context,
    render_dockerfile,
    sanitize_worker_env,
    validate_package_archive,
)
from tsarena.envs import fleet_protocol as envs_fp
from tsarena.mock_subnet import (
    ChaosConfig,
    EpochConfig,
    EpochController,
    FaultInjector,
    KingLedger,
    MockEvalCluster,
    MockSandboxFleet,
    SimClock,
    TaskGeneratorService,
    generate_synthetic_lora,
    make_profile,
)
from tsarena.sandbox_fleet import client as sf_client
from tsarena.sandbox_fleet import router as sf_router
from tsarena.sandbox_fleet.router import FleetRouter, RouterConfig
from tsarena.sandbox_fleet.transport import TransportError


# ===========================================================================
# 1. Policy interface + backward compatibility + VLLMPolicyClient
# ===========================================================================
class _DummyPromptOnlyPolicy:
    """Legacy single-prompt policy matching existing tsarena callers."""

    def __init__(self, reply: str = "hello") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def generate(
        self,
        seat_id: str,
        prompt: str,
        *,
        rollout_id: str,
        family: str,
        turn: int = 0,
        max_tokens: int = 1024,
        metadata: Mapping[str, Any] | None = None,
    ) -> PolicyResponse:
        self.prompts.append(prompt)
        return PolicyResponse(text=self.reply, tokens=12, engine_id=f"mock:{seat_id}")


def test_policy_adapters_and_multimodal_backcompat() -> None:
    async def _run() -> None:
        prompt_policy = _DummyPromptOnlyPolicy(
            reply='Calling tool <tool_call>{"name": "add", "arguments": {"a": 2, "b": 3}}</tool_call>'
        )
        assert isinstance(prompt_policy, PolicyClientProtocol)
        assert not isinstance(prompt_policy, ChatPolicyClientProtocol)

        chat_wrapped = ensure_chat_policy(prompt_policy)
        assert isinstance(chat_wrapped, ChatPolicyClientProtocol)

        messages = [
            {"role": "system", "content": "Be helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "Add two numbers",
                    "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}},
                },
            }
        ]
        resp = await chat_wrapped.generate_chat(
            "seat-1",
            messages,
            rollout_id="r1",
            family="test",
            tools=tools,
            tool_choice="auto",
        )
        assert resp.finish_reason == "tool_calls"
        parsed = resp.parsed_tool_calls()
        assert len(parsed) == 1
        assert parsed[0].name == "add"
        assert json.loads(parsed[0].arguments) == {"a": 2, "b": 3}
        assert "[image:data_uri]" in prompt_policy.prompts[0]
        assert "[TOOLS: add]" in prompt_policy.prompts[0]

        # ChatToPromptPolicyAdapter round-trip
        prompt_wrapped = ChatToPromptPolicyAdapter(chat_wrapped, system_prompt="sys")
        assert isinstance(prompt_wrapped, PolicyClientProtocol)
        resp2 = await prompt_wrapped.generate("seat-1", "hi", rollout_id="r2", family="test")
        assert resp2.tokens == 12

    asyncio.run(_run())


def test_vllm_policy_client_tools_vision_fallback_retries_and_secret_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        monkeypatch.setenv("TSARENA_TEST_VLLM_KEY", "sk-secret-never-log-12345")
        seen_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        attempt_counter = {"n": 0}

        async def _fake_transport(
            url: str,
            headers: Mapping[str, str],
            body: bytes,
            timeout_s: float,
        ) -> HTTPResponse:
            attempt_counter["n"] += 1
            seen_requests.append((url, dict(headers), json.loads(body.decode("utf-8"))))
            if attempt_counter["n"] == 1:
                return HTTPResponse(status_code=429, body=b'{"error":"rate limited"}')
            if attempt_counter["n"] == 2:
                return HTTPResponse(status_code=503, body=b'{"error":"overloaded"}')
            payload = {
                "id": "chatcmpl-1",
                "model": "lora-seat-42",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": '{"q": "tsarena"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            }
            return HTTPResponse(status_code=200, body=json.dumps(payload).encode("utf-8"))

        client = VLLMPolicyClient(
            "http://127.0.0.1:9999/v1",
            model_resolver=lambda sid: f"lora-{sid}",
            api_key_env="TSARENA_TEST_VLLM_KEY",
            max_retries=3,
            base_backoff_s=0.001,
            max_backoff_s=0.005,
            transport=_fake_transport,
        )
        # API key must never appear in repr
        assert "sk-secret-never-log-12345" not in repr(client)

        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        resp = await client.generate_chat(
            "seat-42",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "https://example.invalid/img.png"}},
                    ],
                }
            ],
            rollout_id="r1",
            family="tool_env",
            tools=tools,
        )
        assert attempt_counter["n"] == 3  # retried 429 + 503 then succeeded
        assert seen_requests[0][0] == "http://127.0.0.1:9999/v1/chat/completions"
        assert seen_requests[0][1]["Authorization"] == "Bearer sk-secret-never-log-12345"
        assert seen_requests[0][2]["model"] == "lora-seat-42"
        assert seen_requests[0][2]["tool_choice"] == "auto"
        assert resp.tokens == 30
        assert resp.prompt_tokens == 20
        assert resp.completion_tokens == 10
        tcs = resp.parsed_tool_calls()
        assert len(tcs) == 1 and tcs[0].id == "call_abc" and tcs[0].name == "lookup"

        # 400 Bad Request must NOT be retried
        calls_400 = {"n": 0}

        async def _transport_400(url: str, headers: Mapping[str, str], body: bytes, timeout_s: float) -> HTTPResponse:
            calls_400["n"] += 1
            return HTTPResponse(status_code=400, body=b'{"error":"bad request"}')

        client_400 = VLLMPolicyClient(
            "http://127.0.0.1:9999",
            max_retries=3,
            base_backoff_s=0.001,
            transport=_transport_400,
        )
        with pytest.raises(PolicyHTTPStatusError) as exc_info:
            await client_400.generate("seat-1", "hi", rollout_id="r", family="f")
        assert exc_info.value.status_code == 400
        assert calls_400["n"] == 1

        # Text <tool_call> fallback parsing
        async def _transport_fallback(url: str, headers: Mapping[str, str], body: bytes, timeout_s: float) -> HTTPResponse:
            payload = {
                "model": "qwen",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": 'Thinking...\n<tool_call>{"name": "calc", "arguments": {"x": 7}}</tool_call>',
                        },
                    }
                ],
            }
            return HTTPResponse(status_code=200, body=json.dumps(payload).encode("utf-8"))

        client_fb = VLLMPolicyClient("http://127.0.0.1:9999/v1", transport=_transport_fallback)
        resp_fb = await client_fb.generate_chat("seat-1", [{"role": "user", "content": "calc 7"}], rollout_id="r", family="f")
        assert resp_fb.finish_reason == "tool_calls"
        assert resp_fb.parsed_tool_calls()[0].name == "calc"
        assert json.loads(resp_fb.parsed_tool_calls()[0].arguments) == {"x": 7}

    asyncio.run(_run())


# ===========================================================================
# 2. Exception alignment + docker dead-container -> SandboxLost mapping
# ===========================================================================
def test_exception_hierarchy_single_identity() -> None:
    assert envs_fp.SandboxFleetError is sf_router.SandboxFleetError is sf_client.SandboxFleetError
    assert envs_fp.SandboxLost is sf_router.SandboxLost is sf_client.SandboxLost
    assert envs_fp.AcquireTimeoutError is sf_router.AcquireTimeoutError is sf_client.AcquireTimeoutError
    assert envs_fp.PreemptedError is sf_router.PreemptedError is sf_client.PreemptedError
    assert issubclass(SandboxLost, SandboxFleetError)
    assert issubclass(AcquireTimeoutError, SandboxFleetError)
    assert issubclass(PreemptedError, SandboxFleetError)


def test_router_exec_maps_dead_container_docker_errors_to_sandbox_lost() -> None:
    async def _run() -> None:
        class _FakeDeadContainerTransport:
            def __init__(self) -> None:
                self.mode = "not_running_stderr"

            async def create_container(self, pod_id: str, endpoint: str, image: str, task_id: str, **kw: Any) -> dict[str, Any]:
                return {"container_id": "cid-1", "lease_id": "lease-1"}

            async def exec_container(self, pod_id: str, endpoint: str, container_id: str, cmd: Any, **kw: Any) -> dict[str, Any]:
                if self.mode == "not_running_stderr":
                    return {"stdout": "", "stderr": "Error response from daemon: container cid-1 is not running", "exit_code": 1, "duration_s": 0.01}
                if self.mode == "no_such_container_transport":
                    raise TransportError("daemon HTTP 500: No such container: cid-1", status=500, reason="No such container: cid-1")
                if self.mode == "restarting_stderr":
                    return {"stdout": "", "stderr": "Error response from daemon: Container cid-1 is restarting, wait until the container is running", "exit_code": 1, "duration_s": 0.01}
                if self.mode == "killed_137":
                    return {"stdout": "", "stderr": "", "exit_code": 137, "duration_s": 0.01, "timed_out": False}
                return {"stdout": "ok", "stderr": "", "exit_code": 0, "duration_s": 0.01}

            async def delete_container(self, pod_id: str, endpoint: str, container_id: str) -> dict[str, Any]:
                return {"ok": True}

            async def health(self, pod_id: str, endpoint: str) -> dict[str, Any]:
                return {"ok": True}

        transport = _FakeDeadContainerTransport()
        router = FleetRouter(transport, config=RouterConfig(health_interval_s=999.0))
        router.register_pod("pod-1", "http://127.0.0.1:1", max_containers=4, active_exec_cap=4, cached_images={"img:v1"})
        handle = await router.acquire("img:v1", "task-1")

        for mode, expected_reason in [
            ("not_running_stderr", "container_not_running"),
            ("no_such_container_transport", "no_such_container"),
            ("restarting_stderr", "container_restarting"),
            ("killed_137", "container_killed_sigkill"),
        ]:
            transport.mode = mode
            with pytest.raises(SandboxLost) as exc_info:
                await router.exec(handle, ["echo", "hi"])
            assert exc_info.value.reason == expected_reason

        assert classify_container_lost_error("normal exit", exit_code=0) is None
        assert classify_container_lost_error("timed out", exit_code=137, timed_out=True) is None

    asyncio.run(_run())


# ===========================================================================
# 3. Worker JSON-RPC + VerifiersBridgeAdapter (mock legacy + mock v1 + real verifiers)
# ===========================================================================
def _write_mock_envs(tmp_path: Path) -> Path:
    """Create OUR OWN mock verifiers-shaped env modules for isolated subprocess tests."""
    pkg_dir = tmp_path / "mock_envs"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # 1) Legacy SingleTurnEnv (reverse text)
    (pkg_dir / "mock_singleturn.py").write_text(
        textwrap.dedent(
            """
            class _Rubric:
                async def score_rollout(self, state):
                    comp = state.get("completion") or []
                    text = comp[-1]["content"] if comp else ""
                    ans = state.get("answer", "")
                    ok = 1.0 if text.strip() == ans else 0.0
                    state["reward"] = ok
                    state["metrics"] = {"exact_match": ok}

            class MockSingleTurnEnv:
                max_turns = 1
                system_prompt = "Reverse the input string exactly."
                def __init__(self):
                    self.rubric = _Rubric()
                    self._ds = [
                        {"prompt": [{"role": "user", "content": "hello"}], "answer": "olleh", "example_id": 0},
                        {"prompt": [{"role": "user", "content": "tsarena"}], "answer": "anerast", "example_id": 1},
                    ]
                def get_eval_dataset(self, n=-1, seed=None):
                    return self._ds[:n] if n > 0 else list(self._ds)

            def load_environment(**kwargs):
                return MockSingleTurnEnv()
            """
        ),
        encoding="utf-8",
    )

    # 2) Legacy MultiTurnEnv (guess a secret word in up to 3 turns)
    (pkg_dir / "mock_multiturn.py").write_text(
        textwrap.dedent(
            """
            class _Rubric:
                async def score_rollout(self, state):
                    state["reward"] = 1.0 if state.get("won") else 0.0
                    state["metrics"] = {"won": 1.0 if state.get("won") else 0.0, "guesses": state.get("guesses", 0)}

            class MockMultiTurnEnv:
                max_turns = 4
                def __init__(self):
                    self.rubric = _Rubric()
                    self._ds = [{"prompt": [{"role": "user", "content": "Guess the secret word."}], "answer": "apple", "example_id": 0}]
                def get_dataset(self, n=-1, seed=None):
                    return list(self._ds)
                async def setup_state(self, state):
                    state["won"] = False
                    state["guesses"] = 0
                    return state
                async def is_completed(self, state):
                    return bool(state.get("won") or state.get("guesses", 0) >= 3)
                async def env_response(self, messages, state):
                    guess = messages[-1]["content"].strip().lower()
                    state["guesses"] = state.get("guesses", 0) + 1
                    if guess == state["answer"]:
                        state["won"] = True
                        state["is_completed"] = True
                        return [{"role": "user", "content": "Correct!"}]
                    return [{"role": "user", "content": f"Wrong guess #{state['guesses']}. Try again."}]

            def load_environment(**kwargs):
                return MockMultiTurnEnv()
            """
        ),
        encoding="utf-8",
    )

    # 3) Legacy ToolEnv (calculator tool executed in-worker)
    (pkg_dir / "mock_toolenv.py").write_text(
        textwrap.dedent(
            """
            import json

            class _Rubric:
                async def score_rollout(self, state):
                    comp = state.get("completion") or []
                    last_asst = [m for m in comp if m.get("role") == "assistant"][-1]["content"]
                    ok = 1.0 if state["answer"] in last_asst else 0.0
                    state["reward"] = ok
                    state["metrics"] = {"correct": ok, "tool_calls": state.get("tool_calls_run", 0)}

            class MockToolEnv:
                max_turns = 5
                oai_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": "multiply",
                            "description": "Multiply two integers",
                            "parameters": {
                                "type": "object",
                                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                                "required": ["a", "b"],
                            },
                        },
                    }
                ]
                def __init__(self):
                    self.rubric = _Rubric()
                    self._ds = [{"prompt": [{"role": "user", "content": "Compute 6 * 7 using multiply."}], "answer": "42", "example_id": 0}]
                def get_dataset(self, n=-1, seed=None):
                    return list(self._ds)
                async def env_response(self, messages, state):
                    tcs = messages[-1].get("tool_calls") or []
                    out = []
                    for tc in tcs:
                        fn = tc["function"]
                        args = json.loads(fn["arguments"])
                        res = int(args["a"]) * int(args["b"])
                        state["tool_calls_run"] = state.get("tool_calls_run", 0) + 1
                        out.append({"role": "tool", "tool_call_id": tc["id"], "content": str(res)})
                    return out

            def load_environment(**kwargs):
                return MockToolEnv()
            """
        ),
        encoding="utf-8",
    )

    # 4) Mock v1 Taskset
    (pkg_dir / "mock_v1_env.py").write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass

            @dataclass
            class _TaskData:
                id: str
                name: str
                prompt: str
                system_prompt: str
                expected: str

            class _Task:
                def __init__(self, data):
                    self.data = data
                    self.key = data.id
                    self.hash = "h0"
                async def score(self, trace):
                    ok = 1.0 if self.data.expected in trace.last_reply else 0.0
                    trace.record_reward("accuracy", ok)
                    trace.record_metric("exact", ok)

            class MockMathV1Taskset:
                def load(self):
                    return [
                        _Task(_TaskData(id="m0", name="math0", prompt="What is 12 + 30?", system_prompt="Answer concisely.", expected="42"))
                    ]

            def load_taskset(**kwargs):
                return MockMathV1Taskset()
            """
        ),
        encoding="utf-8",
    )

    # 5) Mock JudgeRubric env + secret env var probe
    (pkg_dir / "mock_judge_env.py").write_text(
        textwrap.dedent(
            """
            import os

            class _JudgeRubric:
                def __init__(self):
                    self.judge_client = None
                async def score_rollout(self, state):
                    # Assert worker env has zero API keys!
                    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "HF_TOKEN"):
                        assert k not in os.environ, f"Secret leaked to worker: {k}"
                    comp = state.get("completion") or []
                    ans = comp[-1]["content"] if comp else ""
                    resp = await self.judge_client.chat.completions.create(
                        model="untrusted-env-requested-model",
                        messages=[{"role": "user", "content": ans}],
                    )
                    verdict_text = resp.choices[0].message.content.strip().lower()
                    score = 1.0 if verdict_text == "yes" else 0.0
                    state["reward"] = score
                    state["metrics"] = {"judge_yes": score, "judge_model_used": resp.model}

            class MockJudgeSingleTurnEnv:
                max_turns = 1
                def __init__(self):
                    self.rubric = _JudgeRubric()
                    self._ds = [{"prompt": [{"role": "user", "content": "Explain gravity."}], "answer": "mass attracts mass", "example_id": 0}]
                def get_dataset(self, n=-1, seed=None):
                    return list(self._ds)

            def load_environment(**kwargs):
                return MockJudgeSingleTurnEnv()
            """
        ),
        encoding="utf-8",
    )

    # 6) Fault-injection mock env (sleep/crash/oversized/malformed)
    (pkg_dir / "mock_faulty_env.py").write_text(
        textwrap.dedent(
            """
            import asyncio, os, sys

            class _Rubric:
                async def score_rollout(self, state):
                    state["reward"] = 1.0
                    state["metrics"] = {"ok": 1.0}

            class MockFaultyEnv:
                max_turns = 2
                def __init__(self, mode="ok"):
                    self.mode = mode
                    self.rubric = _Rubric()
                    self._ds = [{"prompt": [{"role": "user", "content": "ping"}], "answer": "pong", "example_id": 0}]
                def get_dataset(self, n=-1, seed=None):
                    return list(self._ds)
                async def env_response(self, messages, state):
                    if self.mode == "hang":
                        await asyncio.sleep(30.0)
                    if self.mode == "crash":
                        os._exit(2)
                    if self.mode == "oversized":
                        return [{"role": "user", "content": "X" * 200_000}]
                    if self.mode == "malformed_stdout":
                        sys.stdout.write("NOT VALID JSON{{{!!!\\n")
                        sys.stdout.flush()
                    return [{"role": "user", "content": "done"}]

            def load_environment(mode="ok"):
                return MockFaultyEnv(mode=mode)
            """
        ),
        encoding="utf-8",
    )

    return pkg_dir


class _ScriptedChatPolicy:
    """Deterministic scripted ChatPolicyClientProtocol for unit tests."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn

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
        return self._fn(messages, turn, tools)


def test_bridge_mock_legacy_singleturn_multiturn_tool_and_v1(tmp_path: Path) -> None:
    pkg_dir = _write_mock_envs(tmp_path)

    async def _run() -> None:
        # 1) Legacy SingleTurnEnv
        spec_st = VerifiersEnvSpec(package="mock_singleturn", loader_mode="legacy")
        adapter_st = VerifiersBridgeAdapter(
            spec_st,
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        try:
            tasks_list = await adapter_st.list_tasks()
            assert tasks_list["total"] == 2
            policy = _ScriptedChatPolicy(
                lambda msgs, turn, tools: PolicyResponse(text=msgs[-1]["content"][::-1], tokens=5)
            )
            ctx = EvalContext(seat_id="seat-a", epoch_id=1)
            task = TaskSpec(task_id="t0", family=adapter_st.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_st.rollout(task, policy, ctx)
            assert rollout.status == "ok"
            assert rollout.output == "olleh"
            assert rollout.turns == 1
            grade = await adapter_st.grade(task, rollout, ctx)
            assert grade.status == "ok" and grade.score == 1.0
        finally:
            await adapter_st.close()

        # 2) Legacy MultiTurnEnv
        spec_mt = VerifiersEnvSpec(package="mock_multiturn", loader_mode="legacy")
        adapter_mt = VerifiersBridgeAdapter(
            spec_mt,
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        try:
            guesses = ["banana", "apple"]
            policy_mt = _ScriptedChatPolicy(
                lambda msgs, turn, tools: PolicyResponse(text=guesses[min(turn, len(guesses) - 1)], tokens=4)
            )
            ctx = EvalContext(seat_id="seat-a", epoch_id=1)
            task = TaskSpec(task_id="mt0", family=adapter_mt.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_mt.rollout(task, policy_mt, ctx)
            assert rollout.status == "ok"
            assert rollout.turns == 2
            grade = await adapter_mt.grade(task, rollout, ctx)
            assert grade.status == "ok" and grade.score == 1.0
            assert grade.details["metrics"]["guesses"] == 2
        finally:
            await adapter_mt.close()

        # 3) Legacy ToolEnv
        spec_tool = VerifiersEnvSpec(package="mock_toolenv", loader_mode="legacy")
        adapter_tool = VerifiersBridgeAdapter(
            spec_tool,
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        try:
            def _tool_script(msgs: Sequence[Mapping[str, Any]], turn: int, tools: Any) -> PolicyResponse:
                if turn == 0:
                    assert tools and tools[0]["function"]["name"] == "multiply"
                    tc = ToolCall(id="tc_1", name="multiply", arguments='{"a": 6, "b": 7}')
                    return PolicyResponse(text="", finish_reason="tool_calls", tool_calls=[tc.to_dict()], tokens=8)
                # Tool message must be appended in messages[-1]
                assert msgs[-1]["role"] == "tool" and msgs[-1]["content"] == "42"
                return PolicyResponse(text="The answer is 42.", tokens=6)

            ctx = EvalContext(seat_id="seat-a", epoch_id=1)
            task = TaskSpec(task_id="tool0", family=adapter_tool.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_tool.rollout(task, _ScriptedChatPolicy(_tool_script), ctx)
            assert rollout.status == "ok"
            assert rollout.turns == 2
            assert rollout.metadata["tool_calls_count"] == 1
            grade = await adapter_tool.grade(task, rollout, ctx)
            assert grade.status == "ok" and grade.score == 1.0
            assert grade.details["metrics"]["tool_calls"] == 1
        finally:
            await adapter_tool.close()

        # 4) Mock v1 Taskset (loader_mode=auto detects v1!)
        spec_v1 = VerifiersEnvSpec(package="mock_v1_env", loader_mode="auto")
        adapter_v1 = VerifiersBridgeAdapter(
            spec_v1,
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        try:
            policy_v1 = _ScriptedChatPolicy(lambda msgs, turn, tools: PolicyResponse(text="42", tokens=3))
            ctx = EvalContext(seat_id="seat-a", epoch_id=1)
            task = TaskSpec(task_id="v1_0", family=adapter_v1.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_v1.rollout(task, policy_v1, ctx)
            assert rollout.status == "ok"
            assert rollout.metadata["loader_mode"] == "v1"
            grade = await adapter_v1.grade(task, rollout, ctx)
            assert grade.status == "ok" and grade.score == 1.0
        finally:
            await adapter_v1.close()

    asyncio.run(_run())


def test_bridge_timeout_crash_oversized_malformed_and_restart_recovery(tmp_path: Path) -> None:
    pkg_dir = _write_mock_envs(tmp_path)

    async def _run() -> None:
        policy = _ScriptedChatPolicy(lambda msgs, turn, tools: PolicyResponse(text="go", tokens=2))

        # 1) Timeout -> infra_error (never score=0.0)
        adapter_hang = VerifiersBridgeAdapter(
            VerifiersEnvSpec(package="mock_faulty_env", env_args={"mode": "hang"}, call_timeout_s=0.4),
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        try:
            ctx = EvalContext(seat_id="s1", max_restart_retries=0)
            task = TaskSpec(task_id="hang", family=adapter_hang.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_hang.rollout(task, policy, ctx)
            assert rollout.status == "infra_error"
            assert "WorkerTimeoutError" in (rollout.error or "")
            grade = await adapter_hang.grade(task, rollout, ctx)
            assert grade.status == "infra_error" and grade.score is None
        finally:
            await adapter_hang.close()

        # 2) Crash -> infra_error after retries
        adapter_crash = VerifiersBridgeAdapter(
            VerifiersEnvSpec(package="mock_faulty_env", env_args={"mode": "crash"}),
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        try:
            ctx = EvalContext(seat_id="s1", max_restart_retries=1)
            task = TaskSpec(task_id="crash", family=adapter_crash.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_crash.rollout(task, policy, ctx)
            assert rollout.status == "infra_error"
            assert rollout.retries == 1
            assert "WorkerCrashedError" in (rollout.error or "")
        finally:
            await adapter_crash.close()

        # 3) Oversized output frame capped -> WorkerProtocolError -> infra_error
        adapter_big = VerifiersBridgeAdapter(
            VerifiersEnvSpec(package="mock_faulty_env", env_args={"mode": "oversized"}),
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)], max_line_bytes=4096),
        )
        try:
            ctx = EvalContext(seat_id="s1", max_restart_retries=0)
            task = TaskSpec(task_id="big", family=adapter_big.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_big.rollout(task, policy, ctx)
            assert rollout.status == "infra_error"
            assert "WorkerProtocolError" in (rollout.error or "")
        finally:
            await adapter_big.close()

        # 4) Malformed JSON on stdout -> WorkerProtocolError -> infra_error
        adapter_bad = VerifiersBridgeAdapter(
            VerifiersEnvSpec(package="mock_faulty_env", env_args={"mode": "malformed_stdout"}),
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        try:
            ctx = EvalContext(seat_id="s1", max_restart_retries=0)
            task = TaskSpec(task_id="bad", family=adapter_bad.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter_bad.rollout(task, policy, ctx)
            assert rollout.status == "infra_error"
            assert "WorkerProtocolError" in (rollout.error or "")
        finally:
            await adapter_bad.close()

    asyncio.run(_run())


# ===========================================================================
# 4. JudgePool reverse-RPC redirect (pinned model, audit log, breaker, zero keys)
# ===========================================================================
def test_judge_redirect_audit_log_zero_keys_and_circuit_breaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg_dir = _write_mock_envs(tmp_path)
    # Put fake secrets in orchestrator env to verify they NEVER leak into worker!
    monkeypatch.setenv("OPENAI_API_KEY", "sk-orchestrator-only-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-orchestrator-only-secret")

    with pytest.raises(ValueError):
        sanitize_worker_env({"OPENAI_API_KEY": "nope"})
    with pytest.raises(ValueError):
        assert_clean_worker_env({"ANTHROPIC_API_KEY": "nope"})

    async def _run() -> None:
        audit_file = tmp_path / "judge_audit.jsonl"
        backend = MockJudgeBackend(noise_std=0.0, base_latency_s=0.0)
        pool = JudgePool(backend, config=JudgePoolConfig(max_retries=1), audit_path=audit_file)

        spec = VerifiersEnvSpec(package="mock_judge_env", loader_mode="legacy")
        adapter = VerifiersBridgeAdapter(
            spec,
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
            judge_redirect_config=JudgeRedirectConfig(pinned_model="pinned-judge-v1"),
        )
        try:
            # High-quality answer -> JudgePool returns >= 0.5 -> "yes" -> reward 1.0
            policy_good = _ScriptedChatPolicy(
                lambda msgs, turn, tools: PolicyResponse(text="QUALITY=0.95 Gravity is spacetime curvature.", tokens=10)
            )
            ctx = EvalContext(seat_id="seat-judge", epoch_id=3, judge_pool=pool)
            task = TaskSpec(task_id="j0", family=adapter.family, prompt="", metadata={"task_index": 0})
            rollout = await adapter.rollout(task, policy_good, ctx)
            assert rollout.status == "ok"
            grade = await adapter.grade(task, rollout, ctx)
            assert grade.status == "ok" and grade.score == 1.0
            assert grade.details["metrics"]["judge_model_used"] == "pinned-judge-v1"

            # Verify JSONL audit log written with pinned model & ignored requested model
            lines = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(lines) == 1
            assert lines[0]["pinned_model"] == "pinned-judge-v1"
            assert lines[0]["requested_model_ignored"] == "untrusted-env-requested-model"
            assert "sk-orchestrator-only-secret" not in audit_file.read_text(encoding="utf-8")

            # Now trip circuit breaker on JudgePool -> rollout returns infra_error (score=None)
            failing_backend = MockJudgeBackend(
                noise_std=0.0,
                base_latency_s=0.0,
                fault_hook=lambda req: "http_500",
            )
            failing_pool = JudgePool(
                failing_backend,
                config=JudgePoolConfig(
                    max_retries=1,
                    base_backoff_s=0.001,
                    breaker_threshold=2,
                    breaker_cooldown_s=60.0,
                ),
            )
            ctx_fail = EvalContext(seat_id="seat-judge", epoch_id=3, judge_pool=failing_pool, max_restart_retries=0)
            rollout_fail = await adapter.rollout(task, policy_good, ctx_fail)
            assert rollout_fail.status == "infra_error"
            assert failing_pool.circuit_breaks >= 1
            grade_fail = await adapter.grade(task, rollout_fail, ctx_fail)
            assert grade_fail.status == "infra_error" and grade_fail.score is None
        finally:
            await adapter.close()

        # Pairwise A/B swap cancels position bias in JudgePoolRedirectHandler
        biased_backend = MockJudgeBackend(noise_std=0.0, position_bias=0.3, base_latency_s=0.0)
        pw_pool = JudgePool(biased_backend)
        handler = JudgePoolRedirectHandler(pw_pool, config=JudgeRedirectConfig(default_mode="pairwise"))
        pw_res = await handler.handle_judge_rpc(
            {
                "mode": "pairwise",
                "messages": [{"role": "user", "content": "compare"}],
                "candidate_a": "QUALITY=0.50 same",
                "candidate_b": "QUALITY=0.50 same",
            },
            task_id="pw0",
            seat_id="s1",
            env_id="test",
        )
        assert pw_res["swaps"] == 1
        assert abs(pw_res["score"] - 0.5) < 1e-6

    asyncio.run(_run())


# ===========================================================================
# 5. Real verifiers versions (0.1.14, 0.4.1, 0.5.1) where installed
# ===========================================================================
@pytest.mark.parametrize("vf_ver", ["0.1.14", "0.4.1", "0.5.1"])
def test_real_verifiers_library_versions(tmp_path: Path, vf_ver: str) -> None:
    venv_py = Path(f"/tmp/vf_inspect/v_{vf_ver}/bin/python")
    if not venv_py.exists():
        pytest.skip(f"verifiers=={vf_ver} test venv not present at {venv_py}")

    mod_dir = tmp_path / f"real_vf_{vf_ver.replace('.', '_')}"
    mod_dir.mkdir(parents=True, exist_ok=True)

    if vf_ver.startswith("0.1."):
        # Build a genuine verifiers==0.1.14 ToolEnv + SingleTurnEnv using the real library classes!
        (mod_dir / "real_legacy_env.py").write_text(
            textwrap.dedent(
                """
                from datasets import Dataset
                import verifiers as vf

                def add_nums(a: int, b: int) -> str:
                    '''Add two integers.'''
                    return str(int(a) + int(b))

                def exact_reward(completion, answer, **kwargs) -> float:
                    text = completion[-1].content if hasattr(completion[-1], "content") else completion[-1]["content"]
                    return 1.0 if str(answer) in str(text) else 0.0

                def load_environment(**kwargs):
                    ds = Dataset.from_list([
                        {"prompt": [{"role": "user", "content": "Add 19 and 23 using add_nums."}], "answer": "42"}
                    ])
                    rubric = vf.Rubric(funcs=[exact_reward])
                    return vf.ToolEnv(dataset=ds, tools=[add_nums], rubric=rubric, max_turns=4)
                """
            ),
            encoding="utf-8",
        )
        spec = VerifiersEnvSpec(package="real_legacy_env", verifiers_pin=vf_ver, loader_mode="auto")

        async def _run_legacy() -> None:
            adapter = VerifiersBridgeAdapter(
                spec,
                transport_factory=lambda: SubprocessTransport(
                    python_bin=str(venv_py),
                    extra_pythonpath=[str(mod_dir)],
                ),
            )
            try:
                def _script(msgs: Sequence[Mapping[str, Any]], turn: int, tools: Any) -> PolicyResponse:
                    if turn == 0:
                        assert tools and tools[0]["function"]["name"] == "add_nums"
                        tc = ToolCall(id="call_1", name="add_nums", arguments='{"a": 19, "b": 23}')
                        return PolicyResponse(text="", finish_reason="tool_calls", tool_calls=[tc.to_dict()], tokens=5)
                    assert msgs[-1]["role"] == "tool" and "42" in str(msgs[-1]["content"])
                    return PolicyResponse(text="The sum is 42.", tokens=5)

                ctx = EvalContext(seat_id="seat-real", epoch_id=1)
                task = TaskSpec(task_id="real_legacy_0", family=adapter.family, prompt="", metadata={"task_index": 0})
                rollout = await adapter.rollout(task, _ScriptedChatPolicy(_script), ctx)
                assert rollout.status == "ok", rollout.error
                assert rollout.metadata["verifiers_version"] == vf_ver
                assert rollout.metadata["loader_mode"] == "legacy"
                grade = await adapter.grade(task, rollout, ctx)
                assert grade.status == "ok" and grade.score == 1.0
            finally:
                await adapter.close()

        asyncio.run(_run_legacy())
    else:
        # Build a genuine verifiers.v1 Taskset + Task using real 0.4.1 / 0.5.1 classes!
        (mod_dir / "real_v1_env.py").write_text(
            textwrap.dedent(
                """
                import verifiers.v1 as v1

                class RealMathTask(v1.Task[v1.TaskData]):
                    @v1.reward
                    async def exact(self, task: v1.TaskData, trace: v1.Trace) -> float:
                        return 1.0 if "42" in trace.last_reply else 0.0

                class RealMathTaskset(v1.Taskset[v1.TasksetConfig]):
                    def load(self):
                        return [
                            RealMathTask(
                                v1.TaskData(idx=0, id="m0", name="math0", prompt="What is 6 * 7?")
                            )
                        ]

                def load_taskset(**kwargs):
                    return RealMathTaskset(v1.TasksetConfig(id="real_v1_env"))
                """
            ),
            encoding="utf-8",
        )
        spec = VerifiersEnvSpec(package="real_v1_env", verifiers_pin=vf_ver, loader_mode="auto")

        async def _run_v1() -> None:
            adapter = VerifiersBridgeAdapter(
                spec,
                transport_factory=lambda: SubprocessTransport(
                    python_bin=str(venv_py),
                    extra_pythonpath=[str(mod_dir)],
                ),
            )
            try:
                ctx = EvalContext(seat_id="seat-real-v1", epoch_id=1)
                task = TaskSpec(task_id="real_v1_0", family=adapter.family, prompt="", metadata={"task_index": 0})
                rollout = await adapter.rollout(
                    task,
                    _ScriptedChatPolicy(lambda msgs, turn, tools: PolicyResponse(text="42", tokens=3)),
                    ctx,
                )
                assert rollout.status == "ok", rollout.error
                assert rollout.metadata["verifiers_version"] == vf_ver
                assert rollout.metadata["loader_mode"] == "v1"
                grade = await adapter.grade(task, rollout, ctx)
                assert grade.status == "ok" and grade.score == 1.0
            finally:
                await adapter.close()

        asyncio.run(_run_v1())


# ===========================================================================
# 6. Pinned Image Builder Determinism + Container Hardening + Hostile Archives
# ===========================================================================
def test_image_builder_determinism_and_container_hardening(tmp_path: Path) -> None:
    spec = VerifiersEnvSpec(
        package="primeintellect/reverse-text",
        version="0.1.3",
        verifiers_pin="0.1.14",
        loader_mode="legacy",
        hf_datasets=("willcb/V3-math", "willcb/reverse"),
        extra_pip=("nltk==3.9.1", "datasets>=2.0"),
        env_args={"b": 2, "a": 1},
    )
    m1 = build_manifest(spec, base_image_digest="sha256:aaaa", package_filename="pkg.whl", package_archive_bytes=b"abc")
    m2 = build_manifest(spec, base_image_digest="sha256:aaaa", package_filename="pkg.whl", package_archive_bytes=b"abc")
    assert m1.dockerfile == m2.dockerfile
    assert m1.manifest_sha256 == m2.manifest_sha256
    assert m1.image_tag == m2.image_tag
    assert "USER 1000:1000" in m1.dockerfile
    assert "HF_HUB_OFFLINE=1" in m1.dockerfile
    assert "HF_DATASETS_OFFLINE=1" in m1.dockerfile

    # Changing base digest changes manifest hash
    m3 = build_manifest(spec, base_image_digest="sha256:bbbb", package_filename="pkg.whl", package_archive_bytes=b"abc")
    assert m3.manifest_sha256 != m1.manifest_sha256

    # Verify hardened docker run flags (no network, no caps, read-only, non-root, no host mounts, no secrets)
    ct = ContainerTransport(m1.image_tag, hardening=ContainerHardeningConfig())
    argv = ct.build_docker_argv()
    assert "--network=none" in argv
    assert "--cap-drop=ALL" in argv
    assert "--security-opt=no-new-privileges" in argv
    assert "--read-only" in argv
    assert "--tmpfs" in argv
    assert "--user" in argv
    assert "-v" not in argv and "--volume" not in argv and "--mount" not in argv
    joined = " ".join(argv)
    assert "OPENAI_API_KEY" not in joined


def _make_tar_bytes(entries: list[tuple[tarfile.TarInfo, bytes | None]], *, compress: bool = True) -> bytes:
    buf = io.BytesIO()
    mode = "w:gz" if compress else "w"
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for info, data in entries:
            if data is not None:
                tf.addfile(info, io.BytesIO(data))
            else:
                tf.addfile(info)
    return buf.getvalue()


def test_hostile_archive_validator_rejects_apex_patterns_and_allows_clean(tmp_path: Path) -> None:
    # 1) Tar symlink -> /etc/passwd (apex-l2-actor pattern)
    sym = tarfile.TarInfo("pkg/leak.txt")
    sym.type = tarfile.SYMTYPE
    sym.linkname = "/etc/passwd"
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(_make_tar_bytes([(sym, None)]))
    assert exc.value.reason == "symlink_rejected"

    # 2) Tar ../../ path traversal
    trav = tarfile.TarInfo("../../etc/cron.d/pwn")
    trav.size = 4
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(_make_tar_bytes([(trav, b"evil")]))
    assert exc.value.reason == "path_traversal"

    # 3) Tar hardlink
    hl = tarfile.TarInfo("pkg/hl.txt")
    hl.type = tarfile.LNKTYPE
    hl.linkname = "/etc/shadow"
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(_make_tar_bytes([(hl, None)]))
    assert exc.value.reason == "hardlink_rejected"

    # 4) Tar absolute path
    absp = tarfile.TarInfo("/etc/passwd")
    absp.size = 3
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(_make_tar_bytes([(absp, b"abc")]))
    assert exc.value.reason == "absolute_path"

    # 5) Tar device node & FIFO
    dev = tarfile.TarInfo("pkg/null_dev")
    dev.type = tarfile.CHRTYPE
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(_make_tar_bytes([(dev, None)]))
    assert exc.value.reason == "special_node_rejected"

    fifo = tarfile.TarInfo("pkg/pipe")
    fifo.type = tarfile.FIFOTYPE
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(_make_tar_bytes([(fifo, None)]))
    assert exc.value.reason == "special_node_rejected"

    # 6) Duplicate member name
    f1 = tarfile.TarInfo("pkg/a.py")
    f1.size = 1
    f2 = tarfile.TarInfo("pkg/a.py")
    f2.size = 1
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(_make_tar_bytes([(f1, b"1"), (f2, b"2")]))
    assert exc.value.reason == "duplicate_member"

    # 7) Zip symlink
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zi = zipfile.ZipInfo("pkg/sym")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(zbuf.getvalue())
    assert exc.value.reason == "symlink_rejected"

    # 8) Zip bomb (2 MiB of zeroes compresses to ~2 KiB -> ratio > 500x)
    zboom = io.BytesIO()
    with zipfile.ZipFile(zboom, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pkg/bomb.bin", b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(ArchiveValidationError) as exc:
        validate_package_archive(zboom.getvalue(), max_compression_ratio=50.0)
    assert exc.value.reason == "compression_bomb"

    # 9) Clean wheel/zip passes validation and extracts safely into temp dir
    zclean = io.BytesIO()
    with zipfile.ZipFile(zclean, "w") as zf:
        zf.writestr("myenv/__init__.py", "VALUE = 1\n")
    clean_bytes = zclean.getvalue()
    members = validate_package_archive(clean_bytes)
    assert len(members) == 1 and members[0].name == "myenv/__init__.py"
    extracted = extract_validated_archive(clean_bytes, dest_dir=tmp_path / "extracted")
    assert (extracted / "myenv" / "__init__.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    # 10) prepare_build_context validates archive without extracting on host
    spec = VerifiersEnvSpec(package="myenv", version="0.1.0")
    manifest = build_manifest(spec, package_filename="myenv-0.1.0.whl", package_archive_bytes=clean_bytes)
    ctx_dir = prepare_build_context(
        manifest,
        tmp_path / "build_ctx",
        package_archive_bytes=clean_bytes,
        package_filename="myenv-0.1.0.whl",
    )
    assert (ctx_dir / "Dockerfile").exists()
    assert (ctx_dir / "verifiers_worker.py").exists()
    assert (ctx_dir / "package" / "myenv-0.1.0.whl").exists()
    assert not (ctx_dir / "myenv").exists()  # Never extracted on host!


# ===========================================================================
# 7. EpochController / MockSubnetOrchestrator integration
# ===========================================================================
def test_bridge_adapter_inside_epoch_controller(tmp_path: Path) -> None:
    pkg_dir = _write_mock_envs(tmp_path)
    family_name = "verifiers_mock_st_test"
    adapters_created: list[VerifiersBridgeAdapter] = []

    def _factory() -> VerifiersBridgeAdapter:
        adapter = VerifiersBridgeAdapter(
            VerifiersEnvSpec(
                package="mock_singleturn",
                loader_mode="legacy",
                family_name=family_name,
            ),
            transport_factory=lambda: SubprocessTransport(extra_pythonpath=[str(pkg_dir)]),
        )
        adapters_created.append(adapter)
        return adapter

    ENV_REGISTRY.register(family_name, _factory)

    async def _run() -> None:
        try:
            class _WallClock:
                """Real-time asyncio clock compatible with EpochController when running real subprocesses."""

                def __init__(self) -> None:
                    self._t0 = asyncio.get_running_loop().time()

                @property
                def now(self) -> float:
                    return asyncio.get_running_loop().time() - self._t0

                async def sleep(self, dt: float) -> None:
                    await asyncio.sleep(max(0.0, min(dt, 0.05)))

                async def wait_for(self, coro: Any, timeout: float | None = None) -> Any:
                    return await asyncio.wait_for(coro, timeout=timeout)

            clock = _WallClock()
            faults = FaultInjector(ChaosConfig.off(), seed=7)
            fleet = MockSandboxFleet(clock=clock, fault_injector=faults)
            cluster = MockEvalCluster(
                seed=7,
                clock=clock,
                fault_injector=faults,
                base_prefill_s=0.0,
                tokens_per_s=1e9,
            )
            judge_pool = JudgePool(MockJudgeBackend(clock=clock, base_latency_s=0.0), rng=random.Random(7), clock=clock)
            mix = FamilyMixConfig(
                weights={family_name: 0.5, "math": 0.5},
                tasks_per_family={family_name: 2, "math": 2},
                normalization="zscore",
            )
            gen = TaskGeneratorService(families=[family_name, "math"], fleet=fleet, clock=clock, seed=7)
            ledger = KingLedger(hold_epochs=5)
            cfg = EpochConfig(seat_minutes=120.0, stall_minutes=30.0, family_mix=mix)
            ctrl = EpochController(
                cluster=cluster,
                fleet=fleet,
                judge_pool=judge_pool,
                generator=gen,
                ledger=ledger,
                clock=clock,
                config=cfg,
                checkpoint_dir=tmp_path / "ckpts",
                fault_injector=faults,
                seed=7,
            )
            epoch_tasks = [
                TaskSpec(task_id="vf-0", family=family_name, prompt="", metadata={"task_index": 0}),
                TaskSpec(task_id="vf-1", family=family_name, prompt="", metadata={"task_index": 1}),
                TaskSpec(task_id="math-0", family="math", prompt="Compute 2 + 2", expected="4"),
                TaskSpec(task_id="math-1", family="math", prompt="Compute 3 * 5", expected="15"),
            ]
            bundles = [
                generate_synthetic_lora(
                    bundle_id="king-0",
                    hotkey="hk-king",
                    registration_id="r1",
                    seed=1,
                    profile=make_profile("strong_overall", base_quality=0.90),
                ),
                generate_synthetic_lora(
                    bundle_id="challenger-1",
                    hotkey="hk-chal",
                    registration_id="r2",
                    seed=2,
                    profile=make_profile("weak_baseline", base_quality=0.30),
                ),
            ]
            result = await ctrl.run_epoch(1, bundles=bundles, tasks=epoch_tasks)
            assert result.phase == "CLOSED"
            assert set(result.eligible_seats) == {"king-0", "challenger-1"}
            assert result.crown is not None
            assert ctrl.false_disqualifications == 0
            assert len(adapters_created) >= 1
        finally:
            ENV_REGISTRY._factories.pop(family_name, None)
            for a in adapters_created:
                await a.close()

    asyncio.run(_run())


def test_deepscaler_math_excluded_and_gsm8k_pinned_to_0_5_1() -> None:
    import importlib.util
    from tsarena.envs.verifiers_bridge import EXCLUDED_ENV_SLUGS, VerifiersEnvSpec

    assert "primeintellect/deepscaler-math" in EXCLUDED_ENV_SLUGS
    with pytest.raises(ValueError, match="excluded"):
        VerifiersEnvSpec(package="primeintellect/deepscaler-math")
    # Explicit override is allowed if needed for debugging
    overridden = VerifiersEnvSpec(package="primeintellect/deepscaler-math", allow_excluded=True)
    assert overridden.package == "primeintellect/deepscaler-math"

    smoke_path = Path(__file__).resolve().parents[1] / "scripts" / "verifiers_smoke.py"
    spec = importlib.util.spec_from_file_location("verifiers_smoke_mod", smoke_path)
    assert spec is not None and spec.loader is not None
    smoke_mod = importlib.util.module_from_spec(spec)
    sys.modules["verifiers_smoke_mod"] = smoke_mod
    spec.loader.exec_module(smoke_mod)

    assert "primeintellect/deepscaler-math" in smoke_mod.EXCLUDED_ENV_SLUGS
    assert all(t.slug != "primeintellect/deepscaler-math" for t in smoke_mod.DEFAULT_TARGETS)
    gsm8k_targets = [t for t in smoke_mod.DEFAULT_TARGETS if t.slug == "primeintellect/gsm8k"]
    assert len(gsm8k_targets) == 1
    assert gsm8k_targets[0].verifiers_pin == "0.5.1"
    assert gsm8k_targets[0].strategy == "math500"
    assert gsm8k_targets[0].max_turns == 1

    with pytest.raises(ValueError, match="excluded"):
        smoke_mod.select_targets(only=["primeintellect/deepscaler-math"])
    with pytest.raises(ValueError, match="excluded"):
        smoke_mod.select_targets(only=["deepscaler-math"])

    # Non-excluded math filters still work
    assert [t.slug for t in smoke_mod.select_targets(only=["gsm8k"])] == ["primeintellect/gsm8k"]
    assert all(t.slug == "primeintellect/math500" for t in smoke_mod.select_targets(only=["math500"]))
