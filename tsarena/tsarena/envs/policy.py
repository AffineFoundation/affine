"""Chat + tools + vision policy clients and backward-compatibility adapters.

vLLM server tool-calling flags (Qwen / Hermes family):
  Launch vLLM with::

      vllm serve <base_model> \\
          --enable-lora \\
          --enable-auto-tool-choice \\
          --tool-call-parser hermes   # or qwen3 / qwen3_xml for Qwen3 models

  ``VLLMPolicyClient`` pins ``model`` to the miner's LoRA adapter name, sends
  OpenAI-compatible ``/v1/chat/completions`` requests with ``tools`` and
  ``tool_choice="auto"`` (when tools are supplied), parses structured
  ``tool_calls``, and tolerates ``<tool_call>{json}</tool_call>`` fallback
  blocks in assistant text.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Sequence

from .base import (
    ChatPolicyClientProtocol,
    PolicyClientProtocol,
    PolicyResponse,
    ToolCall,
)

_TOOL_CALL_TAG_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    flags=re.DOTALL | re.IGNORECASE,
)


class PolicyClientError(Exception):
    """Base error raised by policy inference clients."""


class PolicyHTTPStatusError(PolicyClientError):
    """HTTP error returned by an inference endpoint."""

    def __init__(self, status_code: int, message: str = "") -> None:
        super().__init__(f"policy HTTP {status_code}: {message}")
        self.status_code = int(status_code)


class PolicyConnectionError(PolicyClientError):
    """Transient network or timeout error talking to an inference endpoint."""


def parse_tool_calls_from_text(text: str) -> tuple[str, list[ToolCall]]:
    """Extract ``<tool_call>{json}</tool_call>`` blocks from assistant text.

    Returns ``(cleaned_text, tool_calls)``. Malformed JSON blocks are ignored
    and left intact in ``cleaned_text`` so callers never lose raw output.
    """
    if not text or "<tool_call>" not in text.lower():
        return text, []

    calls: list[ToolCall] = []
    spans_to_remove: list[tuple[int, int]] = []
    for idx, match in enumerate(_TOOL_CALL_TAG_RE.finditer(text)):
        raw_json = match.group(1)
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, Mapping) or not payload.get("name"):
            continue
        name = str(payload["name"])
        raw_args = payload.get("arguments", {})
        if isinstance(raw_args, str):
            args_str = raw_args
        else:
            args_str = json.dumps(raw_args, sort_keys=True)
        call_id = str(payload.get("id") or f"call_fallback_{idx}")
        calls.append(ToolCall(id=call_id, name=name, arguments=args_str))
        spans_to_remove.append(match.span())

    if not spans_to_remove:
        return text, []

    parts: list[str] = []
    cursor = 0
    for start, end in spans_to_remove:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    cleaned = "".join(parts).strip()
    return cleaned, calls


def _render_content(content: Any) -> str:
    """Flatten string or OpenAI multimodal content blocks into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                btype = str(block.get("type", ""))
                if btype == "text":
                    parts.append(str(block.get("text", "")))
                elif btype == "image_url":
                    img = block.get("image_url")
                    url = img.get("url", "") if isinstance(img, Mapping) else str(img or "")
                    # Avoid dumping huge base64 payloads into text prompts
                    if url.startswith("data:"):
                        parts.append("[image:data_uri]")
                    else:
                        parts.append(f"[image:{url}]")
                else:
                    parts.append(json.dumps(dict(block), sort_keys=True))
        return "\n".join(p for p in parts if p)
    return str(content)


def flatten_messages_to_prompt(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render OpenAI-style chat messages (+ optional tools) as a single prompt string."""
    lines: list[str] = []
    if tools:
        tool_names = []
        for t in tools:
            fn = t.get("function") if isinstance(t, Mapping) else None
            if isinstance(fn, Mapping) and fn.get("name"):
                tool_names.append(str(fn["name"]))
            elif isinstance(t, Mapping) and t.get("name"):
                tool_names.append(str(t["name"]))
        if tool_names:
            lines.append(f"[TOOLS: {', '.join(tool_names)}]")
    for msg in messages:
        role = str(msg.get("role", "user")).upper()
        body = _render_content(msg.get("content"))
        tcalls = msg.get("tool_calls")
        if tcalls:
            body = (body + "\n" if body else "") + json.dumps(list(tcalls), sort_keys=True)
        lines.append(f"{role}: {body}")
    return "\n".join(lines)


class PromptToChatPolicyAdapter:
    """Wrap a prompt-only ``PolicyClientProtocol`` so it satisfies ``ChatPolicyClientProtocol``."""

    def __init__(self, inner: PolicyClientProtocol) -> None:
        self._inner = inner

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
        return await self._inner.generate(
            seat_id,
            prompt,
            rollout_id=rollout_id,
            family=family,
            turn=turn,
            max_tokens=max_tokens,
            metadata=metadata,
        )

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
        prompt = flatten_messages_to_prompt(messages, tools=tools)
        meta = dict(metadata or {})
        meta.setdefault("chat_messages_count", len(messages))
        if tools is not None:
            meta.setdefault("tools_count", len(tools))
        if tool_choice is not None:
            meta.setdefault("tool_choice", tool_choice)
        resp = await self._inner.generate(
            seat_id,
            prompt,
            rollout_id=rollout_id,
            family=family,
            turn=turn,
            max_tokens=max_tokens,
            metadata=meta,
        )
        if not resp.tool_calls and resp.text:
            cleaned, parsed = parse_tool_calls_from_text(resp.text)
            if parsed:
                return PolicyResponse(
                    text=cleaned,
                    tokens=resp.tokens,
                    latency_s=resp.latency_s,
                    engine_id=resp.engine_id,
                    finish_reason="tool_calls",
                    tool_calls=[tc.to_dict() for tc in parsed],
                    metadata=dict(resp.metadata),
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                )
        return resp


class ChatToPromptPolicyAdapter:
    """Wrap a ``ChatPolicyClientProtocol`` so it satisfies prompt-only ``PolicyClientProtocol``."""

    def __init__(
        self,
        inner: ChatPolicyClientProtocol,
        *,
        system_prompt: str | None = None,
    ) -> None:
        self._inner = inner
        self._system_prompt = system_prompt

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
        messages: list[dict[str, Any]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.append({"role": "user", "content": prompt})
        return await self._inner.generate_chat(
            seat_id,
            messages,
            rollout_id=rollout_id,
            family=family,
            turn=turn,
            max_tokens=max_tokens,
            metadata=metadata,
        )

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
        return await self._inner.generate_chat(
            seat_id,
            messages,
            rollout_id=rollout_id,
            family=family,
            turn=turn,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            metadata=metadata,
        )


def ensure_chat_policy(
    policy: PolicyClientProtocol | ChatPolicyClientProtocol,
) -> ChatPolicyClientProtocol:
    """Return ``policy`` if it supports ``generate_chat``, else wrap it."""
    if isinstance(policy, ChatPolicyClientProtocol):
        return policy
    return PromptToChatPolicyAdapter(policy)


@dataclass(frozen=True)
class HTTPResponse:
    """Minimal HTTP response returned by pluggable async transports."""

    status_code: int
    body: bytes
    headers: Mapping[str, str] | None = None


HTTPTransport = Callable[
    [str, Mapping[str, str], bytes, float],
    Awaitable[HTTPResponse],
]


async def _stdlib_post(
    url: str,
    headers: Mapping[str, str],
    body: bytes,
    timeout_s: float,
) -> HTTPResponse:
    def _do() -> HTTPResponse:
        req = urllib.request.Request(
            url,
            data=body,
            headers=dict(headers),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return HTTPResponse(
                    status_code=int(resp.status),
                    body=resp.read(),
                    headers=dict(resp.headers.items()),
                )
        except urllib.error.HTTPError as exc:
            err_body = b""
            try:
                err_body = exc.read()
            except Exception:
                pass
            return HTTPResponse(
                status_code=int(exc.code),
                body=err_body,
                headers=dict(exc.headers.items()) if exc.headers else {},
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PolicyConnectionError(f"connection error: {type(exc).__name__}") from exc

    return await asyncio.to_thread(_do)


class VLLMPolicyClient:
    """Async OpenAI-compatible ``/v1/chat/completions`` policy client for vLLM LoRA serving.

    Implements both ``ChatPolicyClientProtocol`` (``generate_chat``) and
    ``PolicyClientProtocol`` (``generate``).

    Security:
      - API key is read ONLY from the environment variable named by
        ``api_key_env`` (when provided); it is never stored in logs, errors,
        or ``repr()``.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model: str | None = None,
        model_resolver: Callable[[str], str] | None = None,
        api_key_env: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        base_backoff_s: float = 0.25,
        max_backoff_s: float = 4.0,
        temperature: float = 0.0,
        top_p: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        transport: HTTPTransport | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        if self._base_url.endswith("/chat/completions"):
            self._endpoint = self._base_url
        elif self._base_url.endswith("/v1"):
            self._endpoint = f"{self._base_url}/chat/completions"
        else:
            self._endpoint = f"{self._base_url}/v1/chat/completions"
        self._model = model
        self._model_resolver = model_resolver
        self._api_key_env = api_key_env
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.temperature = float(temperature)
        self.top_p = top_p
        self.extra_body = dict(extra_body) if extra_body else {}
        self._transport = transport or _stdlib_post
        self._rng = rng or random.Random(0)

    def __repr__(self) -> str:
        return (
            f"VLLMPolicyClient(endpoint={self._endpoint!r}, "
            f"model={self._model!r}, api_key_env={self._api_key_env!r})"
        )

    def resolve_model(self, seat_id: str) -> str:
        """Pin the OpenAI ``model`` field to the miner's LoRA adapter name."""
        if self._model_resolver is not None:
            return str(self._model_resolver(seat_id))
        if self._model is not None:
            return self._model
        return str(seat_id)

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._api_key_env:
            token = os.environ.get(self._api_key_env, "")
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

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
        return await self.generate_chat(
            seat_id,
            [{"role": "user", "content": prompt}],
            rollout_id=rollout_id,
            family=family,
            turn=turn,
            max_tokens=max_tokens,
            metadata=metadata,
        )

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
        model_name = self.resolve_model(seat_id)
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens),
            "temperature": self.temperature,
        }
        if self.top_p is not None:
            payload["top_p"] = float(self.top_p)
        if tools:
            payload["tools"] = [dict(t) for t in tools]
            payload["tool_choice"] = "auto" if tool_choice is None else tool_choice
        elif tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if self.extra_body:
            payload.update(self.extra_body)

        body = json.dumps(payload).encode("utf-8")
        headers = self._build_headers()

        t0 = time.monotonic()
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await asyncio.wait_for(
                    self._transport(self._endpoint, headers, body, self.timeout_s),
                    timeout=self.timeout_s + 1.0,
                )
            except asyncio.TimeoutError as exc:
                last_err = PolicyConnectionError(f"request timed out after {self.timeout_s}s")
                if attempt >= self.max_retries:
                    raise last_err from exc
                await self._backoff(attempt)
                continue
            except PolicyConnectionError as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    raise
                await self._backoff(attempt)
                continue
            except Exception as exc:
                last_err = PolicyConnectionError(f"transport error: {type(exc).__name__}")
                if attempt >= self.max_retries:
                    raise last_err from exc
                await self._backoff(attempt)
                continue

            status = resp.status_code
            if status == 429 or status >= 500:
                snippet = resp.body.decode("utf-8", errors="replace")[:200]
                last_err = PolicyHTTPStatusError(status, snippet)
                if attempt >= self.max_retries:
                    raise last_err
                await self._backoff(attempt)
                continue
            if 400 <= status < 500:
                snippet = resp.body.decode("utf-8", errors="replace")[:200]
                raise PolicyHTTPStatusError(status, snippet)

            latency_s = time.monotonic() - t0
            return self._parse_response(resp.body, model_name=model_name, latency_s=latency_s)

        assert last_err is not None
        raise last_err

    async def _backoff(self, attempt: int) -> None:
        delay = min(self.max_backoff_s, self.base_backoff_s * (2 ** attempt))
        jitter = self._rng.uniform(0.0, delay * 0.25)
        await asyncio.sleep(delay + jitter)

    def _parse_response(
        self,
        raw_body: bytes,
        *,
        model_name: str,
        latency_s: float,
    ) -> PolicyResponse:
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise PolicyClientError(f"invalid JSON from policy endpoint: {exc}") from exc

        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            raise PolicyClientError("policy response missing choices[0]")

        choice = choices[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content")
        text = _render_content(raw_content) if raw_content is not None else ""
        finish_reason = str(choice.get("finish_reason") or "stop")

        parsed_calls: list[ToolCall] = []
        raw_tool_calls = msg.get("tool_calls")
        if isinstance(raw_tool_calls, list) and raw_tool_calls:
            for idx, item in enumerate(raw_tool_calls):
                if isinstance(item, Mapping):
                    parsed_calls.append(ToolCall.from_dict(item, index=idx))
        elif text:
            cleaned, fallback_calls = parse_tool_calls_from_text(text)
            if fallback_calls:
                text = cleaned
                parsed_calls = fallback_calls
                if finish_reason == "stop":
                    finish_reason = "tool_calls"

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        return PolicyResponse(
            text=text,
            tokens=total_tokens,
            latency_s=latency_s,
            engine_id=str(data.get("model") or model_name),
            finish_reason=finish_reason,
            tool_calls=[tc.to_dict() for tc in parsed_calls],
            metadata={
                "response_id": data.get("id"),
                "model": data.get("model") or model_name,
            },
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
