#!/usr/bin/env python3
"""Standalone in-container JSON-RPC 2.0 worker for Prime Intellect ``verifiers`` envs.

ZERO ``tsarena`` imports (stdlib + ``verifiers`` only) so this file can be copied
verbatim into isolated Docker images.

Protocol:
  Newline-delimited JSON-RPC 2.0 over stdin/stdout.
  ALL diagnostic logs go to stderr only (stdout is strictly JSON-RPC frames).

Orchestrator -> Worker methods:
  - ``init`` / ``load``: import & instantiate env, detect legacy vs v1 API
  - ``list_tasks``: enumerate dataset/taskset entries
  - ``reset``: initialize rollout state for ``task_index`` -> ``{rollout_id, messages, tools, info}``
  - ``step`` / ``env_response``: feed assistant message (incl. ``tool_calls``) -> ``{messages, done, info}``
  - ``score``: evaluate rubric / task scoring -> ``{reward, metrics, info}``
  - ``close``: clean shutdown

Worker -> Orchestrator reverse-RPC methods (same stdio channel):
  - ``judge``: proxy JudgeRubric / OpenAI judge calls to tsarena's ``JudgePool``
    so the worker container never needs API keys or network access.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import sys
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# Avoid shadowing the installed ``verifiers`` package when executed directly from
# ``tsarena/tsarena/envs/verifiers_worker.py`` (which sits next to ``envs/verifiers.py``).
if __name__ == "__main__":
    _this_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _this_dir]


def _ensure_writable_hf_cache() -> None:
    """Under ``docker run --read-only``, HuggingFace ``datasets`` still creates ``.lock``
    files inside ``HF_HOME`` even when ``HF_DATASETS_OFFLINE=1``. Mirror the pre-baked
    read-only cache directory into writable ``/tmp/tsarena_hf_cache`` using symlinks
    for leaf files (zero extra RAM in tmpfs, <5ms startup).
    """
    hf_home = os.environ.get("HF_HOME", "")
    if not hf_home or not os.path.isdir(hf_home):
        return
    # Test if HF_HOME is writable
    test_file = os.path.join(hf_home, f".write_test_{os.getpid()}")
    try:
        with open(test_file, "wb"):
            pass
        os.unlink(test_file)
        return
    except OSError:
        pass

    tmp_cache = f"/tmp/tsarena_hf_cache_{os.getpid()}"
    try:
        for root, dirs, files in os.walk(hf_home):
            rel = os.path.relpath(root, hf_home)
            dst_dir = tmp_cache if rel == "." else os.path.join(tmp_cache, rel)
            os.makedirs(dst_dir, exist_ok=True)
            for fname in files:
                if fname.endswith(".lock"):
                    continue
                src_path = os.path.join(root, fname)
                dst_path = os.path.join(dst_dir, fname)
                if not os.path.exists(dst_path):
                    os.symlink(src_path, dst_path)
        os.environ["HF_HOME"] = tmp_cache
        os.environ["HF_DATASETS_CACHE"] = os.path.join(tmp_cache, "datasets")
        os.environ["HF_HUB_CACHE"] = os.path.join(tmp_cache, "hub")
    except Exception as exc:
        sys.stderr.write(f"[verifiers_worker] hf_cache overlay failed: {exc}\n")

PROTOCOL_VERSION = "1.0"
MAX_LINE_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap


def _log(msg: str) -> None:
    sys.stderr.write(f"[verifiers_worker] {msg}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------------- JSON-RPC stdio transport
class _StdioRPCChannel:
    """Bidirectional newline-delimited JSON-RPC 2.0 over stdin/stdout."""

    def __init__(self, *, max_line_bytes: int = MAX_LINE_BYTES) -> None:
        self._max_line_bytes = max_line_bytes
        self._write_lock = asyncio.Lock()
        self._pending_reverse: dict[str, asyncio.Future[Any]] = {}
        self._reverse_seq = 0

    def send_raw_sync(self, payload: Mapping[str, Any]) -> None:
        line = json.dumps(payload, separators=(",", ":"), default=str) + "\n"
        sys.stdout.write(line)
        sys.stdout.flush()

    async def send(self, payload: Mapping[str, Any]) -> None:
        async with self._write_lock:
            self.send_raw_sync(payload)

    async def send_result(self, req_id: Any, result: Any) -> None:
        await self.send({"jsonrpc": "2.0", "id": req_id, "result": result})

    async def send_error(
        self,
        req_id: Any,
        code: int,
        message: str,
        data: Any = None,
    ) -> None:
        err: dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            err["data"] = data
        await self.send({"jsonrpc": "2.0", "id": req_id, "error": err})

    async def call_orchestrator(
        self,
        method: str,
        params: Mapping[str, Any],
        *,
        timeout_s: float = 60.0,
    ) -> Any:
        """Issue a reverse-RPC request (worker -> orchestrator) and await the response."""
        self._reverse_seq += 1
        req_id = f"worker_{self._reverse_seq}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending_reverse[req_id] = fut
        try:
            await self.send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": method,
                    "params": dict(params),
                }
            )
            return await asyncio.wait_for(fut, timeout=timeout_s)
        finally:
            self._pending_reverse.pop(req_id, None)

    def resolve_response(self, msg: Mapping[str, Any]) -> bool:
        req_id = str(msg.get("id", ""))
        fut = self._pending_reverse.get(req_id)
        if fut is None:
            return False
        if not fut.done():
            if "error" in msg and msg["error"] is not None:
                err = msg["error"]
                emsg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
                fut.set_exception(RuntimeError(f"orchestrator RPC error: {emsg}"))
            else:
                fut.set_result(msg.get("result"))
        return True


# --------------------------------------------------------------------------- Reverse-RPC Judge Shim
@dataclass
class _ShimMessage:
    content: str
    role: str = "assistant"


@dataclass
class _ShimChoice:
    message: _ShimMessage
    index: int = 0
    finish_reason: str = "stop"


@dataclass
class _ShimUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class _ShimChatCompletion:
    choices: list[_ShimChoice]
    id: str = "judge_rpc"
    model: str = "tsarena-judge-pool"
    usage: _ShimUsage = field(default_factory=_ShimUsage)


class _ReverseRPCCompletions:
    """OpenAI-compatible ``chat.completions`` surface backed by reverse-RPC ``judge``."""

    def __init__(self, channel: _StdioRPCChannel, *, is_async: bool = True) -> None:
        self._channel = channel
        self._is_async = is_async

    async def _acreate(
        self,
        *,
        model: str = "",
        messages: Sequence[Mapping[str, Any]] = (),
        **kwargs: Any,
    ) -> _ShimChatCompletion:
        norm_msgs = [_normalize_message_to_dict(m) for m in messages]
        params: dict[str, Any] = {
            "model": str(model),
            "messages": norm_msgs,
            "kwargs": {
                k: v
                for k, v in kwargs.items()
                if isinstance(v, (str, int, float, bool, list, dict, type(None)))
            },
        }
        res = await self._channel.call_orchestrator("judge", params)
        content = ""
        resp_model = str(model or "tsarena-judge-pool")
        if isinstance(res, Mapping):
            content = str(res.get("content", ""))
            resp_model = str(res.get("model", resp_model))
        else:
            content = str(res)
        return _ShimChatCompletion(
            choices=[_ShimChoice(message=_ShimMessage(content=content))],
            model=resp_model,
        )

    def create(
        self,
        *,
        model: str = "",
        messages: Sequence[Mapping[str, Any]] = (),
        **kwargs: Any,
    ) -> Any:
        if self._is_async:
            return self._acreate(model=model, messages=messages, **kwargs)
        # Sync caller inside worker: schedule onto running loop from a worker thread
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._acreate(model=model, messages=messages, **kwargs))
        fut = asyncio.run_coroutine_threadsafe(
            self._acreate(model=model, messages=messages, **kwargs), loop
        )
        return fut.result(timeout=60.0)


class _ReverseRPCChat:
    def __init__(self, channel: _StdioRPCChannel, *, is_async: bool = True) -> None:
        self.completions = _ReverseRPCCompletions(channel, is_async=is_async)


class ReverseRPCJudgeClient:
    """Drop-in OpenAI/AsyncOpenAI client shim forwarding judge calls over JSON-RPC."""

    def __init__(self, channel: _StdioRPCChannel, *, is_async: bool = True) -> None:
        self._channel = channel
        self._is_async = is_async
        self.chat = _ReverseRPCChat(channel, is_async=is_async)


def _install_judge_shims(env_obj: Any, channel: _StdioRPCChannel) -> int:
    """Patch JudgeRubric instances and openai client constructors to use ReverseRPCJudgeClient."""
    async_client = ReverseRPCJudgeClient(channel, is_async=True)
    sync_client = ReverseRPCJudgeClient(channel, is_async=False)
    patched = 0

    def _patch_rubric(rubric: Any) -> None:
        nonlocal patched
        if rubric is None:
            return
        if hasattr(rubric, "judge_client"):
            rubric.judge_client = async_client
            patched += 1
        if hasattr(rubric, "client") and "judge" in type(rubric).__name__.lower():
            rubric.client = async_client
            patched += 1
        for sub in getattr(rubric, "rubrics", None) or ():
            _patch_rubric(sub)

    _patch_rubric(getattr(env_obj, "rubric", None))
    if hasattr(env_obj, "judge_client"):
        env_obj.judge_client = async_client
        patched += 1

    # Also patch verifiers.JudgeRubric.__init__ default client if verifiers is loaded
    try:
        import verifiers as vf  # type: ignore[import-not-found]

        judge_cls = getattr(vf, "JudgeRubric", None)
        if judge_cls is not None and not getattr(judge_cls, "_tsarena_patched", False):
            orig_init = judge_cls.__init__

            def _patched_init(self: Any, *args: Any, **kwargs: Any) -> None:
                kwargs.setdefault("judge_client", async_client)
                orig_init(self, *args, **kwargs)
                self.judge_client = async_client

            judge_cls.__init__ = _patched_init
            judge_cls._tsarena_patched = True
    except Exception:
        pass

    # Provide sync/async factory attributes on module for any custom env helper
    _ = sync_client
    return patched


# --------------------------------------------------------------------------- Normalization helpers
def _normalize_tool_call_to_dict(tc: Any, idx: int = 0) -> dict[str, Any]:
    if isinstance(tc, Mapping):
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            name = str(fn.get("name", tc.get("name", "")))
            raw_args = fn.get("arguments", tc.get("arguments", "{}"))
        else:
            name = str(tc.get("name", ""))
            raw_args = tc.get("arguments", "{}")
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, sort_keys=True)
        cid = str(tc.get("id") or f"call_{idx}")
    else:
        cid = str(getattr(tc, "id", None) or f"call_{idx}")
        fn = getattr(tc, "function", None)
        if fn is not None:
            name = str(getattr(fn, "name", ""))
            raw_args = getattr(fn, "arguments", "{}")
        else:
            name = str(getattr(tc, "name", ""))
            raw_args = getattr(tc, "arguments", "{}")
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, sort_keys=True)
    return {
        "id": cid,
        "type": "function",
        "name": name,
        "arguments": args_str,
        "function": {"name": name, "arguments": args_str},
    }


def _normalize_message_to_dict(msg: Any) -> dict[str, Any]:
    if isinstance(msg, str):
        return {"role": "user", "content": msg}
    if isinstance(msg, Mapping):
        out: dict[str, Any] = {
            "role": str(msg.get("role", "user")),
            "content": msg.get("content", ""),
        }
        if msg.get("tool_calls"):
            out["tool_calls"] = [
                _normalize_tool_call_to_dict(tc, i)
                for i, tc in enumerate(msg["tool_calls"])
            ]
        if "tool_call_id" in msg and msg["tool_call_id"] is not None:
            out["tool_call_id"] = str(msg["tool_call_id"])
        if "name" in msg and msg["name"] is not None:
            out["name"] = str(msg["name"])
        return out
    # Pydantic model or object (verifiers 0.1.14 / v1)
    if hasattr(msg, "model_dump"):
        dumped = msg.model_dump(exclude_none=True)
        return _normalize_message_to_dict(dumped)
    out = {
        "role": str(getattr(msg, "role", "user")),
        "content": getattr(msg, "content", ""),
    }
    tcs = getattr(msg, "tool_calls", None)
    if tcs:
        out["tool_calls"] = [_normalize_tool_call_to_dict(tc, i) for i, tc in enumerate(tcs)]
    tcid = getattr(msg, "tool_call_id", None)
    if tcid is not None:
        out["tool_call_id"] = str(tcid)
    return out


def _normalize_messages_to_dicts(messages: Any) -> list[dict[str, Any]]:
    if messages is None:
        return []
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    if isinstance(messages, Mapping):
        return [_normalize_message_to_dict(messages)]
    return [_normalize_message_to_dict(m) for m in messages]


def _normalize_tools_to_oai(tools: Any) -> list[dict[str, Any]]:
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for t in tools:
        if isinstance(t, Mapping):
            if t.get("type") == "function" and isinstance(t.get("function"), Mapping):
                out.append(dict(t))
            elif "name" in t:
                out.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(t["name"]),
                            "description": str(t.get("description", "")),
                            "parameters": dict(
                                t.get("parameters") or {"type": "object", "properties": {}}
                            ),
                        },
                    }
                )
        elif hasattr(t, "name"):
            params = getattr(t, "parameters", None)
            if hasattr(params, "model_dump"):
                params = params.model_dump()
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(getattr(t, "name")),
                        "description": str(getattr(t, "description", "") or ""),
                        "parameters": dict(params or {"type": "object", "properties": {}}),
                    },
                }
            )
    return out


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


# --------------------------------------------------------------------------- Rollout session state
@dataclass
class _LegacySession:
    rollout_id: str
    task_index: int
    state: Any
    messages: list[dict[str, Any]]
    prompt_len: int
    tools: list[dict[str, Any]]
    max_turns: int
    turns: int = 0
    done: bool = False
    is_single_turn: bool = False
    is_tool_env: bool = False
    use_pydantic_messages: bool = False


@dataclass
class _V1Session:
    rollout_id: str
    task_index: int
    task: Any
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    max_turns: int
    turns: int = 0
    done: bool = False


# --------------------------------------------------------------------------- Dummy client for legacy init_state
class _DummyLegacyClient:
    """Minimal placeholder client passed to ``env.init_state()`` (never called for model gen)."""

    def __init__(self) -> None:
        self.api_key = "tsarena-bridge-unused"
        self.base_url = "http://127.0.0.1:0/v1"


# --------------------------------------------------------------------------- Worker Engine
class VerifiersWorker:
    """Loads one pinned verifiers environment (legacy or v1) and serves JSON-RPC calls."""

    def __init__(self, channel: _StdioRPCChannel) -> None:
        self.channel = channel
        self.loader_mode: str = "auto"
        self.verifiers_version: str = "unknown"
        self.env_id: str = ""
        self.env: Any = None
        self.dataset: list[Any] = []
        self.v1_tasks: list[Any] = []
        self.max_turns: int = 10
        self._legacy_sessions: dict[str, _LegacySession] = {}
        self._v1_sessions: dict[str, _V1Session] = {}
        self._closed = False

    def _detect_verifiers_version(self) -> tuple[str, bool, bool]:
        """Return ``(version_str, has_legacy_api, has_v1_api)``."""
        try:
            import verifiers as vf  # type: ignore[import-not-found]

            ver = str(getattr(vf, "__version__", "unknown"))
            has_legacy = hasattr(vf, "Environment") or hasattr(vf, "MultiTurnEnv")
            has_v1 = False
            try:
                import verifiers.v1  # type: ignore[import-not-found]  # noqa: F401

                has_v1 = True
            except Exception:
                has_v1 = False
            return ver, has_legacy, has_v1
        except ImportError:
            return "mock", False, False

    def _import_env_module(self, env_id: str, package: str | None = None) -> Any:
        candidates: list[str] = []
        if package:
            candidates.append(package)
            candidates.append(package.replace("-", "_"))
        if env_id:
            if ":" in env_id:
                candidates.append(env_id.split(":", 1)[0])
            short = env_id.split("/")[-1]
            candidates.append(short)
            candidates.append(short.replace("-", "_"))

        seen: set[str] = set()
        last_err: Exception | None = None
        for mod_name in candidates:
            if not mod_name or mod_name in seen:
                continue
            seen.add(mod_name)
            try:
                return importlib.import_module(mod_name)
            except Exception as exc:
                last_err = exc
        raise ImportError(
            f"Could not import environment module for env_id={env_id!r}, "
            f"package={package!r} (tried {sorted(seen)}): {last_err}"
        )

    def _is_v1_object(self, obj: Any) -> bool:
        cls_name = type(obj).__name__
        mod_name = type(obj).__module__ or ""
        if "verifiers.v1" in mod_name:
            return True
        if hasattr(obj, "load") and not hasattr(obj, "env_response") and not hasattr(obj, "rubric"):
            return True
        if cls_name.endswith("Taskset"):
            return True
        return False

    async def handle_init(self, params: Mapping[str, Any]) -> dict[str, Any]:
        env_id = str(params.get("env_id") or "")
        package = params.get("package")
        env_args = dict(params.get("env_args") or {})
        requested_mode = str(params.get("loader_mode") or "auto").lower()
        eval_split = bool(params.get("eval_split", True))
        seed = params.get("seed")
        max_tasks = int(params.get("max_tasks") or 0)

        self.env_id = env_id
        ver, has_legacy, has_v1 = self._detect_verifiers_version()
        self.verifiers_version = ver

        mod = self._import_env_module(env_id, str(package) if package else None)

        # Resolve callable / class from module
        loaded_obj: Any = None
        if ":" in env_id:
            _, attr_name = env_id.split(":", 1)
            fn = getattr(mod, attr_name)
            loaded_obj = fn(**env_args) if callable(fn) else fn
        elif requested_mode == "v1":
            loaded_obj = await self._load_v1_from_module(mod, env_args)
        elif requested_mode == "legacy":
            if hasattr(mod, "load_environment"):
                loaded_obj = mod.load_environment(**env_args)
            else:
                raise RuntimeError(f"Module {mod.__name__} has no load_environment() for legacy mode")
        else:
            # auto mode: check load_environment first, then v1 Taskset
            if hasattr(mod, "load_environment"):
                loaded_obj = mod.load_environment(**env_args)
            elif hasattr(mod, "load_taskset"):
                loaded_obj = mod.load_taskset(**env_args)
            else:
                loaded_obj = await self._load_v1_from_module(mod, env_args)

        if requested_mode == "v1" or (requested_mode == "auto" and self._is_v1_object(loaded_obj)):
            self.loader_mode = "v1"
            self.env = loaded_obj
            tasks = await self._materialize_v1_tasks(loaded_obj, max_tasks=max_tasks)
            self.v1_tasks = tasks
            self.max_turns = int(params.get("max_turns") or 10)
            patched = _install_judge_shims(loaded_obj, self.channel)
            return {
                "protocol_version": PROTOCOL_VERSION,
                "verifiers_version": self.verifiers_version,
                "loader_mode": "v1",
                "env_class": type(loaded_obj).__name__,
                "dataset_size": len(self.v1_tasks),
                "max_turns": self.max_turns,
                "tools": [],
                "judge_shims_patched": patched,
            }

        # Legacy verifiers 0.1.x (or mock legacy env)
        self.loader_mode = "legacy"
        self.env = loaded_obj
        patched = _install_judge_shims(loaded_obj, self.channel)
        self.dataset = self._materialize_legacy_dataset(
            loaded_obj, eval_split=eval_split, seed=seed, max_tasks=max_tasks
        )
        raw_max_turns = getattr(loaded_obj, "max_turns", None)
        if isinstance(raw_max_turns, int) and raw_max_turns > 0:
            self.max_turns = raw_max_turns
        elif "singleturn" in type(loaded_obj).__name__.lower():
            self.max_turns = 1
        else:
            self.max_turns = int(params.get("max_turns") or 10)

        tools = self._extract_env_tools(loaded_obj, None)
        return {
            "protocol_version": PROTOCOL_VERSION,
            "verifiers_version": self.verifiers_version,
            "loader_mode": "legacy",
            "env_class": type(loaded_obj).__name__,
            "dataset_size": len(self.dataset),
            "max_turns": self.max_turns,
            "tools": tools,
            "judge_shims_patched": patched,
        }

    async def _load_v1_from_module(self, mod: Any, env_args: Mapping[str, Any]) -> Any:
        if hasattr(mod, "load_taskset"):
            return mod.load_taskset(**env_args)

        # Try official verifiers.v1 entry-point / taskset_class loader first
        try:
            from verifiers.v1.utils import loaders as v1_loaders  # type: ignore[import-not-found]

            for candidate_id in (self.env_id, self.env_id.split("/")[-1], mod.__name__, mod.__name__.replace("_", "-")):
                if not candidate_id:
                    continue
                try:
                    ts_cls = v1_loaders.taskset_class(candidate_id)
                    cfg_cls = v1_loaders.taskset_config_type(candidate_id)
                    cfg = cfg_cls(id=candidate_id, **env_args)
                    return ts_cls(cfg)
                except Exception:
                    continue
        except Exception:
            pass

        # Discover a verifiers.v1.Taskset subclass in the module or its submodules
        v1_taskset_base: Any = None
        try:
            from verifiers.v1.taskset import Taskset as V1Taskset  # type: ignore[import-not-found]

            v1_taskset_base = V1Taskset
        except Exception:
            v1_taskset_base = None

        modules_to_scan = [mod]
        if hasattr(mod, "__path__"):
            import pkgutil

            for info in pkgutil.walk_packages(mod.__path__, prefix=f"{mod.__name__}."):
                try:
                    modules_to_scan.append(importlib.import_module(info.name))
                except Exception:
                    continue

        for scan_mod in modules_to_scan:
            for _, obj in inspect.getmembers(scan_mod, inspect.isclass):
                obj_mod = getattr(obj, "__module__", "") or ""
                if obj_mod.startswith("verifiers."):
                    continue
                if v1_taskset_base is not None and issubclass(obj, v1_taskset_base) and obj is not v1_taskset_base:
                    cfg_cls = getattr(obj, "config_type", None)
                    if callable(cfg_cls):
                        cfg_cls = cfg_cls()
                    if cfg_cls is not None:
                        try:
                            cfg = cfg_cls(id=mod.__name__, **env_args)
                        except Exception:
                            cfg = cfg_cls(**env_args)
                        return obj(cfg)
                    return obj(**env_args)
                if obj.__name__.endswith("Taskset") and obj_mod.startswith(mod.__name__):
                    return obj(**env_args)

        if hasattr(mod, "load_environment"):
            return mod.load_environment(**env_args)
        raise RuntimeError(f"Could not find v1 Taskset or load_environment in module {mod.__name__}")

    async def _materialize_v1_tasks(self, taskset: Any, *, max_tasks: int = 0) -> list[Any]:
        if hasattr(taskset, "load"):
            loaded = await _maybe_await(taskset.load())
        elif hasattr(taskset, "tasks"):
            loaded = taskset.tasks
        else:
            loaded = []

        tasks: list[Any] = []
        if inspect.isasyncgen(loaded) or hasattr(loaded, "__aiter__"):
            async for item in loaded:
                tasks.append(item)
                if max_tasks > 0 and len(tasks) >= max_tasks:
                    break
        else:
            for item in loaded:
                tasks.append(item)
                if max_tasks > 0 and len(tasks) >= max_tasks:
                    break
        return tasks

    def _materialize_legacy_dataset(
        self,
        env: Any,
        *,
        eval_split: bool,
        seed: int | None,
        max_tasks: int,
    ) -> list[dict[str, Any]]:
        ds: Any = None
        n_arg = max_tasks if max_tasks > 0 else -1
        if eval_split and hasattr(env, "get_eval_dataset"):
            try:
                ds = env.get_eval_dataset(n=n_arg, seed=seed)
            except TypeError:
                try:
                    ds = env.get_eval_dataset()
                except Exception:
                    ds = None
            except Exception:
                ds = None
        if ds is None and hasattr(env, "get_dataset"):
            try:
                ds = env.get_dataset(n=n_arg, seed=seed)
            except TypeError:
                ds = env.get_dataset()
        if ds is None:
            ds = getattr(env, "eval_dataset", None) or getattr(env, "dataset", None) or []

        rows: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            if max_tasks > 0 and idx >= max_tasks:
                break
            rows.append(dict(row) if isinstance(row, Mapping) else {"prompt": str(row)})
        return rows

    def _extract_env_tools(self, env: Any, state: Any) -> list[dict[str, Any]]:
        if isinstance(state, Mapping) and state.get("tool_defs"):
            return _normalize_tools_to_oai(state["tool_defs"])
        if getattr(env, "oai_tools", None):
            return _normalize_tools_to_oai(env.oai_tools)
        if getattr(env, "tool_defs", None):
            return _normalize_tools_to_oai(env.tool_defs)
        return []

    async def handle_list_tasks(self, params: Mapping[str, Any]) -> dict[str, Any]:
        offset = max(0, int(params.get("offset") or 0))
        limit = int(params.get("limit") or 100)
        if self.loader_mode == "v1":
            total = len(self.v1_tasks)
            slice_items = self.v1_tasks[offset : offset + limit]
            tasks = []
            for i, t in enumerate(slice_items, start=offset):
                data = getattr(t, "data", t)
                tid = str(getattr(data, "id", getattr(t, "key", i)))
                name = str(getattr(data, "name", tid))
                tasks.append({"index": i, "id": tid, "name": name})
            return {"total": total, "tasks": tasks}

        total = len(self.dataset)
        slice_rows = self.dataset[offset : offset + limit]
        tasks = []
        for i, row in enumerate(slice_rows, start=offset):
            tid = str(row.get("example_id", row.get("id", i)))
            tasks.append({"index": i, "id": tid, "task": row.get("task", self.env_id)})
        return {"total": total, "tasks": tasks}

    async def handle_reset(self, params: Mapping[str, Any]) -> dict[str, Any]:
        task_index = int(params.get("task_index", 0))
        rollout_id = str(params.get("rollout_id") or uuid.uuid4().hex)
        include_oracle_info = bool(params.get("include_oracle_info", False))

        if self.loader_mode == "v1":
            return await self._reset_v1(
                rollout_id, task_index, include_oracle_info=include_oracle_info
            )
        return await self._reset_legacy(
            rollout_id, task_index, include_oracle_info=include_oracle_info
        )

    async def _reset_v1(
        self,
        rollout_id: str,
        task_index: int,
        *,
        include_oracle_info: bool = False,
    ) -> dict[str, Any]:
        if task_index < 0 or task_index >= len(self.v1_tasks):
            raise IndexError(f"task_index {task_index} out of range (0..{len(self.v1_tasks) - 1})")
        task = self.v1_tasks[task_index]
        data = getattr(task, "data", task)
        prompt = getattr(data, "prompt", "")
        sys_prompt = getattr(data, "system_prompt", None)
        messages: list[dict[str, Any]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": str(sys_prompt)})
        if isinstance(prompt, list):
            messages.extend(_normalize_messages_to_dicts(prompt))
        else:
            messages.append({"role": "user", "content": str(prompt)})

        tools = _normalize_tools_to_oai(getattr(task, "tools", None))
        session = _V1Session(
            rollout_id=rollout_id,
            task_index=task_index,
            task=task,
            messages=list(messages),
            tools=tools,
            max_turns=self.max_turns,
        )
        self._v1_sessions[rollout_id] = session
        info: dict[str, Any] = {
            "task_index": task_index,
            "task_id": str(getattr(data, "id", task_index)),
            "loader_mode": "v1",
        }
        if include_oracle_info:
            if hasattr(data, "answer"):
                info["oracle_answer"] = _json_safe(getattr(data, "answer"))
            elif hasattr(data, "expected"):
                info["oracle_answer"] = _json_safe(getattr(data, "expected"))
        return {
            "rollout_id": rollout_id,
            "messages": messages,
            "tools": tools,
            "max_turns": session.max_turns,
            "info": info,
        }

    async def _reset_legacy(
        self,
        rollout_id: str,
        task_index: int,
        *,
        include_oracle_info: bool = False,
    ) -> dict[str, Any]:
        if task_index < 0 or task_index >= len(self.dataset):
            raise IndexError(f"task_index {task_index} out of range (0..{len(self.dataset) - 1})")
        row = dict(self.dataset[task_index])
        row.setdefault("example_id", task_index)
        row.setdefault("answer", "")
        row.setdefault("info", {})

        # Ensure prompt is formatted as messages
        raw_prompt = row.get("prompt")
        if raw_prompt is None and "question" in row:
            raw_prompt = [{"role": "user", "content": str(row["question"])}]
            row["prompt"] = raw_prompt

        use_pydantic = False
        state: Any
        if hasattr(self.env, "init_state"):
            client_arg: Any = _DummyLegacyClient()
            # In verifiers 0.1.14, init_state calls resolve_client(client) which accepts ClientConfig
            try:
                import verifiers as vf  # type: ignore[import-not-found]

                if hasattr(vf, "ClientConfig"):
                    client_arg = vf.ClientConfig(
                        api_base_url="http://127.0.0.1:0/v1",
                        api_key_var="TSARENA_BRIDGE_UNUSED_KEY",
                    )
                    use_pydantic = hasattr(vf, "AssistantMessage")
            except Exception:
                pass
            state = await _maybe_await(
                self.env.init_state(row, client_arg, "tsarena-bridge", {})
            )
        else:
            state = {
                "prompt": raw_prompt,
                "answer": row.get("answer", ""),
                "info": dict(row.get("info") or {}) if isinstance(row.get("info"), Mapping) else row.get("info"),
                "task": row.get("task", "default"),
                "example_id": row.get("example_id", task_index),
                "trajectory": [],
                "completion": [],
                "is_completed": False,
            }

        if hasattr(self.env, "setup_state"):
            res = await _maybe_await(self.env.setup_state(state))
            if res is not None:
                state = res

        # Ensure system_prompt is prepended if not already in state["prompt"]
        init_msgs = _normalize_messages_to_dicts(state.get("prompt", raw_prompt))
        sys_prompt = getattr(self.env, "system_prompt", None)
        if sys_prompt and (not init_msgs or init_msgs[0].get("role") != "system"):
            init_msgs = [{"role": "system", "content": str(sys_prompt)}] + init_msgs

        tools = self._extract_env_tools(self.env, state)
        cls_names = [c.__name__.lower() for c in type(self.env).__mro__]
        is_single_turn = any("singleturn" in n for n in cls_names)
        is_tool_env = any("toolenv" in n for n in cls_names) or bool(tools)

        session = _LegacySession(
            rollout_id=rollout_id,
            task_index=task_index,
            state=state,
            messages=list(init_msgs),
            prompt_len=len(init_msgs),
            tools=tools,
            max_turns=1 if is_single_turn else self.max_turns,
            is_single_turn=is_single_turn,
            is_tool_env=is_tool_env,
            use_pydantic_messages=use_pydantic,
        )
        self._legacy_sessions[rollout_id] = session
        info_out: dict[str, Any] = {
            "task_index": task_index,
            "example_id": row.get("example_id", task_index),
            "loader_mode": "legacy",
            "is_single_turn": is_single_turn,
            "is_tool_env": is_tool_env,
        }
        if include_oracle_info:
            info_out["oracle_answer"] = _json_safe(state.get("answer", row.get("answer", "")))
            info_out["oracle_info"] = _json_safe(state.get("info", row.get("info", {})))
        return {
            "rollout_id": rollout_id,
            "messages": init_msgs,
            "tools": tools,
            "max_turns": session.max_turns,
            "info": info_out,
        }

    def _to_verifiers_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        use_pydantic: bool,
    ) -> list[Any]:
        if not use_pydantic:
            out: list[dict[str, Any]] = []
            for m in messages:
                d: dict[str, Any] = {"role": str(m.get("role", "user")), "content": m.get("content", "")}
                if m.get("tool_calls"):
                    d["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc.get("function", {}).get("name", tc.get("name", "")),
                                "arguments": tc.get("function", {}).get("arguments", tc.get("arguments", "{}")),
                            },
                        }
                        for tc in m["tool_calls"]
                    ]
                if "tool_call_id" in m:
                    d["tool_call_id"] = m["tool_call_id"]
                out.append(d)
            return out

        import verifiers as vf  # type: ignore[import-not-found]

        result: list[Any] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = m.get("content", "")
            if role == "system":
                result.append(vf.SystemMessage(role="system", content=content))
            elif role == "user":
                result.append(vf.UserMessage(role="user", content=content))
            elif role == "tool":
                result.append(
                    vf.ToolMessage(
                        role="tool",
                        content=str(content),
                        tool_call_id=str(m.get("tool_call_id", "")),
                    )
                )
            elif role == "assistant":
                raw_tcs = m.get("tool_calls") or []
                vf_tcs = None
                if raw_tcs:
                    vf_tcs = []
                    for i, tc in enumerate(raw_tcs):
                        norm = _normalize_tool_call_to_dict(tc, i)
                        vf_tcs.append(
                            vf.ToolCall(
                                id=norm["id"],
                                name=norm["name"],
                                arguments=norm["arguments"],
                            )
                        )
                result.append(
                    vf.AssistantMessage(
                        role="assistant",
                        content=content if content is not None else "",
                        tool_calls=vf_tcs,
                    )
                )
            else:
                result.append(vf.UserMessage(role="user", content=str(content)))
        return result

    async def handle_step(self, params: Mapping[str, Any]) -> dict[str, Any]:
        rollout_id = str(params["rollout_id"])
        raw_asst = params.get("assistant_message")
        if raw_asst is None:
            raw_asst = {
                "role": "assistant",
                "content": params.get("content", ""),
                "tool_calls": params.get("tool_calls") or [],
            }
        asst_msg = _normalize_message_to_dict(raw_asst)
        asst_msg["role"] = "assistant"

        if self.loader_mode == "v1":
            return await self._step_v1(rollout_id, asst_msg)
        return await self._step_legacy(rollout_id, asst_msg)

    async def _step_v1(self, rollout_id: str, asst_msg: dict[str, Any]) -> dict[str, Any]:
        session = self._v1_sessions.get(rollout_id)
        if session is None:
            raise KeyError(f"Unknown rollout_id: {rollout_id}")
        session.messages.append(asst_msg)
        session.turns += 1
        # Tier 1 v1 single-agent envs without toolsets complete in 1 turn
        session.done = True
        return {
            "messages": [],
            "done": True,
            "info": {"turns": session.turns},
        }

    async def _step_legacy(self, rollout_id: str, asst_msg: dict[str, Any]) -> dict[str, Any]:
        session = self._legacy_sessions.get(rollout_id)
        if session is None:
            raise KeyError(f"Unknown rollout_id: {rollout_id}")

        prompt_before = list(session.messages)
        session.messages.append(asst_msg)
        session.turns += 1

        # Record trajectory step on state so verifiers stop conditions & rubrics see it
        vf_prompt = self._to_verifiers_messages(
            prompt_before, use_pydantic=session.use_pydantic_messages
        )
        vf_asst = self._to_verifiers_messages(
            [asst_msg], use_pydantic=session.use_pydantic_messages
        )
        traj = session.state.get("trajectory")
        if not isinstance(traj, list):
            traj = []
            session.state["trajectory"] = traj
        traj.append(
            {
                "prompt": vf_prompt,
                "completion": vf_asst,
                "response": None,
                "tokens": None,
                "reward": None,
                "advantage": None,
                "is_truncated": False,
                "extras": {},
            }
        )
        # Keep state["completion"] synced with all messages after initial prompt
        session.state["completion"] = self._to_verifiers_messages(
            session.messages[session.prompt_len :],
            use_pydantic=session.use_pydantic_messages,
        )

        # SingleTurnEnv finishes immediately after first assistant turn
        if session.is_single_turn:
            session.done = True
            session.state["is_completed"] = True
            return {"messages": [], "done": True, "info": {"turns": session.turns}}

        # ToolEnv finishes when assistant emits no tool_calls
        if session.is_tool_env and not asst_msg.get("tool_calls"):
            session.done = True
            session.state["is_completed"] = True
            return {"messages": [], "done": True, "info": {"turns": session.turns, "stop": "no_tool_calls"}}

        # Check env.is_completed(state) before calling env_response
        if await self._check_legacy_completed(session):
            session.done = True
            return {"messages": [], "done": True, "info": {"turns": session.turns, "stop": "is_completed"}}

        if session.turns >= session.max_turns:
            session.done = True
            session.state["is_completed"] = True
            return {"messages": [], "done": True, "info": {"turns": session.turns, "stop": "max_turns"}}

        # Call env.env_response(messages, state)
        vf_all = self._to_verifiers_messages(
            session.messages, use_pydantic=session.use_pydantic_messages
        )
        raw_env_resp = await _maybe_await(self.env.env_response(vf_all, session.state))
        env_msgs = _normalize_messages_to_dicts(raw_env_resp)
        session.messages.extend(env_msgs)
        session.state["completion"] = self._to_verifiers_messages(
            session.messages[session.prompt_len :],
            use_pydantic=session.use_pydantic_messages,
        )

        done = bool(session.state.get("final_env_response") is not None)
        if not done:
            done = await self._check_legacy_completed(session)
        if session.turns >= session.max_turns:
            done = True
        session.done = done
        return {
            "messages": env_msgs,
            "done": done,
            "info": {"turns": session.turns},
        }

    async def _check_legacy_completed(self, session: _LegacySession) -> bool:
        if session.state.get("is_completed"):
            return True
        if not hasattr(self.env, "is_completed"):
            return False
        try:
            return bool(await _maybe_await(self.env.is_completed(session.state)))
        except Exception as exc:
            _log(f"is_completed check raised {type(exc).__name__}: {exc}")
            return False

    async def handle_score(self, params: Mapping[str, Any]) -> dict[str, Any]:
        rollout_id = str(params["rollout_id"])
        if self.loader_mode == "v1":
            return await self._score_v1(rollout_id)
        return await self._score_legacy(rollout_id)

    async def _score_v1(self, rollout_id: str) -> dict[str, Any]:
        session = self._v1_sessions.pop(rollout_id, None)
        if session is None:
            raise KeyError(f"Unknown rollout_id: {rollout_id}")

        asst_texts = [
            str(m.get("content", ""))
            for m in session.messages
            if m.get("role") == "assistant"
        ]
        last_reply = asst_texts[-1] if asst_texts else ""

        trace: Any
        try:
            from verifiers.v1 import graph as v1_graph  # type: ignore[import-not-found]
            from verifiers.v1 import trace as v1_trace  # type: ignore[import-not-found]
            from verifiers.v1 import types as v1_types  # type: ignore[import-not-found]

            nodes = []
            for idx, m in enumerate(session.messages):
                role = str(m.get("role", "user"))
                content = str(m.get("content", ""))
                parent = None if idx == 0 else idx - 1
                if role == "system":
                    msg_obj = v1_types.SystemMessage(role="system", content=content)
                elif role == "assistant":
                    msg_obj = v1_types.AssistantMessage(role="assistant", content=content)
                elif role == "tool":
                    msg_obj = v1_types.ToolMessage(
                        role="tool",
                        content=content,
                        tool_call_id=str(m.get("tool_call_id", "")),
                    )
                else:
                    msg_obj = v1_types.UserMessage(role="user", content=content)
                nodes.append(v1_graph.MessageNode(parent=parent, message=msg_obj))

            data = getattr(session.task, "data", None)
            trace = v1_trace.Trace(
                task=v1_trace.TraceTask(
                    type=type(session.task).__name__,
                    data=data,
                    key=str(getattr(session.task, "key", session.task_index)),
                    hash=str(getattr(session.task, "hash", "")),
                ),
                agent=v1_trace.AgentInfo(config={}),
                nodes=nodes,
                root_reply=last_reply,
                is_completed=True,
                ok=True,
            )
        except Exception:
            # Lightweight trace object for mock v1 tasks in unit tests
            @dataclass
            class _MockV1Trace:
                messages: list[dict[str, Any]]
                last_reply: str
                rewards: dict[str, float] = field(default_factory=dict)
                metrics: dict[str, Any] = field(default_factory=dict)

                def record_reward(self, name: str, value: float, weight: float = 1.0) -> None:
                    self.rewards[name] = float(value) * float(weight)

                def record_metric(self, name: str, value: Any) -> None:
                    self.metrics[name] = value

                @property
                def reward(self) -> float:
                    return float(sum(self.rewards.values()))

            trace = _MockV1Trace(messages=session.messages, last_reply=last_reply)

        await _maybe_await(session.task.score(trace))
        reward = float(getattr(trace, "reward", 0.0) or 0.0)
        raw_metrics = getattr(trace, "metrics", {}) or {}
        metrics = {str(k): _json_safe(v) for k, v in raw_metrics.items()}
        raw_rewards = getattr(trace, "rewards", {}) or {}
        for k, v in raw_rewards.items():
            val = getattr(v, "value", v)
            metrics.setdefault(f"reward/{k}", _json_safe(val))
        return {
            "reward": reward,
            "metrics": metrics,
            "info": {"turns": session.turns, "loader_mode": "v1"},
        }

    async def _score_legacy(self, rollout_id: str) -> dict[str, Any]:
        session = self._legacy_sessions.pop(rollout_id, None)
        if session is None:
            raise KeyError(f"Unknown rollout_id: {rollout_id}")

        state = session.state
        state["is_completed"] = True
        state["completion"] = self._to_verifiers_messages(
            session.messages[session.prompt_len :],
            use_pydantic=session.use_pydantic_messages,
        )

        rubric = getattr(self.env, "rubric", None)
        if rubric is not None and hasattr(rubric, "score_rollout"):
            sig = inspect.signature(rubric.score_rollout)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if len(params) >= 2:
                await _maybe_await(rubric.score_rollout(state, asyncio.Semaphore(1)))
            else:
                await _maybe_await(rubric.score_rollout(state))
        elif hasattr(self.env, "score_rollout"):
            await _maybe_await(self.env.score_rollout(state))

        reward = float(state.get("reward") or 0.0)
        raw_metrics = state.get("metrics") or {}
        metrics = {str(k): _json_safe(v) for k, v in raw_metrics.items()}
        return {
            "reward": reward,
            "metrics": metrics,
            "info": {"turns": session.turns, "loader_mode": "legacy"},
        }

    async def handle_close(self, _params: Mapping[str, Any]) -> dict[str, Any]:
        self._closed = True
        self._legacy_sessions.clear()
        self._v1_sessions.clear()
        return {"ok": True}

    async def dispatch(self, method: str, params: Mapping[str, Any]) -> Any:
        if method in ("init", "load"):
            return await self.handle_init(params)
        if method == "list_tasks":
            return await self.handle_list_tasks(params)
        if method == "reset":
            return await self.handle_reset(params)
        if method in ("step", "env_response"):
            return await self.handle_step(params)
        if method == "score":
            return await self.handle_score(params)
        if method == "close":
            return await self.handle_close(params)
        if method == "ping":
            return {"pong": True, "protocol_version": PROTOCOL_VERSION}
        raise ValueError(f"Unknown JSON-RPC method: {method!r}")


def _json_safe(v: Any) -> Any:
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, Mapping):
        return {str(k): _json_safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(item) for item in v]
    return str(v)


async def _serve() -> int:
    channel = _StdioRPCChannel()
    worker = VerifiersWorker(channel)
    loop = asyncio.get_running_loop()
    in_flight: set[asyncio.Task[Any]] = set()

    async def _handle_request(msg: Mapping[str, Any]) -> None:
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}
        try:
            if not isinstance(params, Mapping):
                raise ValueError("JSON-RPC params must be an object")
            result = await worker.dispatch(method, params)
            if req_id is not None:
                await channel.send_result(req_id, result)
        except Exception as exc:
            tb = traceback.format_exc(limit=8)
            _log(f"RPC error in {method}: {exc}\n{tb}")
            if req_id is not None:
                await channel.send_error(req_id, -32000, f"{type(exc).__name__}: {exc}")

    while not worker._closed:
        raw_line = await loop.run_in_executor(None, sys.stdin.buffer.readline)
        if not raw_line:
            break
        if len(raw_line) > MAX_LINE_BYTES:
            _log(f"Dropping oversized stdin line ({len(raw_line)} bytes)")
            continue
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            await channel.send_error(None, -32700, f"Parse error: {exc}")
            continue
        if not isinstance(msg, Mapping):
            await channel.send_error(None, -32600, "Invalid Request: expected JSON object")
            continue

        # Demultiplex reverse-RPC responses vs orchestrator requests
        if "method" not in msg and ("result" in msg or "error" in msg):
            channel.resolve_response(msg)
            continue

        task = asyncio.create_task(_handle_request(msg))
        in_flight.add(task)
        task.add_done_callback(in_flight.discard)

        if msg.get("method") == "close":
            await task
            break

    if in_flight:
        await asyncio.gather(*in_flight, return_exceptions=True)
    return 0


def main() -> int:
    _ensure_writable_hf_cache()
    # Ensure no stdout buffering issues
    try:
        return asyncio.run(_serve())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
