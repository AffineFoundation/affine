"""Lium CLI adapter (lium 0.54.0), pod access/tunnel abstractions, and secret redaction."""

from __future__ import annotations

import asyncio
import json
import re
import socket
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence


# --------------------------------------------------------------------------- redaction
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")
_URL_HOST_RE = re.compile(r"https?://[^\s/\"']+")
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)


def redact_text(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove tokens, URLs, IPv4 addresses, and explicit secret strings from text."""
    out = text
    for sec in secrets:
        if sec:
            out = out.replace(sec, "[REDACTED]")
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _URL_HOST_RE.sub("[REDACTED_ENDPOINT]", out)
    out = _IPV4_RE.sub("[REDACTED_ADDR]", out)
    return out


# --------------------------------------------------------------------------- Lium CLI adapter
class LiumCLIError(RuntimeError):
    """Raised when a lium CLI invocation returns a non-zero exit code."""

    def __init__(self, message: str, *, exit_code: int = 1, stderr: str = "") -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.stderr = stderr


@dataclass(frozen=True)
class CommandResult:
    stdout: str
    stderr: str
    exit_code: int


class LiumAdapter(Protocol):
    """Mockable protocol wrapping all lium 0.54.0 CLI interactions."""

    async def ls(self) -> list[dict[str, Any]]: ...

    async def up(
        self,
        node_id: str,
        *,
        name: str,
        ttl: str = "3h",
        timeout: int | None = None,
        budget: float | None = None,
    ) -> dict[str, Any]: ...

    async def ps(self) -> list[dict[str, Any]]: ...

    async def rm(self, name: str) -> dict[str, Any]: ...

    async def exec(self, target: str, cmd: str, *, stdin: str | None = None) -> CommandResult: ...

    async def scp(self, target: str, src: str, dst: str) -> CommandResult: ...

    async def describe(self, pod: str) -> dict[str, Any]: ...

    async def record(self, pod: str) -> dict[str, Any]: ...

    async def start_port_forward(
        self, target: str, local_port: int, remote_port: int
    ) -> asyncio.subprocess.Process: ...


class LiumCLI:
    """Async subprocess adapter for the ``lium`` CLI (argv lists, no shell=True)."""

    def __init__(self, lium_bin: str = "lium", *, default_timeout_s: float = 120.0) -> None:
        self.lium_bin = lium_bin
        self.default_timeout_s = default_timeout_s

    async def _run(
        self,
        argv: Sequence[str],
        *,
        stdin: str | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdin_b = stdin.encode("utf-8") if stdin is not None else None
        t = self.default_timeout_s if timeout is None else timeout
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(input=stdin_b), timeout=t)
            rc = int(proc.returncode if proc.returncode is not None else -1)
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.communicate()
            raise LiumCLIError(f"lium command timed out after {t}s", exit_code=-1)
        return CommandResult(
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            exit_code=rc,
        )

    @staticmethod
    def _parse_json_output(raw: str, fallback: Any) -> Any:
        text = raw.strip()
        if not text:
            return fallback
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Handle CLI output with leading/trailing log lines around JSON
            for start_ch, end_ch in (("[", "]"), ("{", "}")):
                i = text.find(start_ch)
                j = text.rfind(end_ch)
                if i != -1 and j > i:
                    try:
                        return json.loads(text[i : j + 1])
                    except json.JSONDecodeError:
                        pass
            return fallback

    async def ls(self) -> list[dict[str, Any]]:
        res = await self._run([self.lium_bin, "ls", "--json"])
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium ls failed (rc={res.exit_code})", exit_code=res.exit_code, stderr=res.stderr
            )
        parsed = self._parse_json_output(res.stdout, [])
        return parsed if isinstance(parsed, list) else []

    async def up(
        self,
        node_id: str,
        *,
        name: str,
        ttl: str = "3h",
        timeout: int | None = None,
        budget: float | None = None,
    ) -> dict[str, Any]:
        argv = [
            self.lium_bin,
            "up",
            str(node_id),
            "--name",
            name,
            "--ttl",
            ttl,
            "-y",
            "--no-ssh",
        ]
        if timeout is not None:
            argv.extend(["--timeout", str(int(timeout))])
        if budget is not None:
            argv.extend(["--budget", f"{float(budget):.2f}"])
        res = await self._run(argv)
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium up failed for node {node_id} (rc={res.exit_code}): {res.stderr.strip()}",
                exit_code=res.exit_code,
                stderr=res.stderr,
            )
        parsed = self._parse_json_output(res.stdout, {})
        if isinstance(parsed, dict):
            parsed.setdefault("name", name)
            parsed.setdefault("node_id", node_id)
            return parsed
        return {"name": name, "node_id": node_id, "raw": res.stdout.strip()}

    async def ps(self) -> list[dict[str, Any]]:
        res = await self._run([self.lium_bin, "ps", "--format", "json"])
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium ps failed (rc={res.exit_code})", exit_code=res.exit_code, stderr=res.stderr
            )
        parsed = self._parse_json_output(res.stdout, [])
        return parsed if isinstance(parsed, list) else []

    async def rm(self, name: str) -> dict[str, Any]:
        res = await self._run([self.lium_bin, "rm", name, "--yes", "--format", "json"])
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium rm {name} failed (rc={res.exit_code})",
                exit_code=res.exit_code,
                stderr=res.stderr,
            )
        parsed = self._parse_json_output(res.stdout, {"name": name, "removed": True})
        return parsed if isinstance(parsed, dict) else {"name": name, "removed": True}

    async def exec(self, target: str, cmd: str, *, stdin: str | None = None) -> CommandResult:
        res = await self._run([self.lium_bin, "exec", target, cmd], stdin=stdin)
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium exec on {target} failed (rc={res.exit_code})",
                exit_code=res.exit_code,
                stderr=res.stderr,
            )
        return res

    async def scp(self, target: str, src: str, dst: str) -> CommandResult:
        res = await self._run([self.lium_bin, "scp", target, src, dst])
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium scp to {target} failed (rc={res.exit_code})",
                exit_code=res.exit_code,
                stderr=res.stderr,
            )
        return res

    async def describe(self, pod: str) -> dict[str, Any]:
        res = await self._run([self.lium_bin, "describe", pod])
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium describe {pod} failed (rc={res.exit_code})",
                exit_code=res.exit_code,
                stderr=res.stderr,
            )
        parsed = self._parse_json_output(res.stdout, {})
        if isinstance(parsed, dict) and parsed:
            return parsed
        return {"pod": pod, "raw": res.stdout}

    async def record(self, pod: str) -> dict[str, Any]:
        res = await self._run([self.lium_bin, "record", pod])
        if res.exit_code != 0:
            raise LiumCLIError(
                f"lium record {pod} failed (rc={res.exit_code})",
                exit_code=res.exit_code,
                stderr=res.stderr,
            )
        parsed = self._parse_json_output(res.stdout, {})
        if isinstance(parsed, dict) and parsed:
            return parsed
        return {"pod": pod, "raw": res.stdout}

    async def start_port_forward(
        self, target: str, local_port: int, remote_port: int
    ) -> asyncio.subprocess.Process:
        return await asyncio.create_subprocess_exec(
            self.lium_bin,
            "port-forward",
            target,
            f"{local_port}:{remote_port}",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )


# --------------------------------------------------------------------------- Tunnel / Access
@dataclass
class TunnelHandle:
    """Represents an active network access path to a pod's sandbox daemon."""

    pod_name: str
    endpoint: str
    close_fn: Callable[[], Awaitable[None]] | None = None

    async def close(self) -> None:
        if self.close_fn is not None:
            await self.close_fn()


class AccessProvider(Protocol):
    """Pluggable abstraction for establishing authenticated access to a pod daemon."""

    async def open(self, pod_name: str, remote_port: int) -> TunnelHandle: ...


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class PortForwardAccessProvider:
    """Opens a local ``lium port-forward`` tunnel to the pod's loopback daemon port."""

    def __init__(self, lium: LiumAdapter, *, startup_wait_s: float = 0.25) -> None:
        self.lium = lium
        self.startup_wait_s = startup_wait_s

    async def open(self, pod_name: str, remote_port: int) -> TunnelHandle:
        local_port = _pick_free_local_port()
        proc = await self.lium.start_port_forward(pod_name, local_port, remote_port)
        if self.startup_wait_s > 0:
            await asyncio.sleep(self.startup_wait_s)

        async def _close() -> None:
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()

        return TunnelHandle(
            pod_name=pod_name,
            endpoint=f"http://127.0.0.1:{local_port}",
            close_fn=_close,
        )


class PublicPortAccessProvider:
    """Resolves a pod's mapped public port from ``lium describe``."""

    def __init__(self, lium: LiumAdapter, *, scheme: str = "http") -> None:
        self.lium = lium
        self.scheme = scheme

    async def open(self, pod_name: str, remote_port: int) -> TunnelHandle:
        info = await self.lium.describe(pod_name)
        host = info.get("host") or info.get("ip") or ""
        ports: Mapping[str, Any] = info.get("ports") or {}
        mapped = ports.get(str(remote_port)) or ports.get(remote_port)
        if not host or not mapped:
            raise LiumCLIError(
                f"could not resolve public port {remote_port} for pod {pod_name}"
            )
        return TunnelHandle(
            pod_name=pod_name,
            endpoint=f"{self.scheme}://{host}:{int(mapped)}",
            close_fn=None,
        )
