"""Pluggable pod daemon HTTP transport (aiohttp, stdlib fallback, and in-memory for tests)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import urllib.error
import urllib.request
from typing import Any, Mapping, Protocol, Sequence

from .daemon import (
    AdmissionDeniedError,
    ContainerManager,
    ContainerNotFoundError,
    DaemonError,
    ImageNotFoundError,
    ResourceOverrideError,
)


class TransportError(Exception):
    """Raised when a pod daemon RPC fails."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        reason: str = "",
        connection_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason
        self.connection_error = connection_error


class PodTransport(Protocol):
    """Async RPC interface to a pod sandbox daemon."""

    async def health(self, pod_id: str, endpoint: str) -> dict[str, Any]: ...

    async def pull_images(
        self, pod_id: str, endpoint: str, images: Sequence[str], *, concurrency: int = 4
    ) -> dict[str, Any]: ...

    async def set_image_manifest(
        self,
        pod_id: str,
        endpoint: str,
        required_now: Sequence[str],
        required_next: Sequence[str],
        *,
        pre_pull_next: bool = True,
        gc_if_low_disk: bool = True,
    ) -> dict[str, Any]: ...

    async def commit_image_manifest(
        self, pod_id: str, endpoint: str, *, gc: bool = True, force: bool = False
    ) -> dict[str, Any]: ...

    async def schedule_warm(
        self,
        pod_id: str,
        endpoint: str,
        demand: Mapping[str, int],
        *,
        deadline: float | None = None,
    ) -> dict[str, Any]: ...

    async def create_container(
        self,
        pod_id: str,
        endpoint: str,
        image: str,
        *,
        task_id: str = "",
        labels: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    async def exec_container(
        self,
        pod_id: str,
        endpoint: str,
        container_id: str,
        cmd: Sequence[str] | str,
        *,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> dict[str, Any]: ...

    async def heartbeat_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]: ...

    async def delete_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]: ...

    async def drain(
        self, pod_id: str, endpoint: str, *, wait: bool = False, timeout: float = 30.0
    ) -> dict[str, Any]: ...


class AiohttpTransport:
    """Async HTTP transport backed by ``aiohttp.ClientSession``."""

    def __init__(self, token: str, *, timeout_s: float = 120.0) -> None:
        self._token = token
        self._timeout_s = timeout_s
        self._session: Any = None

    async def _get_session(self) -> Any:
        if self._session is None or self._session.closed:
            import aiohttp  # type: ignore[import-not-found]

            timeout = aiohttp.ClientTimeout(total=self._timeout_s)
            connector = aiohttp.TCPConnector(limit=256, limit_per_host=64)
            self._session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def _request(
        self,
        method: str,
        endpoint: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = await self._get_session()
        url = endpoint.rstrip("/") + path
        headers = {"Authorization": f"Bearer {self._token}"}
        try:
            async with session.request(method, url, json=payload, headers=headers) as resp:
                data = await resp.json(content_type=None)
                if resp.status >= 400:
                    reason = data.get("reason") or data.get("error") or str(resp.status)
                    raise TransportError(
                        f"daemon HTTP {resp.status}: {reason}",
                        status=resp.status,
                        reason=str(reason),
                    )
                return dict(data)
        except TransportError:
            raise
        except Exception as exc:
            raise TransportError(
                f"daemon connection error: {type(exc).__name__}",
                connection_error=True,
            ) from exc

    async def health(self, pod_id: str, endpoint: str) -> dict[str, Any]:
        return await self._request("GET", endpoint, "/health")

    async def pull_images(
        self, pod_id: str, endpoint: str, images: Sequence[str], *, concurrency: int = 4
    ) -> dict[str, Any]:
        return await self._request(
            "POST", endpoint, "/images/pull", {"images": list(images), "concurrency": concurrency}
        )

    async def set_image_manifest(
        self,
        pod_id: str,
        endpoint: str,
        required_now: Sequence[str],
        required_next: Sequence[str],
        *,
        pre_pull_next: bool = True,
        gc_if_low_disk: bool = True,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            endpoint,
            "/images/manifest",
            {
                "required_now": list(required_now),
                "required_next": list(required_next),
                "pre_pull_next": pre_pull_next,
                "gc_if_low_disk": gc_if_low_disk,
            },
        )

    async def commit_image_manifest(
        self, pod_id: str, endpoint: str, *, gc: bool = True, force: bool = False
    ) -> dict[str, Any]:
        return await self._request("POST", endpoint, "/images/commit", {"gc": gc, "force": force})

    async def schedule_warm(
        self,
        pod_id: str,
        endpoint: str,
        demand: Mapping[str, int],
        *,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"demand": {str(k): int(v) for k, v in demand.items()}}
        if deadline is not None:
            body["deadline"] = float(deadline)
        return await self._request("POST", endpoint, "/warm", body)

    async def create_container(
        self,
        pod_id: str,
        endpoint: str,
        image: str,
        *,
        task_id: str = "",
        labels: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            endpoint,
            "/containers/create",
            {
                "image": image,
                "task_id": task_id,
                "labels": dict(labels) if labels else None,
                "resources": dict(resources) if resources else None,
            },
        )

    async def exec_container(
        self,
        pod_id: str,
        endpoint: str,
        container_id: str,
        cmd: Sequence[str] | str,
        *,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            endpoint,
            f"/containers/{container_id}/exec",
            {
                "cmd": list(cmd) if not isinstance(cmd, str) else cmd,
                "timeout": timeout,
                "env": dict(env) if env else None,
                "workdir": workdir,
                "stdin": stdin,
                "max_output_bytes": max_output_bytes,
            },
        )

    async def heartbeat_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]:
        return await self._request("POST", endpoint, f"/containers/{container_id}/heartbeat", {})

    async def delete_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]:
        return await self._request("DELETE", endpoint, f"/containers/{container_id}")

    async def drain(
        self, pod_id: str, endpoint: str, *, wait: bool = False, timeout: float = 30.0
    ) -> dict[str, Any]:
        return await self._request("POST", endpoint, "/drain", {"wait": wait, "timeout": timeout})


class StdlibHTTPTransport:
    """Zero-dependency HTTP transport using ``urllib.request`` in a dedicated worker pool."""

    def __init__(
        self,
        token: str,
        *,
        timeout_s: float = 120.0,
        max_workers: int = 64,
        max_retries: int = 2,
        base_backoff_s: float = 0.05,
    ) -> None:
        self._token = token
        self._timeout_s = timeout_s
        self._max_retries = max(0, int(max_retries))
        self._base_backoff_s = max(0.0, float(base_backoff_s))
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(4, int(max_workers)),
            thread_name_prefix="sbx-http",
        )

    async def close(self) -> None:
        self._executor.shutdown(wait=False)

    def _sync_request(
        self,
        method: str,
        endpoint: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = endpoint.rstrip("/") + path
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Authorization": f"Bearer {self._token}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(raw)
                reason = str(data.get("reason") or data.get("error") or exc.code)
            except json.JSONDecodeError:
                reason = str(exc.code)
            raise TransportError(
                f"daemon HTTP {exc.code}: {reason}", status=exc.code, reason=reason
            ) from exc
        except Exception as exc:
            raise TransportError(
                f"daemon connection error: {type(exc).__name__}", connection_error=True
            ) from exc

    async def _request(
        self,
        method: str,
        endpoint: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        last_exc: TransportError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                return await loop.run_in_executor(
                    self._executor,
                    self._sync_request,
                    method,
                    endpoint,
                    path,
                    payload,
                )
            except TransportError as exc:
                last_exc = exc
                if not exc.connection_error or attempt >= self._max_retries:
                    raise
                await asyncio.sleep(self._base_backoff_s * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    async def health(self, pod_id: str, endpoint: str) -> dict[str, Any]:
        return await self._request("GET", endpoint, "/health")

    async def pull_images(
        self, pod_id: str, endpoint: str, images: Sequence[str], *, concurrency: int = 4
    ) -> dict[str, Any]:
        return await self._request(
            "POST", endpoint, "/images/pull", {"images": list(images), "concurrency": concurrency}
        )

    async def set_image_manifest(
        self,
        pod_id: str,
        endpoint: str,
        required_now: Sequence[str],
        required_next: Sequence[str],
        *,
        pre_pull_next: bool = True,
        gc_if_low_disk: bool = True,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            endpoint,
            "/images/manifest",
            {
                "required_now": list(required_now),
                "required_next": list(required_next),
                "pre_pull_next": pre_pull_next,
                "gc_if_low_disk": gc_if_low_disk,
            },
        )

    async def commit_image_manifest(
        self, pod_id: str, endpoint: str, *, gc: bool = True, force: bool = False
    ) -> dict[str, Any]:
        return await self._request("POST", endpoint, "/images/commit", {"gc": gc, "force": force})

    async def schedule_warm(
        self,
        pod_id: str,
        endpoint: str,
        demand: Mapping[str, int],
        *,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"demand": {str(k): int(v) for k, v in demand.items()}}
        if deadline is not None:
            body["deadline"] = float(deadline)
        return await self._request("POST", endpoint, "/warm", body)

    async def create_container(
        self,
        pod_id: str,
        endpoint: str,
        image: str,
        *,
        task_id: str = "",
        labels: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            endpoint,
            "/containers/create",
            {
                "image": image,
                "task_id": task_id,
                "labels": dict(labels) if labels else None,
                "resources": dict(resources) if resources else None,
            },
        )

    async def exec_container(
        self,
        pod_id: str,
        endpoint: str,
        container_id: str,
        cmd: Sequence[str] | str,
        *,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> dict[str, Any]:
        return await self._request(
            "POST",
            endpoint,
            f"/containers/{container_id}/exec",
            {
                "cmd": list(cmd) if not isinstance(cmd, str) else cmd,
                "timeout": timeout,
                "env": dict(env) if env else None,
                "workdir": workdir,
                "stdin": stdin,
                "max_output_bytes": max_output_bytes,
            },
        )

    async def heartbeat_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]:
        return await self._request("POST", endpoint, f"/containers/{container_id}/heartbeat", {})

    async def delete_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]:
        return await self._request("DELETE", endpoint, f"/containers/{container_id}")

    async def drain(
        self, pod_id: str, endpoint: str, *, wait: bool = False, timeout: float = 30.0
    ) -> dict[str, Any]:
        return await self._request("POST", endpoint, "/drain", {"wait": wait, "timeout": timeout})


class InMemoryDaemonTransport:
    """In-process transport directly backed by ``ContainerManager`` instances for testing."""

    def __init__(self, managers: dict[str, ContainerManager] | None = None) -> None:
        self.managers: dict[str, ContainerManager] = managers if managers is not None else {}
        self.dead_pods: set[str] = set()

    def add_pod(self, pod_id: str, manager: ContainerManager) -> None:
        self.managers[pod_id] = manager
        self.dead_pods.discard(pod_id)

    def kill_pod(self, pod_id: str) -> None:
        self.dead_pods.add(pod_id)

    def revive_pod(self, pod_id: str) -> None:
        self.dead_pods.discard(pod_id)

    def _get(self, pod_id: str) -> ContainerManager:
        if pod_id in self.dead_pods or pod_id not in self.managers:
            raise TransportError(f"pod {pod_id} unreachable", connection_error=True)
        return self.managers[pod_id]

    async def health(self, pod_id: str, endpoint: str) -> dict[str, Any]:
        return self._get(pod_id).health()

    async def pull_images(
        self, pod_id: str, endpoint: str, images: Sequence[str], *, concurrency: int = 4
    ) -> dict[str, Any]:
        res = await self._get(pod_id).pull_images(images, concurrency=concurrency)
        return {"results": res}

    async def set_image_manifest(
        self,
        pod_id: str,
        endpoint: str,
        required_now: Sequence[str],
        required_next: Sequence[str],
        *,
        pre_pull_next: bool = True,
        gc_if_low_disk: bool = True,
    ) -> dict[str, Any]:
        return await self._get(pod_id).set_image_manifest(
            required_now,
            required_next,
            pre_pull_next=pre_pull_next,
            gc_if_low_disk=gc_if_low_disk,
        )

    async def commit_image_manifest(
        self, pod_id: str, endpoint: str, *, gc: bool = True, force: bool = False
    ) -> dict[str, Any]:
        return await self._get(pod_id).commit_image_manifest(gc=gc, force=force)

    async def schedule_warm(
        self,
        pod_id: str,
        endpoint: str,
        demand: Mapping[str, int],
        *,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        return await self._get(pod_id).schedule_warm(demand, deadline=deadline)

    async def create_container(
        self,
        pod_id: str,
        endpoint: str,
        image: str,
        *,
        task_id: str = "",
        labels: Mapping[str, str] | None = None,
        resources: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            return await self._get(pod_id).create_container(
                image, task_id=task_id, labels=labels, resources=resources
            )
        except AdmissionDeniedError as exc:
            raise TransportError(str(exc), status=429, reason=exc.reason) from exc
        except ImageNotFoundError as exc:
            raise TransportError(str(exc), status=404, reason="image_not_found") from exc
        except ResourceOverrideError as exc:
            raise TransportError(str(exc), status=400, reason=str(exc)) from exc
        except DaemonError as exc:
            raise TransportError(str(exc), status=500, reason=str(exc)) from exc

    async def exec_container(
        self,
        pod_id: str,
        endpoint: str,
        container_id: str,
        cmd: Sequence[str] | str,
        *,
        timeout: float = 60.0,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> dict[str, Any]:
        try:
            return await self._get(pod_id).exec_container(
                container_id,
                cmd,
                timeout=timeout,
                env=env,
                workdir=workdir,
                stdin=stdin,
                max_output_bytes=max_output_bytes,
            )
        except AdmissionDeniedError as exc:
            raise TransportError(str(exc), status=429, reason=exc.reason) from exc
        except ContainerNotFoundError as exc:
            raise TransportError(str(exc), status=404, reason="container_not_found") from exc
        except DaemonError as exc:
            raise TransportError(str(exc), status=500, reason=str(exc)) from exc

    async def heartbeat_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]:
        try:
            return self._get(pod_id).heartbeat_container(container_id)
        except ContainerNotFoundError as exc:
            raise TransportError(str(exc), status=404, reason="container_not_found") from exc

    async def delete_container(
        self, pod_id: str, endpoint: str, container_id: str
    ) -> dict[str, Any]:
        try:
            return await self._get(pod_id).delete_container(container_id)
        except ContainerNotFoundError as exc:
            raise TransportError(str(exc), status=404, reason="container_not_found") from exc

    async def drain(
        self, pod_id: str, endpoint: str, *, wait: bool = False, timeout: float = 30.0
    ) -> dict[str, Any]:
        return await self._get(pod_id).drain(wait=wait, timeout=timeout)


def default_http_transport(token: str, *, timeout_s: float = 120.0) -> PodTransport:
    """Return AiohttpTransport when aiohttp is installed, else StdlibHTTPTransport."""
    try:
        import aiohttp  # noqa: F401  # type: ignore[import-not-found]

        return AiohttpTransport(token, timeout_s=timeout_s)
    except ImportError:
        return StdlibHTTPTransport(token, timeout_s=timeout_s)
