"""SN120 v2 integrated end-to-end verification suite (AFF-225).

Covers:
  1. Live-import contract tests between tsarena.sandbox_fleet (SandboxFleetClient,
     SandboxHandle, ExecResult, exceptions) and tsarena.envs.fleet_protocol /
     SandboxFleetManifestShim / MockSandboxFleet.
  2. Real SandboxFleetClient + InMemoryDaemonTransport exercised through
     SandboxFleetManifestShim (acquire, exec, release, sandbox, push_manifest ->
     commit_manifest(gc=True) + apply_manifest, pre_create -> schedule_warm).
  3. Telemetry <-> MockSubnetOrchestrator (EpochController) + soak.py CLI
     (--telemetry-dir, --telemetry-memory) wiring.
  4. Multi-epoch heavy-chaos integrated soak verifying:
     - All 19 telemetry feed paths exist, parse as valid JSON/JSONL, UTC Z timestamps,
       matching schema_version.
     - Zero queued miner batches, zero failed miner batches, zero failed miner LoRAs
       anywhere in the published store (checked by content hash/IDs as well as paths).
     - Immediate king batch + king LoRA publication on crown under
       public/telemetry/kings/{king_id}/...
     - Zero raw IPs, ports, hostnames, or secrets in any published file.
     - public/llms.txt published and matches every feed key in TELEMETRY_ENDPOINTS.
     - Byte-identical report.json determinism (telemetry-on vs NullEmitter, and repeat
       runs of the same seed).
     - Transient R2 upload failure injection (flaky object store wrapper) and broken
       emitter isolation: 100% epochs completed, 1.000 crown accuracy, zero eval
       regressions, nonzero accounted telemetry retries & publish errors.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import inspect
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from tsarena.envs.fleet_protocol import (
    AcquireTimeoutError as ProtoAcquireTimeoutError,
    ExecResult as ProtoExecResult,
    FleetManifestProtocol,
    PreemptedError as ProtoPreemptedError,
    SandboxFleetError as ProtoSandboxFleetError,
    SandboxFleetProtocol,
    SandboxHandle as ProtoSandboxHandle,
    SandboxLost as ProtoSandboxLost,
)
from tsarena.envs.fleet_shim import SandboxFleetManifestShim
from tsarena.mock_subnet.mock_fleet import MockSandboxFleet
from tsarena.mock_subnet.orchestrator import EpochController, MockSubnetOrchestrator
from tsarena.mock_subnet.soak import main as soak_main, run_soak
from tsarena.mock_subnet.submissions import generate_synthetic_lora, make_profile
from tsarena.sandbox_fleet import (
    AcquireTimeoutError as RealAcquireTimeoutError,
    ContainerManager,
    ContainerSecurityConfig,
    ExecResult as RealExecResult,
    FleetRouter,
    InMemoryDaemonTransport,
    PreemptedError as RealPreemptedError,
    RouterConfig,
    SandboxFleetClient,
    SandboxFleetError as RealSandboxFleetError,
    SandboxHandle as RealSandboxHandle,
    SandboxLost as RealSandboxLost,
)
from tsarena.sandbox_fleet.daemon import HostMetrics
from tsarena.telemetry import layout as telemetry_layout
from tsarena.telemetry import privacy as telemetry_privacy
from tsarena.telemetry import schema as telemetry_schema
from tsarena.telemetry.publisher import (
    InMemoryObjectStore,
    LocalDirObjectStore,
    NullEmitter,
    R2TelemetryEmitter,
    StoreError,
    TelemetryPublisher,
)

# ---------------------------------------------------------------------------
# Helpers for live SandboxFleetClient in-memory testing (CPU-only, no docker)
# ---------------------------------------------------------------------------
_NO_DEFAULT = object()


def _extract_params(fn: Any) -> list[tuple[str, str, bool, Any]]:
    sig = inspect.signature(fn)
    out: list[tuple[str, str, bool, Any]] = []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        has_def = p.default is not inspect.Parameter.empty
        out.append((name, p.kind.name, has_def, p.default if has_def else _NO_DEFAULT))
    return out


class _InMemoryProbe:
    def sample(self, disk_path: str = "/") -> HostMetrics:
        return HostMetrics(
            total_ram_gb=256.0,
            free_ram_gb=200.0,
            load_avg=(0.5, 0.5, 0.5),
            vcpu_count=32,
            disk_free_gb=200.0,
        )


class _InMemoryDocker:
    """Minimal in-memory DockerAdapter fake for exercising real ContainerManager."""

    def __init__(self, initial_images: Sequence[str] = ()) -> None:
        self.images: set[str] = set(initial_images)
        self.containers: dict[str, dict[str, Any]] = {}
        self.pull_calls: list[str] = []
        self.remove_image_calls: list[str] = []
        self.create_calls: list[dict[str, Any]] = []
        self.exec_calls: list[tuple[str, Any]] = []
        self.remove_container_calls: list[str] = []
        self._seq = 0

    async def create_and_start(
        self,
        image: str,
        *,
        name: str,
        labels: Mapping[str, str],
        security: ContainerSecurityConfig,
        memory_mb: int,
        cpus: float,
        pids_limit: int,
    ) -> str:
        self._seq += 1
        cid = f"cid-{self._seq}-{name}"
        self.images.add(image)
        self.containers[cid] = {"image": image, "labels": dict(labels)}
        self.create_calls.append({"cid": cid, "image": image, "name": name})
        return cid

    async def exec_in_container(
        self,
        container_id: str,
        cmd: Sequence[str] | str,
        *,
        timeout: float,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
        stdin: str | None = None,
        max_output_bytes: int = 1_048_576,
    ) -> RealExecResult:
        self.exec_calls.append((container_id, cmd))
        return RealExecResult(
            stdout=f"exec-ok:{container_id}",
            stderr="",
            exit_code=0,
            duration_s=0.002,
            timed_out=False,
            truncated=False,
        )

    async def remove_container(self, container_id: str) -> None:
        self.remove_container_calls.append(container_id)
        self.containers.pop(container_id, None)

    async def list_containers_by_label(self, label_filter: str) -> list[str]:
        return list(self.containers.keys())

    async def pull_image(self, image: str) -> None:
        self.pull_calls.append(image)
        self.images.add(image)

    async def list_images(self) -> list[str]:
        return sorted(self.images)

    async def remove_image(self, image: str) -> None:
        self.remove_image_calls.append(image)
        self.images.discard(image)


# ---------------------------------------------------------------------------
# 1. Live-import SandboxFleetClient <-> FleetShim contract & runtime tests
# ---------------------------------------------------------------------------
def test_live_import_sandbox_fleet_contract() -> None:
    """Directly inspect real tsarena.sandbox_fleet classes vs fleet_protocol & shim."""
    # Exact method signatures across real client, protocol, mock fleet, and shim
    for method_name in ("acquire", "exec", "release", "sandbox", "ensure_capacity", "status"):
        real_params = _extract_params(getattr(SandboxFleetClient, method_name))
        for peer_cls in (SandboxFleetProtocol, MockSandboxFleet, SandboxFleetManifestShim):
            peer_params = _extract_params(getattr(peer_cls, method_name))
            assert peer_params == real_params, (
                f"Live-import signature drift on {peer_cls.__name__}.{method_name}: "
                f"real={real_params}, peer={peer_params}"
            )

    # SandboxHandle fields match 1:1
    real_handle_fields = [
        (f.name, f.default is not dataclasses.MISSING, f.default if f.default is not dataclasses.MISSING else _NO_DEFAULT)
        for f in dataclasses.fields(RealSandboxHandle)
    ]
    proto_handle_fields = [
        (f.name, f.default is not dataclasses.MISSING, f.default if f.default is not dataclasses.MISSING else _NO_DEFAULT)
        for f in dataclasses.fields(ProtoSandboxHandle)
    ]
    assert proto_handle_fields == real_handle_fields

    # ExecResult core fields match in exact order & defaults (protocol allows trailing optional fault_id)
    real_exec_fields = [
        (f.name, f.default is not dataclasses.MISSING, f.default if f.default is not dataclasses.MISSING else _NO_DEFAULT)
        for f in dataclasses.fields(RealExecResult)
    ]
    proto_exec_fields = [
        (f.name, f.default is not dataclasses.MISSING, f.default if f.default is not dataclasses.MISSING else _NO_DEFAULT)
        for f in dataclasses.fields(ProtoExecResult)
    ]
    assert proto_exec_fields[: len(real_exec_fields)] == real_exec_fields

    # Exception hierarchy and positional constructors match
    for real_exc, proto_exc in (
        (RealSandboxLost, ProtoSandboxLost),
        (RealPreemptedError, ProtoPreemptedError),
        (RealAcquireTimeoutError, ProtoAcquireTimeoutError),
    ):
        assert issubclass(real_exc, RealSandboxFleetError)
        assert issubclass(proto_exc, ProtoSandboxFleetError)

    rl = RealSandboxLost("pod-0", "ctr-0")
    pl = ProtoSandboxLost("pod-0", "ctr-0")
    assert (rl.pod_id, rl.container_id, rl.reason) == (pl.pod_id, pl.container_id, pl.reason)

    rp = RealPreemptedError("h-0")
    pp = ProtoPreemptedError("h-0")
    assert (rp.handle_id, rp.reason) == (pp.handle_id, pp.reason)


def test_fleet_shim_against_real_sandbox_fleet_client() -> None:
    """Exercise acquire, exec, release, push_manifest->commit+apply, and pre_create->schedule_warm."""

    async def _run() -> None:
        transport = InMemoryDaemonTransport()
        dockers: dict[str, _InMemoryDocker] = {}
        router = FleetRouter(
            transport,
            config=RouterConfig(
                image_replicas=2,
                health_interval_s=3600.0,
                heartbeat_interval_s=3600.0,
            ),
        )
        for idx in range(2):
            pid = f"pod-{idx}"
            dk = _InMemoryDocker()
            dockers[pid] = dk
            mgr = ContainerManager(docker=dk, probe=_InMemoryProbe())
            transport.add_pod(pid, mgr)
            router.register_pod(
                pid,
                f"inmem://{pid}",
                max_containers=64,
                active_exec_cap=16,
                total_ram_gb=256.0,
                free_ram_gb=200.0,
                disk_free_gb=200.0,
            )

        client = SandboxFleetClient(router)
        shim = SandboxFleetManifestShim(client, warm_deadline_s=30.0)
        assert isinstance(shim, SandboxFleetProtocol)
        assert isinstance(shim, FleetManifestProtocol)

        # 1. Epoch 1 push_manifest -> apply_manifest pulls required_next
        # Also pull a retired image via the manager so it is tracked and GC-eligible on commit
        for mgr in transport.managers.values():
            await mgr.pull_images(["tsarena/stale-retired:v0"])
        r1 = await shim.push_manifest(1, ["tsarena/img-a:v1"], ["tsarena/img-b:v1"])
        assert r1["epoch_id"] == 1
        assert r1["required_now"] == 1
        assert r1["required_next"] == 1
        assert r1["pulled"] >= 1

        # 2. Epoch 2 push_manifest -> commit_manifest(gc=True) + apply_manifest
        r2 = await shim.push_manifest(2, ["tsarena/img-b:v1"], ["tsarena/img-c:v1"])
        assert r2["epoch_id"] == 2
        assert r2["evicted"] >= 1
        for dk in dockers.values():
            assert "tsarena/stale-retired:v0" not in dk.images

        # 3. pre_create -> schedule_warm creates real warm containers and returns exact created count
        warmed = await shim.pre_create("tsarena/img-b:v1", 3, lane="grading")
        assert warmed == 3
        total_warm = sum(
            len(mgr._warm_pool.get("tsarena/img-b:v1", ()))
            for mgr in transport.managers.values()
        )
        assert total_warm == 3

        # 4. acquire -> exec -> release through real client (consumes a warm container)
        h = await shim.acquire("tsarena/img-b:v1", "task-001", priority="eval")
        assert isinstance(h, RealSandboxHandle)
        res = await shim.exec(h, ["echo", "hello"])
        assert isinstance(res, RealExecResult)
        assert res.exit_code == 0
        assert "exec-ok:" in res.stdout
        await shim.release(h)

        # 5. sandbox() context manager guarantees release
        async with shim.sandbox("tsarena/img-b:v1", "task-002", priority="eval") as h2:
            res2 = await shim.exec(h2, "pwd")
            assert res2.exit_code == 0
        assert h2.released is True
        st = shim.status()
        assert st["live_containers"] == 0

        await client.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Shared telemetry verification helpers for integrated soaks
# ---------------------------------------------------------------------------
_RAW_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_HOST_PORT_RE = re.compile(r"\b[a-zA-Z0-9_-]+\.[a-zA-Z0-9.-]+:\d{2,5}\b")
_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY)"
)


def _walk_timestamps_and_check_utc_z(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith("_at") and v is not None:
                assert telemetry_schema.is_utc_iso_z(v), f"Non-UTC-Z timestamp at {path}.{k}: {v!r}"
            _walk_timestamps_and_check_utc_z(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _walk_timestamps_and_check_utc_z(item, f"{path}[{i}]")


def _assert_all_19_feeds_and_invariants(
    objects: Mapping[str, bytes],
    report: Mapping[str, Any],
    *,
    seed: int,
    epochs: int,
) -> dict[str, int]:
    """Verify all 19 telemetry endpoint families, privacy, king publishing, and llms.txt."""
    keys = set(objects.keys())

    # 1. Verify every single one of the 19 TELEMETRY_ENDPOINTS has >= 1 published object
    matched_endpoints: dict[str, list[str]] = {}
    for spec in telemetry_layout.TELEMETRY_ENDPOINTS:
        pattern = re.escape(spec.key_template)
        pattern = re.sub(r"\\\{[^}]+\\\}", r"[^/]+", pattern)
        rx = re.compile(f"^{pattern}\\Z")
        hits = sorted(k for k in keys if rx.fullmatch(k))
        assert hits, f"Missing published object(s) for endpoint {spec.name!r} ({spec.key_template})"
        matched_endpoints[spec.name] = hits
    assert len(matched_endpoints) == len(telemetry_layout.TELEMETRY_ENDPOINTS)

    # 2. Verify public/llms.txt exists and references every feed key template
    llms_text = objects["public/llms.txt"].decode("utf-8")
    for spec in telemetry_layout.TELEMETRY_ENDPOINTS:
        assert spec.key_template in llms_text, f"llms.txt missing key template {spec.key_template!r}"

    # 3. Parse every JSON / JSONL feed, verify schema_version, UTC Z timestamps, and zero IP/port/secret leaks
    for key, raw in sorted(objects.items()):
        assert key.startswith("public/"), f"Non-public key published: {key}"
        if key.endswith(".bin"):
            continue
        text = raw.decode("utf-8")
        assert not _RAW_IPV4_RE.search(text), f"Raw IPv4 leaked in {key}"
        assert not _HOST_PORT_RE.search(text), f"Raw host:port leaked in {key}"
        assert not _SECRET_RE.search(text), f"Secret pattern leaked in {key}"

        if key.endswith(".json"):
            parsed = json.loads(text)
            assert isinstance(parsed, dict), f"{key} must be a JSON object"
            _walk_timestamps_and_check_utc_z(parsed, key)
            # king_batch is raw batch payload; all other JSON feeds carry schema_version
            if not key.endswith("/batch.json"):
                assert parsed.get("schema_version") == telemetry_schema.SCHEMA_VERSION, (
                    f"schema_version mismatch in {key}: {parsed.get('schema_version')!r}"
                )
        elif key.endswith(".jsonl"):
            lines = [ln for ln in text.splitlines() if ln.strip()]
            assert lines, f"Empty JSONL feed: {key}"
            for idx, ln in enumerate(lines):
                row = json.loads(ln)
                assert row.get("schema_version") == telemetry_schema.SCHEMA_VERSION
                _walk_timestamps_and_check_utc_z(row, f"{key}[{idx}]")

    # 4. Verify every crowned king has immediate manifest, batch, and LoRA published
    crowned_ids: list[str] = []
    for ep in report["epoch_summaries"]:
        if ep["crowned"] is not None:
            king_id = f"king-{ep['epoch_id']:04d}-{ep['crowned']}"
            crowned_ids.append(king_id)
            m_key = telemetry_layout.king_manifest_key(king_id)
            b_key = telemetry_layout.king_batch_key(king_id)
            l_key = telemetry_layout.king_lora_file_key(king_id, "adapter_model.bin")
            assert m_key in objects, f"Missing king manifest {m_key}"
            assert b_key in objects, f"Missing king batch {b_key}"
            assert l_key in objects, f"Missing king LoRA {l_key}"
            manifest = json.loads(objects[m_key].decode("utf-8"))
            batch = json.loads(objects[b_key].decode("utf-8"))
            assert manifest["king_id"] == king_id
            assert manifest["status"] == "crowned"
            assert manifest["batch_sha256"] == hashlib.sha256(objects[b_key]).hexdigest()
            assert manifest["lora_sha256"] == hashlib.sha256(objects[l_key]).hexdigest()
            assert batch["king_id"] == king_id
            assert batch["bundle_id"] == ep["crowned"]

    kings_index = json.loads(objects["public/telemetry/kings/index.json"].decode("utf-8"))
    assert len(kings_index["kings"]) == len(crowned_ids)

    # 5. Verify ZERO queued/failed/non-king miner batches or LoRAs anywhere in published store (by hash AND ID)
    forbidden_hashes: set[str] = set()
    forbidden_bundle_ids: set[str] = set()
    crowned_bundle_ids = {ep["crowned"] for ep in report["epoch_summaries"] if ep["crowned"]}
    for epoch_id in range(1, epochs + 1):
        # Recompute deterministic synthetic LoRAs for corrupt, dup, stalling, weak, noisy, spec
        for suffix, seed_off, prof_kind in (
            ("corrupt", 90, "corrupted"),
            ("stalling", 99, "stalling"),
            ("weak", 3, "weak_baseline"),
            ("noisy", 4, "noisy"),
            ("spec", 2, "category_specialist"),
        ):
            bid = f"e{epoch_id}-{suffix}"
            if bid in crowned_bundle_ids:
                continue
            b = generate_synthetic_lora(
                bundle_id=bid,
                hotkey=f"hk-{suffix}-{epoch_id}",
                registration_id=f"reg-e{epoch_id}-{seed_off}",
                seed=seed * 10000 + epoch_id * 100 + seed_off,
                profile=make_profile(prof_kind),
                created_at=0.0,
            )
            forbidden_hashes.add(b.computed_sha256())
            if suffix in ("corrupt", "dup"):
                forbidden_bundle_ids.add(bid)

    # Check every published object's content & hash
    for key, raw in objects.items():
        if key.startswith("public/telemetry/kings/") and key.endswith(".bin"):
            assert hashlib.sha256(raw).hexdigest() not in forbidden_hashes, (
                f"Non-king / failed LoRA bytes published under {key}!"
            )
        if key.startswith("public/telemetry/kings/"):
            for fbid in forbidden_bundle_ids:
                assert fbid not in key, f"Failed/corrupt bundle ID {fbid} in king key {key}"
        if not key.endswith(".bin"):
            text = raw.decode("utf-8")
            for fh in forbidden_hashes:
                assert fh not in text, f"Forbidden non-king LoRA hash {fh} leaked in {key}"
            for fbid in forbidden_bundle_ids:
                assert fbid not in text, f"Forbidden corrupt/dup bundle ID {fbid} leaked in {key}"

    # Verify queue_and_training feed has expected numeric counters and no batch contents
    qt = json.loads(objects["public/telemetry/queue_and_training.json"].decode("utf-8"))
    assert qt["total_batches_trained"] > 0
    assert qt["training_time_stats"]["count"] > 0

    # Verify machines feed has anonymized eval, generator, and env-runner entries
    machines = json.loads(objects["public/telemetry/machines.json"].decode("utf-8"))
    assert machines["counts_by_role"]["eval"] >= 1
    assert machines["counts_by_role"]["generator"] >= 1
    assert machines["counts_by_role"]["env-runner"] >= 1

    # Verify global_env_pool, eval_pool, and active_eval_tasks have full prompts & tests
    for pool_key in (
        "public/telemetry/global_env_pool.json",
        "public/telemetry/eval_pool.json",
        "public/telemetry/active_eval_tasks.json",
    ):
        pool_doc = json.loads(objects[pool_key].decode("utf-8"))
        assert len(pool_doc["tasks"]) > 0
        for t in pool_doc["tasks"]:
            assert isinstance(t["prompt"], str) and len(t["prompt"]) > 0
            assert "tests" in t

    return {
        "endpoints_verified": len(matched_endpoints),
        "published_objects": len(objects),
        "kings_published": len(crowned_ids),
    }


# ---------------------------------------------------------------------------
# 3. Flaky object store wrapper for transient R2 failure injection
# ---------------------------------------------------------------------------
class _FlakyObjectStore:
    """Wraps InMemoryObjectStore and injects transient StoreError on every Nth write."""

    def __init__(self, inner: InMemoryObjectStore, *, fail_every: int = 4) -> None:
        self.inner = inner
        self.fail_every = max(2, fail_every)
        self.attempts = 0
        self.injected_failures = 0

    def put_object(
        self,
        key: str,
        body: bytes,
        *,
        content_type: str,
        cache_control: str,
        if_none_match: bool = False,
    ) -> None:
        self.attempts += 1
        if self.attempts % self.fail_every == 1:
            self.injected_failures += 1
            raise StoreError("injected_transient_r2_503")
        self.inner.put_object(
            key,
            body,
            content_type=content_type,
            cache_control=cache_control,
            if_none_match=if_none_match,
        )

    def get_object(self, key: str) -> bytes | None:
        return self.inner.get_object(key)

    def list_keys(self, prefix: str = "") -> list[str]:
        return self.inner.list_keys(prefix)


class _ExplodingEmitter:
    """Broken emitter that raises on every hook to prove orchestrator isolation."""

    def __getattr__(self, name: str) -> Any:
        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError(f"simulated telemetry failure in {name}")

        return _boom


# ---------------------------------------------------------------------------
# 4. Integrated end-to-end chaos soak tests (fast default + long @soak)
# ---------------------------------------------------------------------------
def test_integrated_v2_heavy_chaos_soak_fast_and_determinism(tmp_path: Path) -> None:
    """5-epoch heavy-chaos soak: all 19 feeds, privacy, determinism, LocalDir, CLI, and flaky R2."""
    assert MockSubnetOrchestrator is EpochController

    # A. Baseline run with NullEmitter
    null_dir = tmp_path / "run_null"
    report_null = run_soak(
        epochs=5,
        seed=17,
        chaos="heavy",
        out_dir=null_dir,
        telemetry_emitter=NullEmitter(),
    )
    null_report_bytes = (null_dir / "report.json").read_bytes()

    # B. Telemetry-on run (InMemoryObjectStore) with same seed
    mem_dir = tmp_path / "run_mem"
    mem_store = InMemoryObjectStore()
    mem_pub = TelemetryPublisher(mem_store, flush_interval_s=0.02, max_retries=3, base_backoff_s=0.002)
    mem_emitter = R2TelemetryEmitter(mem_pub)
    try:
        report_mem = run_soak(
            epochs=5,
            seed=17,
            chaos="heavy",
            out_dir=mem_dir,
            telemetry_emitter=mem_emitter,
        )
    finally:
        mem_emitter.close(timeout_s=10.0)
    mem_report_bytes = (mem_dir / "report.json").read_bytes()

    # Determinism: byte-identical report.json telemetry-on vs NullEmitter
    assert mem_report_bytes == null_report_bytes
    assert report_mem["epochs_completed"] == 5
    assert report_mem["crown_accuracy"] == 1.0
    assert report_mem["total_faults_unaccounted"] == 0
    assert report_mem["total_faults_injected"] > 0
    assert report_mem["checkpoint_resumes"] >= 1
    assert report_mem["leaked_containers"] == 0

    mem_objects = {k: mem_store.get_object(k) or b"" for k in mem_store.list_keys()}
    stats = _assert_all_19_feeds_and_invariants(mem_objects, report_mem, seed=17, epochs=5)
    assert stats["endpoints_verified"] == len(telemetry_layout.TELEMETRY_ENDPOINTS)
    assert stats["kings_published"] == 5

    # C. Second repeat run of the same seed -> byte-identical report.json
    repeat_dir = tmp_path / "run_repeat"
    repeat_store = InMemoryObjectStore()
    repeat_pub = TelemetryPublisher(repeat_store, flush_interval_s=0.02)
    repeat_emitter = R2TelemetryEmitter(repeat_pub)
    try:
        run_soak(
            epochs=5,
            seed=17,
            chaos="heavy",
            out_dir=repeat_dir,
            telemetry_emitter=repeat_emitter,
        )
    finally:
        repeat_emitter.close(timeout_s=10.0)
    assert (repeat_dir / "report.json").read_bytes() == null_report_bytes

    # D. LocalDirObjectStore run via soak.py CLI --telemetry-dir
    cli_out = tmp_path / "cli_out"
    cli_tel = tmp_path / "cli_tel"
    rc = soak_main([
        "--epochs", "3",
        "--seed", "19",
        "--chaos", "heavy",
        "--out", str(cli_out),
        "--telemetry-dir", str(cli_tel),
    ])
    assert rc == 0
    local_store = LocalDirObjectStore(cli_tel)
    local_objects = {k: local_store.get_object(k) or b"" for k in local_store.list_keys()}
    cli_report = json.loads((cli_out / "report.json").read_text(encoding="utf-8"))
    _assert_all_19_feeds_and_invariants(local_objects, cli_report, seed=19, epochs=3)

    # E. CLI --telemetry-memory flag smoke test
    cli_mem_out = tmp_path / "cli_mem_out"
    rc_mem = soak_main([
        "--epochs", "2",
        "--seed", "23",
        "--chaos", "off",
        "--out", str(cli_mem_out),
        "--telemetry-memory",
    ])
    assert rc_mem == 0

    # F. Transient R2 upload failures (flaky object store wrapper)
    flaky_dir = tmp_path / "run_flaky"
    flaky_inner = InMemoryObjectStore()
    flaky_store = _FlakyObjectStore(flaky_inner, fail_every=3)
    flaky_pub = TelemetryPublisher(
        flaky_store,
        flush_interval_s=0.02,
        max_retries=4,
        base_backoff_s=0.001,
        max_backoff_s=0.005,
    )
    flaky_emitter = R2TelemetryEmitter(flaky_pub)
    try:
        report_flaky = run_soak(
            epochs=5,
            seed=17,
            chaos="heavy",
            out_dir=flaky_dir,
            telemetry_emitter=flaky_emitter,
        )
    finally:
        flaky_emitter.close(timeout_s=10.0)

    # Zero eval regressions vs no-fault run (byte-identical report.json!)
    assert (flaky_dir / "report.json").read_bytes() == null_report_bytes
    assert report_flaky["epochs_completed"] == 5
    assert report_flaky["crown_accuracy"] == 1.0
    assert report_flaky["total_faults_unaccounted"] == 0

    pub_stats = flaky_pub.stats
    assert flaky_store.injected_failures > 0
    assert pub_stats.publish_errors >= flaky_store.injected_failures
    assert pub_stats.retries > 0
    assert pub_stats.writes_succeeded > 0
    assert pub_stats.dropped_writes == 0
    flaky_objects = {k: flaky_inner.get_object(k) or b"" for k in flaky_inner.list_keys()}
    _assert_all_19_feeds_and_invariants(flaky_objects, report_flaky, seed=17, epochs=5)

    # G. Broken/exploding emitter isolation: orchestrator still completes with byte-identical report.json
    boom_dir = tmp_path / "run_boom"
    run_soak(
        epochs=5,
        seed=17,
        chaos="heavy",
        out_dir=boom_dir,
        telemetry_emitter=_ExplodingEmitter(),  # type: ignore[arg-type]
    )
    assert (boom_dir / "report.json").read_bytes() == null_report_bytes


@pytest.mark.soak
def test_integrated_v2_heavy_chaos_soak_long(tmp_path: Path) -> None:
    """8-epoch heavy-chaos integrated soak with flaky R2 store and full 19-feed audit."""
    null_dir = tmp_path / "long_null"
    run_soak(
        epochs=8,
        seed=42,
        chaos="heavy",
        out_dir=null_dir,
        telemetry_emitter=NullEmitter(),
    )
    null_bytes = (null_dir / "report.json").read_bytes()

    flaky_dir = tmp_path / "long_flaky"
    inner_store = InMemoryObjectStore()
    flaky_store = _FlakyObjectStore(inner_store, fail_every=4)
    pub = TelemetryPublisher(
        flaky_store,
        flush_interval_s=0.02,
        max_retries=4,
        base_backoff_s=0.001,
        max_backoff_s=0.005,
    )
    emitter = R2TelemetryEmitter(pub)
    try:
        report = run_soak(
            epochs=8,
            seed=42,
            chaos="heavy",
            out_dir=flaky_dir,
            telemetry_emitter=emitter,
        )
    finally:
        emitter.close(timeout_s=15.0)

    assert (flaky_dir / "report.json").read_bytes() == null_bytes
    assert report["epochs_completed"] == 8
    assert report["crown_accuracy"] == 1.0
    assert report["total_faults_unaccounted"] == 0
    assert report["total_faults_injected"] > 0
    assert report["checkpoint_resumes"] >= 1
    assert report["leaked_containers"] == 0
    assert report["false_disqualifications"] == 0

    pub_stats = pub.stats
    assert pub_stats.publish_errors > 0
    assert pub_stats.retries > 0
    assert pub_stats.dropped_writes == 0

    objects = {k: inner_store.get_object(k) or b"" for k in inner_store.list_keys()}
    stats = _assert_all_19_feeds_and_invariants(objects, report, seed=42, epochs=8)
    assert stats["endpoints_verified"] == len(telemetry_layout.TELEMETRY_ENDPOINTS)
    assert stats["kings_published"] == 8
