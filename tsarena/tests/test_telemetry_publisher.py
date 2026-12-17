"""Unit tests for tsarena.telemetry.publisher (stores, coalescing, fault isolation, emitter)."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from tsarena.telemetry import layout, schema
from tsarena.telemetry.privacy import REDACTED, MinerStatus, PrivacyGuard, PrivacyViolationError
from tsarena.telemetry.publisher import (
    InMemoryObjectStore,
    LocalDirObjectStore,
    NullEmitter,
    ObjectStoreBackend,
    PreconditionFailedError,
    R2ObjectStore,
    R2TelemetryEmitter,
    StoreError,
    TelemetryEmitter,
    TelemetryPublisher,
    resolve_r2_env,
)


class _FakeBotoClientError(Exception):
    def __init__(self, code: str, status: int = 400) -> None:
        self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
        super().__init__(code)


class _StubBoto3Client:
    """In-memory stub of boto3 S3 client (zero network I/O)."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def put_object(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("put_object", kwargs))
        key = (kwargs["Bucket"], kwargs["Key"])
        if kwargs.get("IfNoneMatch") == "*" and key in self.objects:
            raise _FakeBotoClientError("PreconditionFailed", status=412)
        self.objects[key] = {
            "Body": bytes(kwargs["Body"]),
            "ContentType": kwargs.get("ContentType"),
            "CacheControl": kwargs.get("CacheControl"),
        }
        return {"ETag": '"stub"'}

    def get_object(self, **kwargs: Any) -> dict[str, Any]:
        key = (kwargs["Bucket"], kwargs["Key"])
        if key not in self.objects:
            raise _FakeBotoClientError("NoSuchKey", status=404)
        return {"Body": io.BytesIO(self.objects[key]["Body"])}

    def head_object(self, **kwargs: Any) -> dict[str, Any]:
        key = (kwargs["Bucket"], kwargs["Key"])
        if key not in self.objects:
            raise _FakeBotoClientError("404", status=404)
        return {"ContentLength": len(self.objects[key]["Body"])}

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        bucket = kwargs["Bucket"]
        prefix = kwargs.get("Prefix", "")
        matched = [{"Key": k} for (b, k) in sorted(self.objects) if b == bucket and k.startswith(prefix)]
        return {"Contents": matched, "IsTruncated": False}


class _FlakyStore(InMemoryObjectStore):
    """Fails ``fail_times`` calls per key before succeeding."""

    def __init__(self, fail_times: int) -> None:
        super().__init__()
        self._fail_times = fail_times
        self._attempts: dict[str, int] = {}

    def put_object(self, key: str, data: bytes, *, content_type: str, cache_control: str, if_none_match: bool = False) -> None:
        n = self._attempts.get(key, 0) + 1
        self._attempts[key] = n
        if n <= self._fail_times:
            raise StoreError("simulated transient network failure")
        super().put_object(key, data, content_type=content_type, cache_control=cache_control, if_none_match=if_none_match)


class _HangingStore(InMemoryObjectStore):
    """Blocks put_object until ``release`` event is set."""

    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def put_object(self, key: str, data: bytes, *, content_type: str, cache_control: str, if_none_match: bool = False) -> None:
        self.started.set()
        self.release.wait(timeout=5.0)
        super().put_object(key, data, content_type=content_type, cache_control=cache_control, if_none_match=if_none_match)


class TestObjectStores(unittest.TestCase):
    def test_in_memory_and_local_dir_stores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for store in (InMemoryObjectStore(), LocalDirObjectStore(Path(tmp))):
                self.assertIsInstance(store, ObjectStoreBackend)
                store.put_object(
                    "public/telemetry/index.json",
                    b'{"ok":true}\n',
                    content_type=layout.CONTENT_TYPE_JSON,
                    cache_control=layout.CACHE_CONTROL_LIVE,
                )
                self.assertTrue(store.exists("public/telemetry/index.json"))
                self.assertEqual(store.get_object("public/telemetry/index.json"), b'{"ok":true}\n')
                self.assertEqual(store.list_keys("public/telemetry/"), ["public/telemetry/index.json"])
                with self.assertRaises(PreconditionFailedError):
                    store.put_object(
                        "public/telemetry/index.json",
                        b'{"ok":false}\n',
                        content_type=layout.CONTENT_TYPE_JSON,
                        cache_control=layout.CACHE_CONTROL_IMMUTABLE,
                        if_none_match=True,
                    )

            local = LocalDirObjectStore(Path(tmp))
            with self.assertRaises(ValueError):
                local.put_object("../escape.json", b"x", content_type="text/plain", cache_control="no-cache")

    def test_r2_object_store_with_stub_boto3_client_and_env_resolution(self) -> None:
        stub = _StubBoto3Client()
        env = {
            "R2_ACCOUNT_ID": "testacct1234",
            "R2_BUCKET": "sn120-test-bucket",
            "R2_ACCESS_KEY_ID": "akid-test-0000",
            "R2_SECRET_ACCESS_KEY": "secret-test-0000",
            "SN120_R2_PREFIX": "staging-v2",
        }
        resolved = resolve_r2_env(env)
        self.assertEqual(resolved["endpoint"], "https://testacct1234.r2.cloudflarestorage.com")
        self.assertEqual(resolved["bucket"], "sn120-test-bucket")
        self.assertEqual(resolved["prefix"], "staging-v2")

        store = R2ObjectStore.from_env(env, client=stub)
        store.put_object(
            "public/telemetry/hparams.json",
            b'{"v":2}',
            content_type=layout.CONTENT_TYPE_JSON,
            cache_control=layout.CACHE_CONTROL_LIVE,
            if_none_match=True,
        )
        self.assertTrue(store.exists("public/telemetry/hparams.json"))
        self.assertEqual(store.get_object("public/telemetry/hparams.json"), b'{"v":2}')
        self.assertEqual(store.list_keys("public/telemetry/"), ["public/telemetry/hparams.json"])

        # Verify boto3 call received exact bucket, prefixed key, ContentType, CacheControl, IfNoneMatch
        _, put_kwargs = stub.calls[0]
        self.assertEqual(put_kwargs["Bucket"], "sn120-test-bucket")
        self.assertEqual(put_kwargs["Key"], "staging-v2/public/telemetry/hparams.json")
        self.assertEqual(put_kwargs["ContentType"], layout.CONTENT_TYPE_JSON)
        self.assertEqual(put_kwargs["CacheControl"], layout.CACHE_CONTROL_LIVE)
        self.assertEqual(put_kwargs["IfNoneMatch"], "*")

        # Second write-once put raises PreconditionFailedError (HTTP 412)
        with self.assertRaises(PreconditionFailedError):
            store.put_object(
                "public/telemetry/hparams.json",
                b'{"v":3}',
                content_type=layout.CONTENT_TYPE_JSON,
                cache_control=layout.CACHE_CONTROL_IMMUTABLE,
                if_none_match=True,
            )

        # Missing env var raises ValueError naming the env var, never leaking values
        with self.assertRaises(ValueError) as ctx:
            resolve_r2_env({"SN120_R2_SECRET_ACCESS_KEY": "never-echo-this-secret"})
        self.assertIn("SN120_R2_ENDPOINT", str(ctx.exception))
        self.assertNotIn("never-echo-this-secret", str(ctx.exception))


class TestTelemetryPublisherAndEmitter(unittest.TestCase):
    def test_coalescing_reduces_writes_and_phase_transition_flushes_immediately(self) -> None:
        store = InMemoryObjectStore()
        pub = TelemetryPublisher(store, flush_interval_s=0.35, base_backoff_s=0.01)
        emitter = R2TelemetryEmitter(pub)
        try:
            ts = "2026-04-16T12:00:00Z"
            # Burst 20 heartbeat updates within a single coalescing window
            for i in range(20):
                emitter.on_heartbeat(
                    schema.MachinesFeed(
                        machines=[
                            schema.MachineStatusEntry(
                                machine_id="eval-0123456789abcdef",
                                role="eval",
                                status="alive",
                                last_heartbeat_at=ts,
                                last_heartbeat_age_s=float(i),
                            )
                        ],
                        updated_at=ts,
                    )
                )
            self.assertGreaterEqual(pub.stats.writes_coalesced, 15)

            # Trigger an immediate phase transition (hparams)
            t0 = time.monotonic()
            emitter.on_hparams(schema.default_sn120_v2_hparams(updated_at=ts))
            self.assertTrue(pub.flush(timeout_s=1.0))
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.5)

            # Only 1 write for machines (coalesced) + 1 for hparams
            machines_writes = [k for (k, _, _) in store.put_history if k == layout.static_key("machines")]
            self.assertLessEqual(len(machines_writes), 2)
            latest_machines = json.loads(store.get_object(layout.static_key("machines")).decode("utf-8"))
            self.assertEqual(latest_machines["machines"][0]["last_heartbeat_age_s"], 19.0)
        finally:
            emitter.close()

    def test_flaky_backend_retries_and_recovers_without_crashing(self) -> None:
        store = _FlakyStore(fail_times=2)
        pub = TelemetryPublisher(store, flush_interval_s=0.05, max_retries=3, base_backoff_s=0.01)
        try:
            pub.publish_json(
                layout.static_key("hparams"),
                schema.default_sn120_v2_hparams(),
                endpoint_name="hparams",
                immediate=True,
            )
            self.assertTrue(pub.flush(timeout_s=2.0))
            self.assertTrue(store.exists(layout.static_key("hparams")))
            st = pub.stats
            self.assertEqual(st.writes_succeeded, 1)
            self.assertEqual(st.retries, 2)
            self.assertEqual(st.publish_errors, 2)
            self.assertEqual(st.dropped_writes, 0)
        finally:
            pub.close()

    def test_always_failing_backend_drops_without_crashing_caller(self) -> None:
        store = _FlakyStore(fail_times=99)
        pub = TelemetryPublisher(store, flush_interval_s=0.05, max_retries=2, base_backoff_s=0.01)
        try:
            pub.publish_json(
                layout.static_key("hparams"),
                schema.default_sn120_v2_hparams(),
                endpoint_name="hparams",
                immediate=True,
            )
            self.assertTrue(pub.flush(timeout_s=2.0))
            st = pub.stats
            self.assertEqual(st.writes_succeeded, 0)
            self.assertEqual(st.dropped_writes, 1)
            self.assertEqual(st.retries, 2)
            self.assertEqual(st.publish_errors, 3)
        finally:
            pub.close()

    def test_hanging_backend_never_blocks_eval_loop(self) -> None:
        store = _HangingStore()
        pub = TelemetryPublisher(store, flush_interval_s=0.02, max_retries=0)
        emitter = R2TelemetryEmitter(pub)
        try:
            ts = "2026-04-16T12:00:00Z"
            t0 = time.monotonic()
            emitter.on_hparams(schema.default_sn120_v2_hparams(updated_at=ts))
            # Wait for worker to enter hanging put_object
            self.assertTrue(store.started.wait(timeout=1.0))
            # Subsequent eval-loop emits must return immediately even while backend is hung!
            t1 = time.monotonic()
            for i in range(10):
                emitter.on_queue(
                    schema.QueueAndTrainingFeed(queued_hotkeys_count=i, total_batches_trained=10, updated_at=ts)
                )
            emit_elapsed = time.monotonic() - t1
            self.assertLess(emit_elapsed, 0.1)
            # Bounded flush returns False instead of hanging forever
            self.assertFalse(pub.flush(timeout_s=0.05))
            # Release backend and confirm drain completes cleanly
            store.release.set()
            self.assertTrue(pub.flush(timeout_s=2.0))
            self.assertTrue(store.exists(layout.static_key("queue_and_training")))
            self.assertLess(time.monotonic() - t0, 3.0)
        finally:
            store.release.set()
            emitter.close()

    def test_privacy_guard_cannot_be_bypassed_through_emitter(self) -> None:
        store = InMemoryObjectStore()
        guard = PrivacyGuard(environ={"SN120_R2_SECRET_ACCESS_KEY": "top-secret-r2-key-999"})
        pub = TelemetryPublisher(store, privacy_guard=guard, flush_interval_s=0.05)
        emitter = R2TelemetryEmitter(pub)
        try:
            ts = "2026-04-16T12:00:00Z"
            # 1. Raw IP in machine_id -> blocked before write
            with self.assertRaises(PrivacyViolationError):
                emitter.on_heartbeat(
                    schema.MachinesFeed(
                        machines=[
                            schema.MachineStatusEntry(
                                machine_id="10.0.1.25",
                                role="eval",
                                status="alive",
                                last_heartbeat_at=ts,
                                last_heartbeat_age_s=1.0,
                            )
                        ],
                        updated_at=ts,
                    )
                )
            # 2. Non-crowned king batch/LoRA -> blocked before write
            failed_king = schema.KingManifest(
                king_id="k-fail",
                epoch_id="e0001",
                miner_uid=9,
                miner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                crowned_at=ts,
                composite_score=0.2,
                parent_base_hash="0" * 64,
                expected_base_hash="1" * 64,
                batch_sha256="2" * 64,
                batch_key=layout.king_batch_key("k-fail"),
                lora_sha256="3" * 64,
                status=MinerStatus.FAILED.value,
            )
            with self.assertRaises(PrivacyViolationError):
                emitter.on_crown(
                    failed_king,
                    batch_payload={"groups": [{"prompt": "secret"}]},
                    lora_files={"adapter_model.safetensors": b"weights"},
                )
            self.assertTrue(pub.flush(timeout_s=1.0))
            self.assertEqual(store.list_keys(), [])
            self.assertEqual(pub.stats.privacy_blocks, 2)
        finally:
            emitter.close()

    def test_full_epoch_lifecycle_and_cache_control_headers(self) -> None:
        store = InMemoryObjectStore()
        pub = TelemetryPublisher(store, flush_interval_s=0.05)
        emitter = R2TelemetryEmitter(pub)
        self.assertIsInstance(emitter, TelemetryEmitter)
        self.assertIsInstance(NullEmitter(), TelemetryEmitter)

        try:
            ts = "2026-04-16T12:00:00Z"
            hk = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
            task = schema.TaskRecord(task_id="t1", family="code", prompt="Write fib(n)", tests=["assert fib(5)==5"], added_at=ts)

            emitter.on_hparams(schema.default_sn120_v2_hparams(updated_at=ts))
            emitter.on_task_pool("global", schema.GlobalEnvPoolFeed(pool_hash="a" * 64, tasks=[task], updated_at=ts))
            emitter.on_task_pool("eval", schema.EvalPoolFeed(pool_hash="b" * 64, tasks=[task], updated_at=ts))
            emitter.on_epoch_open(
                schema.EpochStatusFeed(epoch_id="e0001", phase="evaluating", opened_at=ts, updated_at=ts, active_seats=2, total_tasks=1),
                schema.ActiveEvalTasksFeed(
                    epoch_id="e0001",
                    tasks=[
                        schema.ActiveTaskProgress(
                            task_id="t1", family="code", prompt=task.prompt, tests=task.tests, total_seats=2, status="running"
                        )
                    ],
                    updated_at=ts,
                ),
            )
            # Rollout with a secret in stdout -> must be redacted
            emitter.on_rollout(
                schema.RolloutRecord(
                    epoch_id="e0001",
                    seat_id="s0",
                    miner_hotkey=hk,
                    task_id="t1",
                    family="code",
                    sample_idx=0,
                    prompt_hash=task.content_hash,
                    output="def fib(n): ...",
                    stdout="connecting to 10.0.0.4:8000 token=supersecrettoken12345",
                    passed=True,
                    score=1.0,
                    created_at=ts,
                )
            )
            scores = schema.ScoresFeed(
                epoch_id="e0001",
                seats=[
                    schema.SeatScoreSummary(
                        seat_id="s0",
                        miner_hotkey=hk,
                        miner_uid=7,
                        status="crowned",
                        per_family_normalized={"code": 1.0},
                        composite_score=1.0,
                        margin_to_leader=0.0,
                        completed_tasks=1,
                    )
                ],
                common_completed_tasks=1,
                leader_seat_id="s0",
                finalized=True,
                updated_at=ts,
            )
            king = schema.KingManifest(
                king_id="k0001",
                epoch_id="e0001",
                miner_uid=7,
                miner_hotkey=hk,
                crowned_at=ts,
                composite_score=1.0,
                parent_base_hash="0" * 64,
                expected_base_hash="1" * 64,
                batch_sha256="2" * 64,
                batch_key=layout.king_batch_key("k0001"),
                lora_sha256="3" * 64,
                lora_files=[
                    schema.KingLoraFileRef(
                        name="adapter_model.safetensors",
                        key=layout.king_lora_file_key("k0001", "adapter_model.safetensors"),
                        sha256="4" * 64,
                        size_bytes=12,
                    )
                ],
                status="crowned",
            )
            emitter.on_crown(
                king,
                batch_payload={"version": "affine-batch-v4", "groups": [{"prompt": "p", "output": "o"}]},
                lora_files={"adapter_model.safetensors": b"lora-weights"},
            )
            emitter.on_epoch_close(
                schema.EpochStatusFeed(epoch_id="e0001", phase="closed", opened_at=ts, updated_at=ts, closed_at=ts),
                scores,
                schema.NetworkStatusFeed(
                    epoch_id="e0001",
                    epoch_phase="closed",
                    current_king_id="k0001",
                    current_king_hotkey=hk,
                    current_king_uid=7,
                    current_king_emission_epochs_remaining=5,
                    updated_at=ts,
                ),
            )
            self.assertTrue(pub.flush(timeout_s=2.0))

            # Verify Cache-Control: live pointers vs immutable artifacts
            self.assertEqual(store.get_metadata(layout.static_key("index")).cache_control, layout.CACHE_CONTROL_LIVE)
            self.assertEqual(store.get_metadata(layout.static_key("network_status")).cache_control, layout.CACHE_CONTROL_LIVE)
            self.assertEqual(store.get_metadata(layout.static_key("kings_latest")).cache_control, layout.CACHE_CONTROL_LIVE)
            self.assertEqual(store.get_metadata(layout.static_key("kings_index")).cache_control, layout.CACHE_CONTROL_LIVE)
            self.assertEqual(store.get_metadata(layout.static_key("scores_latest")).cache_control, layout.CACHE_CONTROL_LIVE)

            self.assertEqual(store.get_metadata(layout.king_manifest_key("k0001")).cache_control, layout.CACHE_CONTROL_IMMUTABLE)
            self.assertEqual(store.get_metadata(layout.king_batch_key("k0001")).cache_control, layout.CACHE_CONTROL_IMMUTABLE)
            self.assertEqual(
                store.get_metadata(layout.king_lora_file_key("k0001", "adapter_model.safetensors")).cache_control,
                layout.CACHE_CONTROL_IMMUTABLE,
            )
            self.assertEqual(store.get_metadata(layout.epoch_scores_key("e0001")).cache_control, layout.CACHE_CONTROL_IMMUTABLE)
            self.assertEqual(
                store.get_metadata(layout.epoch_rollouts_manifest_key("e0001")).cache_control,
                layout.CACHE_CONTROL_IMMUTABLE,
            )
            self.assertEqual(
                store.get_metadata(layout.epoch_rollouts_seat_key("e0001", "s0")).cache_control,
                layout.CACHE_CONTROL_IMMUTABLE,
            )

            # Verify rollout JSONL had stdout redacted
            rollout_line = json.loads(
                store.get_object(layout.epoch_rollouts_seat_key("e0001", "s0")).decode("utf-8").strip()
            )
            self.assertNotIn("10.0.0.4", rollout_line["stdout"])
            self.assertNotIn("supersecrettoken12345", rollout_line["stdout"])
            self.assertIn(REDACTED, rollout_line["stdout"])
        finally:
            emitter.close()


if __name__ == "__main__":
    unittest.main()
