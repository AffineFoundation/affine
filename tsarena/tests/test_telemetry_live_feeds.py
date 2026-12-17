"""Unit tests for SN120 v2 live telemetry feeds: rollouts_per_min_1m, live_series, live_history."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from tsarena.telemetry import layout, schema
from tsarena.telemetry.privacy import PrivacyGuard, PrivacyViolationError
from tsarena.telemetry.publisher import (
    InMemoryObjectStore,
    LocalDirObjectStore,
    R2TelemetryEmitter,
    TelemetryPublisher,
)

# Privacy scan patterns
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
# Strip UTC ISO timestamps before checking host:port patterns
_ISO_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z")
_HOST_PORT_RE = re.compile(r"\b[a-zA-Z0-9][a-zA-Z0-9.-]*:\d{2,5}\b")
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(?:token|secret|api[_-]?key|access[_-]?key|password|private[_-]?key)\s*=\s*(?!\[REDACTED\])[^\s\"',}]+"
)


class _FakeClock:
    def __init__(self, start_unix: float) -> None:
        self.now = float(start_unix)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class TestLiveTelemetryFeeds(unittest.TestCase):
    def test_rollouts_per_min_1m_idle_steady_and_window_edge(self) -> None:
        clock = _FakeClock(1_760_000_000.0)
        store = InMemoryObjectStore()
        pub = TelemetryPublisher(store, flush_interval_s=0.02)
        emitter = R2TelemetryEmitter(pub, clock=clock)
        try:
            # Idle before any rollouts -> 0.0
            self.assertEqual(emitter.rollouts_per_min_1m(), 0.0)

            ts0 = schema.format_utc_iso(clock.now)
            emitter.on_epoch_open(
                schema.EpochStatusFeed(
                    epoch_id="e0001",
                    phase="evaluating",
                    opened_at=ts0,
                    updated_at=ts0,
                    active_seats=2,
                    total_tasks=20,
                ),
                schema.ActiveEvalTasksFeed(epoch_id="e0001", tasks=[], updated_at=ts0),
            )
            self.assertTrue(pub.flush(timeout_s=2.0))
            ep = json.loads(store.get_object(layout.static_key("epoch_status")).decode("utf-8"))
            self.assertEqual(ep["rollouts_per_min_1m"], 0.0)
            self.assertIsInstance(ep["rollouts_per_min_1m"], float)

            # Steady rate: 12 rollouts spaced 5s apart (at t+0, t+5, ..., t+55) -> 12.0/min
            hk = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
            for i in range(12):
                if i > 0:
                    clock.advance(5.0)
                emitter.on_rollout(
                    schema.RolloutRecord(
                        epoch_id="e0001",
                        seat_id="s0",
                        miner_hotkey=hk,
                        task_id=f"t{i}",
                        family="code",
                        sample_idx=0,
                        prompt_hash="a" * 64,
                        output="ok",
                        passed=True,
                        score=1.0,
                        created_at=schema.format_utc_iso(clock.now),
                    )
                )
            self.assertEqual(emitter.rollouts_per_min_1m(), 12.0)
            self.assertTrue(pub.flush(timeout_s=2.0))
            ep = json.loads(store.get_object(layout.static_key("epoch_status")).decode("utf-8"))
            self.assertEqual(ep["rollouts_per_min_1m"], 12.0)

            # Window edge: first rollout was at start_unix (now is start_unix + 55.0).
            # At +59.9s (4.9s later), all 12 are still inside (now - 60, now].
            clock.advance(4.9)
            self.assertEqual(emitter.rollouts_per_min_1m(), 12.0)
            # At +60.0s (0.1s later), the first rollout at t=0 is exactly 60.0s old -> dropped -> 11.0.
            clock.advance(0.1)
            self.assertEqual(emitter.rollouts_per_min_1m(), 11.0)

            # After 65s of silence, rate returns to 0.0 and record_live_sample updates epoch_status.
            clock.advance(65.0)
            self.assertEqual(emitter.rollouts_per_min_1m(), 0.0)
            emitter.record_live_sample(immediate=True)
            self.assertTrue(pub.flush(timeout_s=2.0))
            ep = json.loads(store.get_object(layout.static_key("epoch_status")).decode("utf-8"))
            self.assertEqual(ep["rollouts_per_min_1m"], 0.0)
        finally:
            emitter.close()

    def test_live_series_bucketing_trimming_cap_and_restart_persistence(self) -> None:
        clock = _FakeClock(1_760_000_000.0)
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalDirObjectStore(Path(tmp))
            pub = TelemetryPublisher(store, flush_interval_s=0.02)
            emitter = R2TelemetryEmitter(pub, clock=clock)
            try:
                # Two samples within the same 60s bucket coalesce to one point
                emitter.on_queue(
                    schema.QueueAndTrainingFeed(
                        queued_hotkeys_count=3,
                        total_batches_trained=1,
                        updated_at=schema.format_utc_iso(clock.now),
                    )
                )
                clock.advance(10.0)
                emitter.on_queue(
                    schema.QueueAndTrainingFeed(
                        queued_hotkeys_count=7,
                        total_batches_trained=2,
                        updated_at=schema.format_utc_iso(clock.now),
                    )
                )
                self.assertTrue(pub.flush(timeout_s=2.0))
                series = json.loads(store.get_object(layout.static_key("live_series")).decode("utf-8"))
                self.assertEqual(series["schema_version"], schema.SCHEMA_VERSION)
                self.assertEqual(series["bucket_seconds"], 60)
                self.assertEqual(len(series["points"]), 1)
                self.assertEqual(series["points"][0]["queued_hotkeys"], 7)

                # Feed 4400 distinct 1-minute buckets (>72h = 4320 points) directly into series state
                # via record_live_sample to verify deterministic cap at 4320 and 72h trim.
                base = (int(clock.now) // 60) * 60
                for minute in range(1, 4401):
                    clock.now = float(base + minute * 60)
                    emitter._queued_hotkeys = minute % 13
                    emitter._running_seats = minute % 5
                    emitter._build_live_series_locked(clock.now)
                emitter.record_live_sample(immediate=True)
                self.assertTrue(pub.flush(timeout_s=2.0))

                series = json.loads(store.get_object(layout.static_key("live_series")).decode("utf-8"))
                pts = series["points"]
                self.assertEqual(len(pts), 4320)
                ts_vals = [schema.parse_utc_iso_unix(p["ts"]) for p in pts]
                self.assertEqual(ts_vals, sorted(ts_vals))
                self.assertLessEqual(ts_vals[-1] - ts_vals[0], 72 * 3600)
                last_before_restart = pts[-1]
            finally:
                emitter.close()

            # Restart: new publisher + emitter on the same LocalDirObjectStore rebuilds prior series
            clock.advance(60.0)
            pub2 = TelemetryPublisher(store, flush_interval_s=0.02)
            emitter2 = R2TelemetryEmitter(pub2, clock=clock)
            try:
                emitter2.record_live_sample(immediate=True)
                self.assertTrue(pub2.flush(timeout_s=2.0))
                series2 = json.loads(store.get_object(layout.static_key("live_series")).decode("utf-8"))
                pts2 = series2["points"]
                self.assertEqual(len(pts2), 4320)
                # Prior latest point should now be second-to-last
                self.assertEqual(pts2[-2], last_before_restart)
            finally:
                emitter2.close()

    def test_live_history_schema_statuses_and_72h_trim(self) -> None:
        clock = _FakeClock(1_760_000_000.0)
        store = InMemoryObjectStore()
        pub = TelemetryPublisher(store, flush_interval_s=0.02)
        emitter = R2TelemetryEmitter(pub, clock=clock)
        try:
            hk_old = "5OldMiner111111111111111111111111111111111111111"
            hk_win = "5WinMiner222222222222222222222222222222222222222"
            hk_fail = "5FailMiner33333333333333333333333333333333333333"
            hk_run = "5RunMiner444444444444444444444444444444444444444"

            # Epoch 0 at t=0 (will be >72h old later)
            ts_old = schema.format_utc_iso(clock.now)
            emitter.on_epoch_open(
                schema.EpochStatusFeed(epoch_id="e0000", phase="evaluating", opened_at=ts_old, updated_at=ts_old, active_seats=1),
                schema.ActiveEvalTasksFeed(epoch_id="e0000", tasks=[], updated_at=ts_old),
            )
            emitter.on_crown(
                schema.KingManifest(
                    king_id="k0000",
                    epoch_id="e0000",
                    miner_uid=1,
                    miner_hotkey=hk_old,
                    crowned_at=ts_old,
                    composite_score=0.58,
                    parent_base_hash="0" * 64,
                    expected_base_hash="1" * 64,
                    batch_sha256="2" * 64,
                    batch_key=layout.king_batch_key("k0000"),
                    lora_sha256="3" * 64,
                    status="crowned",
                )
            )
            emitter.on_epoch_close(
                schema.EpochStatusFeed(epoch_id="e0000", phase="closed", opened_at=ts_old, updated_at=ts_old, closed_at=ts_old),
                schema.ScoresFeed(
                    epoch_id="e0000",
                    seats=[
                        schema.SeatScoreSummary(
                            seat_id="s0",
                            miner_hotkey=hk_old,
                            miner_uid=1,
                            status="crowned",
                            per_family_normalized={"code": 0.60, "math": 0.56},
                            composite_score=0.58,
                            margin_to_leader=0.0,
                            completed_tasks=10,
                        )
                    ],
                    finalized=True,
                    updated_at=ts_old,
                ),
            )

            # Advance 73 hours -> e0000 is now outside 72h window
            clock.advance(73 * 3600.0)
            ts_new = schema.format_utc_iso(clock.now)
            emitter.on_epoch_open(
                schema.EpochStatusFeed(epoch_id="e0001", phase="evaluating", opened_at=ts_new, updated_at=ts_new, active_seats=3),
                schema.ActiveEvalTasksFeed(epoch_id="e0001", tasks=[], updated_at=ts_new),
            )
            emitter.on_rollout(
                schema.RolloutRecord(
                    epoch_id="e0001",
                    seat_id="s0",
                    miner_hotkey=hk_win,
                    task_id="t1",
                    family="code",
                    sample_idx=0,
                    prompt_hash="a" * 64,
                    output="ok",
                    passed=True,
                    score=1.0,
                    created_at=ts_new,
                )
            )
            emitter.on_score(
                schema.ScoresFeed(
                    epoch_id="e0001",
                    seats=[
                        schema.SeatScoreSummary(
                            seat_id="s0",
                            miner_hotkey=hk_win,
                            miner_uid=12,
                            status="crowned",
                            per_family_normalized={"code": 0.72, "math": 0.68, "reasoning": 0.64},
                            composite_score=0.68,
                            margin_to_leader=0.0,
                            completed_tasks=50,
                        ),
                        schema.SeatScoreSummary(
                            seat_id="s1",
                            miner_hotkey=hk_fail,
                            miner_uid=19,
                            status="disqualified",
                            per_family_normalized={"code": 0.30},
                            composite_score=0.30,
                            margin_to_leader=-0.38,
                            completed_tasks=5,
                            dq_reason="oom",
                        ),
                        schema.SeatScoreSummary(
                            seat_id="s2",
                            miner_hotkey=hk_run,
                            miner_uid=25,
                            status="evaluating",
                            per_family_normalized={"code": 0.61},
                            composite_score=0.61,
                            margin_to_leader=-0.07,
                            completed_tasks=20,
                        ),
                    ],
                    finalized=False,
                    updated_at=ts_new,
                ),
                finalized=False,
            )
            emitter.on_crown(
                schema.KingManifest(
                    king_id="k0001",
                    epoch_id="e0001",
                    miner_uid=12,
                    miner_hotkey=hk_win,
                    crowned_at=ts_new,
                    composite_score=0.68,
                    parent_base_hash="1" * 64,
                    expected_base_hash="2" * 64,
                    batch_sha256="3" * 64,
                    batch_key=layout.king_batch_key("k0001"),
                    lora_sha256="4" * 64,
                    status="crowned",
                )
            )

            self.assertTrue(pub.flush(timeout_s=2.0))
            hist = json.loads(store.get_object(layout.static_key("live_history")).decode("utf-8"))
            self.assertEqual(hist["schema_version"], schema.SCHEMA_VERSION)
            self.assertTrue(schema.is_utc_iso_z(hist["updated_at"]))

            # Old >72h king and eval must be trimmed
            self.assertEqual(len(hist["king"]), 1)
            self.assertEqual(hist["king"][0]["epoch"], "e0001")
            self.assertEqual(hist["king"][0]["hotkey"], hk_win)
            self.assertAlmostEqual(hist["king"][0]["score"], 0.68)

            by_hk = {e["hotkey"]: e for e in hist["evaluations"]}
            self.assertNotIn(hk_old, by_hk)
            self.assertEqual(by_hk[hk_win]["status"], "won")
            self.assertEqual(by_hk[hk_win]["uid"], 12)
            self.assertEqual(by_hk[hk_win]["rollouts"], 1)
            self.assertEqual(by_hk[hk_win]["families"]["code"], 0.72)
            self.assertEqual(by_hk[hk_fail]["status"], "failed")
            self.assertEqual(by_hk[hk_run]["status"], "running")
            self.assertIsNone(by_hk[hk_run]["finished_at"])

            # Verify index.json lists both live_series and live_history
            idx = json.loads(store.get_object(layout.static_key("index")).decode("utf-8"))
            self.assertIn("live_series", idx["feeds"])
            self.assertEqual(idx["feeds"]["live_series"]["key"], "public/telemetry/live_series.json")
            self.assertIn("live_history", idx["feeds"])
            self.assertEqual(idx["feeds"]["live_history"]["key"], "public/telemetry/live_history.json")
        finally:
            emitter.close()

    def test_atomic_valid_json_and_full_privacy_scan(self) -> None:
        clock = _FakeClock(1_760_000_000.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = LocalDirObjectStore(root)
            guard = PrivacyGuard(environ={"SN120_R2_SECRET_ACCESS_KEY": "super-secret-r2-val-xyz"})
            pub = TelemetryPublisher(store, privacy_guard=guard, flush_interval_s=0.02)
            emitter = R2TelemetryEmitter(pub, clock=clock)
            try:
                ts = schema.format_utc_iso(clock.now)
                hk_king = "5KingHotkey1111111111111111111111111111111111111"
                hk_fail = "5FailedHotkey22222222222222222222222222222222222"

                emitter.on_hparams(schema.default_sn120_v2_hparams(updated_at=ts))
                emitter.on_epoch_open(
                    schema.EpochStatusFeed(epoch_id="e0001", phase="evaluating", opened_at=ts, updated_at=ts, active_seats=2, total_tasks=2),
                    schema.ActiveEvalTasksFeed(epoch_id="e0001", tasks=[], updated_at=ts),
                )
                emitter.on_queue(schema.QueueAndTrainingFeed(queued_hotkeys_count=4, total_batches_trained=10, updated_at=ts))
                emitter.on_rollout(
                    schema.RolloutRecord(
                        epoch_id="e0001",
                        seat_id="s0",
                        miner_hotkey=hk_king,
                        task_id="t1",
                        family="code",
                        sample_idx=0,
                        prompt_hash="a" * 64,
                        output="def f(): return 1",
                        stdout="host 198.51.100.7:8443 token=leakme999999 api_key=abc123456",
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
                            miner_hotkey=hk_king,
                            miner_uid=7,
                            status="crowned",
                            per_family_normalized={"code": 0.70, "math": 0.65},
                            composite_score=0.675,
                            margin_to_leader=0.0,
                            completed_tasks=2,
                        ),
                        schema.SeatScoreSummary(
                            seat_id="s1",
                            miner_hotkey=hk_fail,
                            miner_uid=8,
                            status="disqualified",
                            per_family_normalized={"code": 0.20},
                            composite_score=0.20,
                            margin_to_leader=-0.475,
                            completed_tasks=1,
                            dq_reason="failed on 203.0.113.9:9000 secret=mysecret123",
                        ),
                    ],
                    finalized=True,
                    updated_at=ts,
                )
                emitter.on_crown(
                    schema.KingManifest(
                        king_id="k0001",
                        epoch_id="e0001",
                        miner_uid=7,
                        miner_hotkey=hk_king,
                        crowned_at=ts,
                        composite_score=0.675,
                        parent_base_hash="0" * 64,
                        expected_base_hash="1" * 64,
                        batch_sha256="2" * 64,
                        batch_key=layout.king_batch_key("k0001"),
                        lora_sha256="3" * 64,
                        status="crowned",
                    ),
                    batch_payload={"version": "v4", "groups": [{"prompt": "p", "output": "o"}]},
                    lora_files={"adapter_model.safetensors": b"king-weights"},
                )
                emitter.on_epoch_close(
                    schema.EpochStatusFeed(epoch_id="e0001", phase="closed", opened_at=ts, updated_at=ts, closed_at=ts),
                    scores,
                )

                # Attempt to inject a forbidden secret / IP into live_history via publish_json -> blocked
                with self.assertRaises(PrivacyViolationError):
                    pub.publish_json(
                        layout.static_key("live_history"),
                        {"schema_version": schema.SCHEMA_VERSION, "updated_at": ts, "batch_url": "https://r2.example/failed-batch.json"},
                        endpoint_name="live_history",
                    )

                self.assertTrue(pub.flush(timeout_s=2.0))
            finally:
                emitter.close()

            # 1. No temp files left behind (atomic rename completed)
            tmp_files = [p for p in root.rglob(".tmp-*")]
            self.assertEqual(tmp_files, [])

            # 2. Every published JSON/JSONL file parses cleanly and passes privacy scan
            all_keys = store.list_keys("public/")
            self.assertIn("public/telemetry/index.json", all_keys)
            self.assertIn("public/telemetry/epoch_status.json", all_keys)
            self.assertIn("public/telemetry/live_series.json", all_keys)
            self.assertIn("public/telemetry/live_history.json", all_keys)

            for key in all_keys:
                raw = store.get_object(key)
                if key.endswith(".json"):
                    parsed = json.loads(raw.decode("utf-8"))
                    self.assertIsInstance(parsed, dict)
                elif key.endswith(".jsonl"):
                    for line in raw.decode("utf-8").splitlines():
                        if line.strip():
                            json.loads(line)
                else:
                    continue  # binary LoRA file

                text = raw.decode("utf-8")
                scrubbed = _ISO_TS_RE.sub("<TS>", text)
                self.assertEqual(_IPV4_RE.findall(scrubbed), [], f"IPv4 leaked in {key}")
                # Exclude URL schemes like https:// when checking host:port
                no_schemes = scrubbed.replace("https://", "").replace("http://", "")
                self.assertEqual(_HOST_PORT_RE.findall(no_schemes), [], f"host:port leaked in {key}")
                self.assertEqual(_SECRET_ASSIGN_RE.findall(no_schemes), [], f"secret/token/key= leaked in {key}")
                self.assertNotIn("super-secret-r2-val-xyz", text)
                for forbidden_val in ("leakme999999", "abc123456", "mysecret123", "198.51.100.7", "203.0.113.9"):
                    self.assertNotIn(forbidden_val, text, f"{forbidden_val} leaked in {key}")

            # 3. Specifically verify live_history has no batch/LoRA references for any miner
            hist_text = store.get_object(layout.static_key("live_history")).decode("utf-8")
            self.assertNotIn("batch_key", hist_text)
            self.assertNotIn("batch_url", hist_text)
            self.assertNotIn("lora_url", hist_text)
            self.assertNotIn("safetensors", hist_text)


if __name__ == "__main__":
    unittest.main()
