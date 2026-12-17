"""Unit tests for tsarena.telemetry.layout and tsarena.telemetry.schema."""

from __future__ import annotations

import datetime as _dt
import json
import unittest

from tsarena.telemetry import layout, schema


class TestTelemetryLayout(unittest.TestCase):
    def test_all_endpoints_under_public_prefix(self) -> None:
        self.assertGreaterEqual(len(layout.TELEMETRY_ENDPOINTS), 15)
        seen_names: set[str] = set()
        seen_templates: set[str] = set()
        for spec in layout.TELEMETRY_ENDPOINTS:
            self.assertTrue(spec.key_template.startswith("public/"), spec.key_template)
            self.assertNotIn("..", spec.key_template)
            self.assertNotIn(spec.name, seen_names)
            self.assertNotIn(spec.key_template, seen_templates)
            seen_names.add(spec.name)
            seen_templates.add(spec.key_template)
        self.assertEqual(set(layout.KEY_LAYOUT.keys()), seen_names)

    def test_key_builders_and_safe_part_validation(self) -> None:
        self.assertEqual(layout.static_key("index"), "public/telemetry/index.json")
        self.assertEqual(layout.static_key("llms_txt"), "public/llms.txt")
        self.assertEqual(layout.epoch_scores_key("e0001"), "public/telemetry/epochs/e0001/scores.json")
        self.assertEqual(
            layout.epoch_rollouts_manifest_key("e0001"),
            "public/telemetry/epochs/e0001/rollouts/manifest.json",
        )
        self.assertEqual(
            layout.epoch_rollouts_seat_key("e0001", "seat0"),
            "public/telemetry/epochs/e0001/rollouts/seat_seat0.jsonl",
        )
        self.assertEqual(layout.king_manifest_key("k001"), "public/telemetry/kings/k001/manifest.json")
        self.assertEqual(layout.king_batch_key("k001"), "public/telemetry/kings/k001/batch.json")
        self.assertEqual(
            layout.king_lora_file_key("k001", "adapter_model.safetensors"),
            "public/telemetry/kings/k001/lora/adapter_model.safetensors",
        )
        for bad in ("", ".", "..", "../secret", "a/b", "a\\b", "foo?bar=1", " leadingspace"):
            with self.assertRaises(ValueError):
                layout.safe_key_part(bad)
        with self.assertRaises(ValueError):
            layout.static_key("epoch_scores")

    def test_cache_control_policy(self) -> None:
        self.assertEqual(layout.cache_control_for("network_status"), layout.CACHE_CONTROL_LIVE)
        self.assertEqual(layout.cache_control_for("epoch_scores", finalized=False), layout.CACHE_CONTROL_LIVE)
        self.assertEqual(layout.cache_control_for("epoch_scores", finalized=True), layout.CACHE_CONTROL_IMMUTABLE)
        self.assertEqual(layout.cache_control_for("king_manifest"), layout.CACHE_CONTROL_IMMUTABLE)
        self.assertEqual(layout.cache_control_for("king_batch"), layout.CACHE_CONTROL_IMMUTABLE)
        self.assertEqual(layout.cache_control_for("king_lora_file"), layout.CACHE_CONTROL_IMMUTABLE)

    def test_public_base_url_env(self) -> None:
        self.assertEqual(layout.get_public_base_url({}), "https://affine.io")
        self.assertEqual(
            layout.get_public_base_url({"SN120_PUBLIC_URL": "https://telemetry.example.com/"}),
            "https://telemetry.example.com",
        )
        with self.assertRaises(ValueError):
            layout.get_public_base_url({"SN120_PUBLIC_URL": "ftp://bad.example.com"})


class TestTelemetrySchema(unittest.TestCase):
    def test_utc_iso_z_helpers(self) -> None:
        now = schema.utc_now_iso()
        self.assertTrue(schema.is_utc_iso_z(now))
        self.assertTrue(now.endswith("Z"))
        self.assertEqual(schema.format_utc_iso("2026-04-16T12:00:00+00:00"), "2026-04-16T12:00:00Z")
        dt = _dt.datetime(2026, 4, 16, 12, 0, 0, tzinfo=_dt.timezone.utc)
        self.assertEqual(schema.format_utc_iso(dt), "2026-04-16T12:00:00.000000Z")
        self.assertFalse(schema.is_utc_iso_z("2026-04-16T12:00:00+00:00"))
        self.assertFalse(schema.is_utc_iso_z("2026-04-16 12:00:00"))
        with self.assertRaises(ValueError):
            schema.require_utc_iso_z("2026-04-16T12:00:00+00:00")

    def test_anonymize_machine_id_deterministic_and_non_leaky(self) -> None:
        mid1 = schema.anonymize_machine_id("10.20.30.40:8000", "eval", salt="unit-test-salt-1234")
        mid2 = schema.anonymize_machine_id("10.20.30.40:8000", "eval", salt="unit-test-salt-1234")
        mid3 = schema.anonymize_machine_id("10.20.30.41:8000", "eval", salt="unit-test-salt-1234")
        self.assertEqual(mid1, mid2)
        self.assertNotEqual(mid1, mid3)
        self.assertTrue(mid1.startswith("eval-"))
        self.assertNotIn("10.20", mid1)
        self.assertNotIn("8000", mid1)
        with self.assertRaises(ValueError):
            schema.anonymize_machine_id("node1", "eval", salt="short")

    def test_all_feeds_serialize_with_schema_version_and_utc_z(self) -> None:
        ts = "2026-04-16T12:00:00Z"
        task = schema.TaskRecord(
            task_id="t1",
            family="math",
            prompt="What is 2+2?",
            tests=["assert ans == 4"],
            metadata={"source": "unit"},
            added_at=ts,
        )
        self.assertEqual(len(task.content_hash), 64)

        feeds = [
            schema.GlobalEnvPoolFeed(pool_hash="a" * 64, tasks=[task], updated_at=ts),
            schema.EvalPoolFeed(pool_hash="b" * 64, tasks=[task], updated_at=ts),
            schema.ActiveEvalTasksFeed(
                epoch_id="e0001",
                tasks=[
                    schema.ActiveTaskProgress(
                        task_id="t1",
                        family="math",
                        prompt="What is 2+2?",
                        tests=["assert ans == 4"],
                        completed_seats=2,
                        total_seats=4,
                        status="running",
                    )
                ],
                updated_at=ts,
            ),
            schema.RolloutRecord(
                epoch_id="e0001",
                seat_id="s0",
                miner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                task_id="t1",
                family="math",
                sample_idx=0,
                prompt_hash=task.content_hash,
                output="4",
                passed=True,
                score=1.0,
                created_at=ts,
            ),
            schema.RolloutsManifestFeed(
                epoch_id="e0001",
                seats=[
                    schema.RolloutSeatRef(
                        seat_id="s0",
                        miner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                        key=layout.epoch_rollouts_seat_key("e0001", "s0"),
                        line_count=1,
                        sha256="c" * 64,
                        updated_at=ts,
                    )
                ],
                updated_at=ts,
            ),
            schema.ScoresFeed(
                epoch_id="e0001",
                seats=[
                    schema.SeatScoreSummary(
                        seat_id="s0",
                        miner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                        miner_uid=7,
                        status="crowned",
                        per_family_normalized={"math": 0.9},
                        composite_score=0.9,
                        margin_to_leader=0.0,
                        completed_tasks=150,
                        task_scores=[schema.TaskScoreEntry(task_id="t1", family="math", score=1.0, passed=True)],
                    )
                ],
                common_completed_tasks=150,
                leader_seat_id="s0",
                updated_at=ts,
            ),
            schema.default_sn120_v2_hparams(updated_at=ts),
            schema.MachinesFeed(
                machines=[
                    schema.MachineStatusEntry(
                        machine_id="eval-0123456789abcdef",
                        role="eval",
                        status="alive",
                        last_heartbeat_at=ts,
                        last_heartbeat_age_s=2.5,
                        gpu_utilization_pct=87.5,
                        gpu_memory_pct=63.0,
                        container_count=8,
                        cache_utilization_pct=41.2,
                    )
                ],
                updated_at=ts,
            ),
            schema.QueueAndTrainingFeed(
                queued_hotkeys_count=12,
                total_batches_trained=104,
                in_flight_training_count=4,
                training_time_stats=schema.TrainingTimeStats(
                    count=104, min_s=120.0, p50_s=640.0, mean_s=700.0, p95_s=1400.0, max_s=3100.0
                ),
                updated_at=ts,
            ),
            schema.KingManifest(
                king_id="k0001",
                epoch_id="e0001",
                miner_uid=7,
                miner_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                crowned_at=ts,
                composite_score=0.9,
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
                        size_bytes=1024,
                    )
                ],
            ),
            schema.KingsIndexFeed(kings=[{"king_id": "k0001", "epoch_id": "e0001"}], updated_at=ts),
            schema.EpochStatusFeed(epoch_id="e0001", phase="evaluating", opened_at=ts, updated_at=ts),
            schema.NetworkStatusFeed(
                epoch_id="e0001",
                epoch_phase="evaluating",
                current_king_id="k0001",
                current_king_hotkey="5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                current_king_uid=7,
                current_king_emission_epochs_remaining=5,
                judge_health=schema.JudgeCircuitBreakerHealth(state="closed", failure_rate=0.01),
                infra_error_drop_counts={"timeout": 2},
                updated_at=ts,
            ),
            schema.build_explorer_index(updated_at=ts),
        ]

        for feed in feeds:
            raw = feed.to_json_bytes()
            parsed = json.loads(raw.decode("utf-8"))
            self.assertEqual(parsed["schema_version"], schema.SCHEMA_VERSION)

    def test_default_hparams_has_confirmed_sn120_v2_values(self) -> None:
        hp = schema.default_sn120_v2_hparams()
        self.assertEqual(hp.base_model, "Qwen/Qwen3.6-35B-A3B")
        self.assertEqual(hp.epoch_rules["per_batch_train_cap_min"], 200)
        self.assertEqual(hp.epoch_rules["stall_trim_min"], 30)
        self.assertEqual(hp.epoch_rules["king_emission_epochs"], 5)
        self.assertEqual(hp.epoch_rules["crown_rule"], "highest_eligible_score")
        self.assertEqual(hp.epoch_rules["duplicate_exclusion"], "byte_identical_only")
        self.assertEqual(hp.eval_boxes["topology"], "2x 8xB300")


if __name__ == "__main__":
    unittest.main()
