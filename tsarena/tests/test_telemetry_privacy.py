"""Adversarial unit tests for tsarena.telemetry.privacy (fail-closed privacy guard)."""

from __future__ import annotations

import threading
import unittest

from tsarena.telemetry.privacy import (
    REDACTED,
    ArtifactKind,
    MinerStatus,
    PrivacyGuard,
    PrivacyViolationError,
    sanitize_free_text,
)


class TestPrivacyGuardArtifactAuthorization(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = PrivacyGuard(environ={"SN120_R2_SECRET_ACCESS_KEY": "super-secret-r2-token-value"})

    def test_blocks_queued_miner_batch_and_lora(self) -> None:
        for kind in (ArtifactKind.MINER_BATCH, ArtifactKind.KING_BATCH):
            with self.assertRaises(PrivacyViolationError):
                self.guard.validate_and_sanitize(
                    "public/telemetry/kings/k1/batch.json",
                    {"groups": [{"prompt": "p"}]},
                    artifact_kind=kind,
                    miner_status=MinerStatus.QUEUED,
                    is_king=False,
                )
        for kind in (ArtifactKind.MINER_LORA, ArtifactKind.KING_LORA):
            with self.assertRaises(PrivacyViolationError):
                self.guard.validate_and_sanitize(
                    "public/telemetry/kings/k1/lora/adapter.safetensors",
                    b"fake-weights",
                    artifact_kind=kind,
                    miner_status=MinerStatus.QUEUED,
                    is_king=False,
                )

    def test_blocks_failed_and_disqualified_and_duplicate_miner_artifacts(self) -> None:
        for bad_status in (
            MinerStatus.FAILED,
            MinerStatus.DISQUALIFIED,
            MinerStatus.DUPLICATE,
            MinerStatus.EVALUATING,
            MinerStatus.TRAINING,
            MinerStatus.SCORED,
            MinerStatus.UNKNOWN,
            None,
            "",
            "something_weird",
        ):
            with self.assertRaises(PrivacyViolationError, msg=f"batch should block for {bad_status!r}"):
                self.guard.validate_and_sanitize(
                    "public/telemetry/kings/k2/batch.json",
                    {"groups": [{"prompt": "p"}]},
                    artifact_kind=ArtifactKind.KING_BATCH,
                    miner_status=bad_status,
                    is_king=False,
                )
            with self.assertRaises(PrivacyViolationError, msg=f"lora should block for {bad_status!r}"):
                self.guard.validate_and_sanitize(
                    "public/telemetry/kings/k2/lora/adapter.safetensors",
                    b"fake-weights",
                    artifact_kind=ArtifactKind.KING_LORA,
                    miner_status=bad_status,
                    is_king=False,
                )

    def test_allows_crowned_king_batch_and_lora_immediately(self) -> None:
        clean_batch = self.guard.validate_and_sanitize(
            "public/telemetry/kings/k100/batch.json",
            {"version": "affine-batch-v4", "groups": [{"prompt": "2+2?", "output": "4"}]},
            artifact_kind=ArtifactKind.KING_BATCH,
            miner_status=MinerStatus.CROWNED,
            king_id="k100",
        )
        self.assertEqual(clean_batch["version"], "affine-batch-v4")

        raw_lora = self.guard.validate_and_sanitize(
            "public/telemetry/kings/k100/lora/adapter_model.safetensors",
            b"\x00\x01safetensors-bytes",
            artifact_kind=ArtifactKind.KING_LORA,
            is_king=True,
            king_id="k100",
        )
        self.assertEqual(raw_lora, b"\x00\x01safetensors-bytes")

    def test_king_demotion_does_not_retract_already_public_king_data(self) -> None:
        # Crown k200 first
        self.guard.validate_and_sanitize(
            "public/telemetry/kings/k200/batch.json",
            {"groups": [{"prompt": "hi"}]},
            artifact_kind=ArtifactKind.KING_BATCH,
            miner_status=MinerStatus.CROWNED,
            king_id="k200",
        )
        # Later demoted: re-publishing/updating already-public king k200 stays allowed
        clean = self.guard.validate_and_sanitize(
            "public/telemetry/kings/k200/manifest.json",
            {
                "king_id": "k200",
                "batch_key": "public/telemetry/kings/k200/batch.json",
                "status": "demoted",
            },
            artifact_kind=ArtifactKind.KING_MANIFEST,
            miner_status=MinerStatus.DEMOTED,
            is_king=False,
            king_id="k200",
        )
        self.assertEqual(clean["king_id"], "k200")

        # But a NEW non-king batch (k201) from a demoted miner is still blocked!
        with self.assertRaises(PrivacyViolationError):
            self.guard.validate_and_sanitize(
                "public/telemetry/kings/k201/batch.json",
                {"groups": [{"prompt": "new-non-king"}]},
                artifact_kind=ArtifactKind.KING_BATCH,
                miner_status=MinerStatus.DEMOTED,
                is_king=False,
                king_id="k201",
            )

    def test_status_flip_race_is_fail_closed(self) -> None:
        # Concurrent attempts with non-crowned statuses must all fail while crowned succeeds.
        failures = 0
        successes = 0
        lock = threading.Lock()

        def worker(idx: int) -> None:
            nonlocal failures, successes
            for _ in range(25):
                status = MinerStatus.CROWNED if idx == 0 else MinerStatus.FAILED
                kid = "k-race-win" if idx == 0 else f"k-race-lose-{idx}"
                try:
                    self.guard.validate_and_sanitize(
                        f"public/telemetry/kings/{kid}/batch.json",
                        {"groups": []},
                        artifact_kind=ArtifactKind.KING_BATCH,
                        miner_status=status,
                        king_id=kid,
                    )
                    with lock:
                        successes += 1
                except PrivacyViolationError:
                    with lock:
                        failures += 1

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(successes, 25)
        self.assertEqual(failures, 75)


class TestPrivacyGuardAdversarialLeaks(unittest.TestCase):
    def setUp(self) -> None:
        self.env_secret = "r2-prod-secret-998877665544"
        self.guard = PrivacyGuard(environ={"SN120_R2_SECRET_ACCESS_KEY": self.env_secret})

    def test_blocks_forbidden_keys_and_zones(self) -> None:
        for bad_key in (
            "private/ff/v1/miners/hk/batch.json",
            "pending/rounds/r1/loras/000/adapter.safetensors",
            "public/../private/batch.json",
            "public/telemetry/machines.json?X-Amz-Signature=deadbeef",
            "public/telemetry/PrIvAtE/batch.json",
            "public/telemetry/foo\u200bbar.json",
            "telemetry/index.json",
        ):
            with self.assertRaises(PrivacyViolationError, msg=bad_key):
                self.guard.guard_key(bad_key)

    def test_blocks_queued_batch_leaks_in_queue_feed_including_nested_and_mixed_case(self) -> None:
        leaky_payloads = [
            {"queued_hotkeys_count": 3, "batch_url": "https://affine.io/public/foo"},
            {"queued_hotkeys_count": 3, "BATCH_PAYLOAD": {"a": 1}},
            {"queued_hotkeys_count": 3, "nested": [{"batch\u200b_key": "public/x"}]},
            {"queued_hotkeys_count": 3, "nested": {"deep": {"LoRa_Weights": "abc"}}},
            {"queued_hotkeys_count": 3, "groups": [{"prompt": "secret"}]},
            {"queued_hotkeys_count": 3, "stages": [{"sft": []}]},
            {"queued_hotkeys_count": 3, "note": "see private/rounds/r1/batches/hk.json"},
            {"queued_hotkeys_count": 3, "note": "see PENDING/rounds/r1/loras/001"},
            {"queued_hotkeys_count": 3, "url": "https://example.com/obj?X-Amz-Signature=abcdef123456"},
        ]
        for payload in leaky_payloads:
            with self.assertRaises(PrivacyViolationError, msg=f"failed to block {payload!r}"):
                self.guard.validate_and_sanitize(
                    "public/telemetry/queue_and_training.json",
                    payload,
                    artifact_kind=ArtifactKind.QUEUE_AND_TRAINING,
                )

    def test_blocks_secrets_ips_host_port_ssh_internal_hosts_in_machines_feed(self) -> None:
        adversarial_values = [
            ("ipv4", "10.0.42.19"),
            ("ipv4_port", "192.168.1.50:8000"),
            ("ipv6", "fe80::1ff:fe23:4567:890a"),
            ("ipv6_bracket", "[2001:db8::1]:8443"),
            ("host_port", "gpu-box-01.prod:8000"),
            ("localhost_port", "localhost:9000"),
            ("ssh_url", "ssh://root@gpu-node-1:22"),
            ("ssh_user_host", "root@eval-node-02"),
            ("internal_host", "worker-03.compute.internal"),
            ("cluster_local", "vllm.default.svc.cluster.local"),
            ("aws_key", "AKIAIOSFODNN7EXAMPLE"),
            ("openai_key", "sk-proj-abcdefghijklmnopqrstuvwxyz123456"),
            ("github_pat", "ghp_1234567890abcdefghij1234567890abcd"),
            ("hf_token", "hf_abcdefghijklmnopqrstuvwxyz123456"),
            ("jwt", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"),
            ("bearer", "Bearer YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXo="),
            ("x_api_key_hex", "X-API-Key: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"),
            ("base64_secret_assign", "secret_access_key=YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXoxMjM0NTY="),
            ("hex_query_sig", "https://affine.io/public/x?sig=deadbeef0123456789abcdef01234567"),
            ("pem_key", "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----"),
            ("url_login", "https://admin:hunter2@storage.example.com/bucket"),
            ("url_query", "https://affine.io/obj?token=abcdef1234567890"),
            ("env_secret", f"leaked {self.env_secret} here"),
            ("mnemonic", "abandon ability able about above absent absorb abstract absurd abuse access accident"),
            ("unicode_fullwidth_ip", "１０.０.０.１"),
            ("unicode_zwsp_token", "sk-\u200bproj-abcdefghijklmnopqrstuvwxyz123456"),
            ("unicode_mixed_ssh", "SsH://ubuntu@node-01"),
        ]
        for label, val in adversarial_values:
            with self.assertRaises(PrivacyViolationError, msg=f"failed to block {label}: {val!r}") as ctx:
                self.guard.validate_and_sanitize(
                    "public/telemetry/machines.json",
                    {"machines": [{"machine_id": "eval-0123456789abcdef", "note": val}]},
                    artifact_kind=ArtifactKind.MACHINES,
                )
            # Never echo the raw secret in the exception message
            self.assertNotIn(self.env_secret, str(ctx.exception))
            if label in ("aws_key", "openai_key", "github_pat", "hf_token", "pem_key"):
                self.assertNotIn(val, str(ctx.exception))

    def test_blocks_sensitive_patterns_in_dict_keys(self) -> None:
        for bad_key in ("api_key", "API-KEY", "Password", "ssh_host", "ip_address", "port", "10.0.0.1", "Api\u200bKey"):
            with self.assertRaises(PrivacyViolationError, msg=f"key {bad_key!r}"):
                self.guard.validate_and_sanitize(
                    "public/telemetry/machines.json",
                    {bad_key: "innocent"},
                    artifact_kind=ArtifactKind.MACHINES,
                )

    def test_sanitizes_rollout_free_text_while_hard_blocking_structured_fields(self) -> None:
        records = [
            {
                "epoch_id": "e0001",
                "seat_id": "s0",
                "miner_hotkey": "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",
                "task_id": "t1",
                "family": "code",
                "output": "Connecting to 10.0.0.5:8080 with sk-proj-abcdefghijklmnopqrstuvwxyz123456",
                "stdout": (
                    f"env={self.env_secret} ssh://root@node-01:22 "
                    "https://user:pass@host.example.com/a?X-Amz-Signature=deadbeef "
                    "worker-1.compute.internal [2001:db8::1]:443 "
                    "abandon ability able about above absent absorb abstract absurd abuse access accident"
                ),
                "stderr": "-----BEGIN PRIVATE KEY-----\nSECRETBYTES\n-----END PRIVATE KEY-----",
                "created_at": "2026-04-16T12:34:56Z",
            }
        ]
        clean = self.guard.validate_and_sanitize_jsonl(
            "public/telemetry/epochs/e0001/rollouts/seat_s0.jsonl",
            records,
            artifact_kind=ArtifactKind.ROLLOUT,
        )
        row = clean[0]
        self.assertEqual(row["created_at"], "2026-04-16T12:34:56Z")
        for forbidden in (
            "10.0.0.5",
            "8080",
            "sk-proj-",
            self.env_secret,
            "ssh://",
            "user:pass",
            "X-Amz-Signature",
            "compute.internal",
            "2001:db8::1",
            "abandon ability",
            "SECRETBYTES",
        ):
            self.assertNotIn(forbidden, row["output"])
            self.assertNotIn(forbidden, row["stdout"])
            self.assertNotIn(forbidden, row["stderr"])
        self.assertIn(REDACTED, row["output"])
        self.assertIn(REDACTED, row["stdout"])
        self.assertIn(REDACTED, row["stderr"])

        # Structured field (e.g. task_id) containing an IP MUST still hard-block!
        bad_record = dict(records[0], task_id="10.0.0.5")
        with self.assertRaises(PrivacyViolationError):
            self.guard.validate_and_sanitize_jsonl(
                "public/telemetry/epochs/e0001/rollouts/seat_s0.jsonl",
                [bad_record],
                artifact_kind=ArtifactKind.ROLLOUT,
            )

    def test_allows_clean_public_urls_hashes_and_iso_timestamps(self) -> None:
        payload = {
            "schema_version": "sn120-telemetry-v2.0",
            "updated_at": "2026-04-16T12:34:56.789000Z",
            "public_url": "https://affine.io/public/telemetry/index.json",
            "pool_hash": "a" * 64,
            "base_model": "Qwen/Qwen3.6-35B-A3B",
            "machine_id": "eval-0123456789abcdef",
        }
        clean = self.guard.validate_and_sanitize(
            "public/telemetry/network_status.json",
            payload,
            artifact_kind=ArtifactKind.GENERIC_FEED,
        )
        self.assertEqual(clean, payload)

    def test_sanitize_free_text_preserves_normal_code_and_math(self) -> None:
        text = "Result: x = 42, accuracy = 0.9125, timestamp 2026-04-16T12:34:56Z, version 3.6.1"
        self.assertEqual(sanitize_free_text(text), text)

    def test_g14_redacts_bare_ports_and_ssh_scp_forms_without_false_positives(self) -> None:
        cases = [
            ("ssh root@192.0.2.10 -p 2222", ["192.0.2.10", "2222"]),
            ("ssh -p 22022 root@198.51.100.42", ["198.51.100.42", "22022"]),
            ("scp -P 2222 ./data.tar root@203.0.113.7:/tmp/data.tar", ["203.0.113.7", "2222"]),
            ("daemon --host 192.0.2.10 --port 8780", ["192.0.2.10", "8780"]),
            ("daemon --port=9090 --workers 4", ["9090"]),
            ("connected with port=8780 ssh_port=2222", ["8780", "2222"]),
            ("docker run -p 8080:80 ubuntu:24.04", ["8080:80", "8080"]),
            ("connect failed to worker-01.pod:8780", ["worker-01.pod", "8780"]),
            ("connect failed to 192.0.2.55:8000", ["192.0.2.55", "8000"]),
        ]
        for raw, forbidden_tokens in cases:
            cleaned = sanitize_free_text(raw)
            for tok in forbidden_tokens:
                self.assertNotIn(tok, cleaned, f"leaked {tok!r} in {cleaned!r} (from {raw!r})")
            self.assertIn(REDACTED, cleaned)
            # Structured field detection must also hard-block these
            with self.assertRaises(PrivacyViolationError, msg=f"should block structured field: {raw!r}"):
                self.guard.validate_and_sanitize(
                    "public/telemetry/machines.json",
                    {"command": raw},
                    artifact_kind=ArtifactKind.MACHINES,
                )

        # No false positives on normal metrics, floats, counts, or words ending in "port"
        safe_strings = [
            "score=0.95 p=0.03 epochs 200 pass@1",
            "top-p sampling -p 0.5 temperature 0.7",
            "support=10 report=250 export=1",
            "mean=0.8125 std=0.0412 n=128",
        ]
        for s in safe_strings:
            self.assertEqual(sanitize_free_text(s), s, f"false positive redaction on {s!r}")
            clean = self.guard.validate_and_sanitize(
                "public/telemetry/scores.json",
                {"summary": s},
                artifact_kind=ArtifactKind.SCORES,
            )
            self.assertEqual(clean["summary"], s)


if __name__ == "__main__":
    unittest.main()
