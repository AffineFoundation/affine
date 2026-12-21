"""Tests for SN120 Channel 1 intake, SealedBox presigned mailbox, and MULTI120 curve spec."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from nacl.signing import SigningKey

from sn120_epoch import channel1, presigned


def _make_ed25519_miner(seed_byte: int) -> tuple[SigningKey, str]:
    sk = SigningKey(bytes([seed_byte]) * 32)
    ss58 = presigned.encode_ss58_public_key(bytes(sk.verify_key))
    return sk, ss58


def test_ss58_encode_decode_roundtrip_and_errors():
    sk, ss58 = _make_ed25519_miner(7)
    assert presigned.decode_ss58_public_key(ss58) == bytes(sk.verify_key)

    # Corrupted checksum
    bad = ss58[:-1] + ("1" if ss58[-1] != "1" else "2")
    with pytest.raises(presigned.PresignedCryptoError):
        presigned.decode_ss58_public_key(bad)

    # Wrong network prefix
    net0 = presigned.encode_ss58_public_key(bytes(sk.verify_key), network=0)
    with pytest.raises(presigned.PresignedCryptoError):
        presigned.decode_ss58_public_key(net0, expected_network=42)


def test_sealedbox_roundtrip_formats_and_wrong_key(tmp_path):
    sk1, hk1 = _make_ed25519_miner(11)
    sk2, _ = _make_ed25519_miner(22)
    obj_key = presigned.submission_object_key(epoch=3, uid=5, hotkey=hk1)
    payload = presigned.build_presigned_payload(
        put_url=f"https://private.r2.example/{obj_key}?sig=secret",
        object_key=obj_key,
        epoch=3,
        uid=5,
        hotkey=hk1,
        expires_at=dt.datetime(2026, 12, 22, 0, 0, tzinfo=dt.timezone.utc),
        max_bytes=1024 * 1024,
    )

    ct_b64 = presigned.encrypt_presigned_url(hk1, payload, as_base64=True)
    assert isinstance(ct_b64, str)
    assert "sig=secret" not in ct_b64

    # Decrypt via SigningKey, raw seed bytes, hex string, JSON dict, JSON file, mock Keypair
    assert presigned.decrypt_presigned_url(sk1, ct_b64) == payload
    assert presigned.decrypt_presigned_url(bytes(sk1), ct_b64) == payload
    assert presigned.decrypt_presigned_url("0x" + bytes(sk1).hex(), ct_b64) == payload
    assert presigned.decrypt_presigned_url({"secretSeed": "0x" + bytes(sk1).hex()}, ct_b64) == payload

    keyfile = tmp_path / "hotkey.json"
    keyfile.write_text(json.dumps({"secretSeed": "0x" + bytes(sk1).hex()}))
    assert presigned.decrypt_presigned_url(keyfile, ct_b64) == payload

    class FakeEdKeypair:
        crypto_type = 0
        seed_hex = "0x" + bytes(sk1).hex()

    assert presigned.decrypt_presigned_url(FakeEdKeypair(), ct_b64) == payload

    # Wrong Ed25519 key must fail
    with pytest.raises(presigned.PresignedCryptoError):
        presigned.decrypt_presigned_url(sk2, ct_b64)

    # sr25519 keypair (crypto_type=1) must fail explicitly
    class FakeSrKeypair:
        crypto_type = 1
        seed_hex = "0x" + bytes(sk1).hex()

    with pytest.raises(presigned.PresignedCryptoError, match="Ed25519"):
        presigned.decrypt_presigned_url(FakeSrKeypair(), ct_b64)


def test_publish_presigned_mailbox_and_upload_enforcement():
    sk1, hk1 = _make_ed25519_miner(1)
    sk2, hk2 = _make_ed25519_miner(2)
    public_store: dict[str, dict] = {}
    private_store: dict[str, bytes] = {}

    manifest = presigned.publish_epoch_presigned_urls(
        epoch=4,
        hotkeys_by_uid={1: hk1, 2: hk2, 99: "not-a-valid-ss58"},
        presign_put=lambda obj_key, _ct: f"https://priv.r2.example/{obj_key}?tok=abc",
        put_public_json=lambda k, obj: public_store.__setitem__(k, dict(obj)),
        expires_at="2026-12-22T00:00:00Z",
        max_bytes=512,
    )

    assert manifest["published_count"] == 2
    assert manifest["skipped_count"] == 1
    assert presigned.presigned_manifest_key(4) in public_store
    assert presigned.presigned_hotkey_key(4, hk1) in public_store
    assert presigned.presigned_hotkey_key(4, hk2) in public_store

    env1 = public_store[presigned.presigned_hotkey_key(4, hk1)]
    dec1 = presigned.decrypt_presigned_url(sk1, env1)
    assert dec1["object_key"] == presigned.submission_object_key(4, 1, hk1)

    # Miner 2 cannot decrypt Miner 1's envelope
    with pytest.raises(presigned.PresignedCryptoError):
        presigned.decrypt_presigned_url(sk2, env1)

    # Upload within max_bytes succeeds and returns exact sha256
    batch_bytes = json.dumps({"hotkey": hk1, "rows": [1, 2, 3]}).encode("utf-8")

    def fake_put(url: str, data: bytes, headers: dict) -> int:
        assert url == dec1["put_url"]
        private_store[dec1["object_key"]] = data
        return 200

    res = presigned.upload_batch_via_presigned_url(batch_bytes, dec1, http_put=fake_put)
    assert res["sha256"] == hashlib.sha256(batch_bytes).hexdigest()
    assert res["object_key"] == dec1["object_key"]
    assert private_store[dec1["object_key"]] == batch_bytes

    # Exceeding max_bytes is rejected before PUT
    with pytest.raises(presigned.PresignedCryptoError, match="max_bytes"):
        presigned.upload_batch_via_presigned_url(b"x" * 513, dec1, http_put=fake_put)


def test_channel1_commitment_encode_decode_roundtrip():
    _, hk = _make_ed25519_miner(3)
    obj_key = presigned.submission_object_key(epoch=12, uid=7, hotkey=hk)
    sha = hashlib.sha256(b"hello-sn120").hexdigest()

    encoded = channel1.encode_commitment_payload(epoch=12, sha256_hex=sha, object_key=obj_key)
    fields = encoded["fields"]
    # Should split across >1 RawN field because payload > 128 bytes
    assert len(fields[0]) >= 2

    decoded = channel1.decode_commitment_fields(fields)
    assert decoded is not None
    assert decoded.epoch == 12
    assert decoded.sha256 == sha
    assert decoded.object_key == obj_key

    # Also accepts JSON payload
    json_raw = json.dumps({"epoch": 12, "sha256": sha, "object_key": obj_key}).encode("utf-8")
    json_fields = [[{f"Raw{len(json_raw)}": list(json_raw)}]]
    decoded_json = channel1.decode_commitment_fields(json_fields)
    assert decoded_json is not None and decoded_json.sha256 == sha and decoded_json.object_key == obj_key

    # Unrelated commitment returns None
    unrelated = [[{f"Raw4": list(b"noop")}]]
    assert channel1.decode_commitment_fields(unrelated) is None


def test_channel1_filter_and_snapshot_verification_and_dedup():
    _, hk1 = _make_ed25519_miner(10)
    _, hk2 = _make_ed25519_miner(20)
    _, hk3 = _make_ed25519_miner(30)
    _, hk4 = _make_ed25519_miner(40)
    _, hk5 = _make_ed25519_miner(50)

    reg = {1: hk1, 2: hk2, 3: hk3, 4: hk4, 5: hk5}
    k1 = presigned.submission_object_key(1, 1, hk1)
    k2 = presigned.submission_object_key(1, 2, hk2)
    k3 = presigned.submission_object_key(1, 3, hk3)
    k4 = presigned.submission_object_key(1, 4, hk4)
    k5 = presigned.submission_object_key(1, 5, hk5)

    b1 = json.dumps({"hotkey": hk1, "prompts": ["p1"], "rewards": [1.0]}).encode("utf-8")
    # hk2 submits exact same content with only hotkey changed -> canonical duplicate!
    b2_clone = json.dumps({"hotkey": hk2, "prompts": ["p1"], "rewards": [1.0]}).encode("utf-8")
    b3_bad_sha = json.dumps({"hotkey": hk3, "prompts": ["p3"], "rewards": [0.5]}).encode("utf-8")
    b5_ok = json.dumps({"hotkey": hk5, "prompts": ["p5"], "rewards": [0.8]}).encode("utf-8")

    objects = {k1: b1, k2: b2_clone, k3: b3_bad_sha, k5: b5_ok}  # k4 missing

    commits = [
        # Out of window (too early) -> ignored
        channel1.Channel1Commitment(uid=1, hotkey=hk1, epoch=1, sha256=hashlib.sha256(b"old").hexdigest(), object_key=k1, block=99),
        # Valid earliest submission
        channel1.Channel1Commitment(uid=1, hotkey=hk1, epoch=1, sha256=hashlib.sha256(b1).hexdigest(), object_key=k1, block=105),
        # Clone submitted later -> rejected as duplicate_batch
        channel1.Channel1Commitment(uid=2, hotkey=hk2, epoch=1, sha256=hashlib.sha256(b2_clone).hexdigest(), object_key=k2, block=110),
        # Wrong sha256 -> rejected as sha256_mismatch
        channel1.Channel1Commitment(uid=3, hotkey=hk3, epoch=1, sha256="0" * 64, object_key=k3, block=112),
        # Missing object in private R2 -> rejected as missing_object
        channel1.Channel1Commitment(uid=4, hotkey=hk4, epoch=1, sha256="a" * 64, object_key=k4, block=115),
        # Valid second distinct submission
        channel1.Channel1Commitment(uid=5, hotkey=hk5, epoch=1, sha256=hashlib.sha256(b5_ok).hexdigest(), object_key=k5, block=120),
        # Wrong epoch -> ignored
        channel1.Channel1Commitment(uid=5, hotkey=hk5, epoch=2, sha256=hashlib.sha256(b5_ok).hexdigest(), object_key=k5, block=121),
    ]

    snap = channel1.verify_epoch_snapshot(
        commits,
        epoch=1,
        open_block=100,
        close_block=200,
        fetch_object=objects.get,
        registered_hotkeys=reg,
    )

    assert [a.uid for a in snap.accepted] == [1, 5]
    assert [a.queue_pos for a in snap.accepted] == [0, 1]
    reasons = {r.uid: r.reason for r in snap.rejected}
    assert reasons == {2: "duplicate_batch", 3: "sha256_mismatch", 4: "missing_object"}

    # Spoofed object_key pointing to another UID's key is rejected
    spoof = [channel1.Channel1Commitment(uid=2, hotkey=hk2, epoch=1, sha256=hashlib.sha256(b1).hexdigest(), object_key=k1, block=106)]
    snap2 = channel1.verify_epoch_snapshot(spoof, epoch=1, open_block=100, close_block=200, fetch_object=objects.get, registered_hotkeys=reg)
    assert not snap2.accepted
    assert snap2.rejected[0].reason == "wrong_object_key"


def test_multi120_commit_burn_curve_spec_and_set_commitment_call():
    spec = channel1.build_multi120_commit_burn_curve_spec()
    assert spec["dry_run"] is True
    assert spec["multisig"] == "MULTI120"
    assert spec["pallet"] == "AdminUtils"
    assert [c["call"] for c in spec["calls"]] == [
        "sudo_set_commit_burn_max",
        "sudo_set_commit_burn_min",
        "sudo_set_commit_burn_half_life",
        "sudo_set_commit_burn_increase_mult",
        "sudo_set_commit_burn_enabled",
    ]
    for c in spec["calls"]:
        assert c["pallet"] == "AdminUtils"
        assert (c["call_params"]["netuid"], c["call_params"]["mecid"], c["call_params"]["channel"]) == (120, 0, 1)
    by = {c["call"]: c["call_params"] for c in spec["calls"]}
    assert by["sudo_set_commit_burn_max"]["value"] == 10_000_000_000
    assert by["sudo_set_commit_burn_min"]["value"] == 10_000_000
    assert by["sudo_set_commit_burn_half_life"]["value"] == 617
    # exact decimal U64F64 bits for 1.15 (and verify SN3's 1.09 exact bits too)
    assert by["sudo_set_commit_burn_increase_mult"]["value"] == {"bits": 21213755684765984358}
    assert channel1.u64f64_bits(1.09) == 20106951040343411261
    assert by["sudo_set_commit_burn_enabled"]["enabled"] is True
    assert spec["readback"]["key"] == [120, 1]
    assert 7.9 <= spec["summary"]["equilibrium_batches_per_epoch"] <= 8.2

    b = channel1.build_multi120_commit_burn_curve_spec(half_life=500, increase_mult=1.19)
    byb = {c["call"]: c["call_params"] for c in b["calls"]}
    assert byb["sudo_set_commit_burn_half_life"]["value"] == 500
    assert byb["sudo_set_commit_burn_increase_mult"]["value"] == {"bits": 21951625447714366423}
    for bad in ({"increase_mult": 3.5}, {"half_life": 70000}, {"half_life": 0}):
        with pytest.raises(ValueError):
            channel1.build_multi120_commit_burn_curve_spec(**bad)

    assert channel1.slippage_max_burn_rao(1_000_000) == 11_250_000
    assert channel1.slippage_max_burn_rao(0) == 10_000_000
    assert channel1.slippage_max_burn_rao(9_978_265) == int(9_978_265 * 1.25) + 10_000_000
    with pytest.raises(ValueError):
        channel1.slippage_max_burn_rao(-1)

    _, hk = _make_ed25519_miner(9)
    obj_key = presigned.submission_object_key(1, 3, hk)
    call = channel1.build_set_commitment_call_spec(
        hotkey_ss58=hk,
        epoch=1,
        sha256_hex="f" * 64,
        object_key=obj_key,
        max_burn_rao=500_000_000,
    )
    assert call["dry_run"] is True
    assert call["call_params"]["netuid"] == 120
    assert call["call_params"]["mecid"] == 0
    assert call["call_params"]["channel"] == 1
    assert call["call_params"]["max_burn"] == 500_000_000


def test_miner_cli_fetch_presigned_and_commit_channel1_dry_run(tmp_path):
    sk, hk = _make_ed25519_miner(42)
    obj_key = presigned.submission_object_key(5, 11, hk)
    payload = presigned.build_presigned_payload(
        put_url=f"https://priv.r2.example/{obj_key}?sig=xyz",
        object_key=obj_key,
        epoch=5,
        uid=11,
        hotkey=hk,
        expires_at="2026-12-22T00:00:00Z",
        max_bytes=100_000,
    )
    env_path = tmp_path / "envelope.json"
    env_path.write_text(json.dumps({"ciphertext_b64": presigned.encrypt_presigned_url(hk, payload)}))
    key_path = tmp_path / "hk.json"
    key_path.write_text(json.dumps({"secretSeed": "0x" + bytes(sk).hex()}))

    miner_script = Path(__file__).resolve().parents[3] / "miner" / "affine_miner.py"
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[3])}

    p1 = subprocess.run(
        [sys.executable, str(miner_script), "fetch-presigned", "--envelope", str(env_path), "--ed25519-key", str(key_path)],
        capture_output=True, text=True, check=True, env=env,
    )
    out1 = json.loads(p1.stdout)
    assert out1["put_url"] == payload["put_url"]
    assert out1["object_key"] == obj_key

    sha = hashlib.sha256(b"batch-content").hexdigest()
    p2 = subprocess.run(
        [
            sys.executable, str(miner_script), "commit-channel1",
            "--epoch", "5", "--hotkey", hk, "--sha256", sha, "--object-key", obj_key, "--dry-run",
        ],
        capture_output=True, text=True, check=True, env=env,
    )
    out2 = json.loads(p2.stdout)
    assert out2["dry_run"] is True
    assert out2["call_params"]["netuid"] == 120
    assert out2["call_params"]["channel"] == 1


def test_miner_cli_commit_channel1_slippage_guard():
    _, hk = _make_ed25519_miner(11)
    obj_key = presigned.submission_object_key(5, 3, hk)
    miner_script = Path(__file__).resolve().parents[3] / "miner" / "affine_miner.py"
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    base = [sys.executable, str(miner_script), "commit-channel1", "--epoch", "5", "--hotkey", hk,
            "--sha256", "a" * 64, "--object-key", obj_key, "--dry-run"]
    out = json.loads(subprocess.run(base + ["--live-burn-rao", "1000000"], capture_output=True, text=True, check=True, env=env).stdout)
    assert out["call_params"]["max_burn"] == 11_250_000
    out = json.loads(subprocess.run(base, capture_output=True, text=True, check=True, env=env).stdout)
    assert out["call_params"]["max_burn"] == 10_000_000_000
    out = json.loads(subprocess.run(base + ["--live-burn-rao", "1000000", "--max-burn-rao", "10500000"],
                                   capture_output=True, text=True, check=True, env=env).stdout)
    assert out["call_params"]["max_burn"] == 10_500_000
