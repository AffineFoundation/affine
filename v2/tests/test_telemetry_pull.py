"""Read-only telemetry sync (``v2/site/telemetry_pull.py``) tested against a moto S3 fake."""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import boto3
import pytest
from moto.server import ThreadedMotoServer

from sn120_v2.r2 import R2Store

SITE_DIR = Path(__file__).parents[1] / "site"
TELEMETRY_PULL = SITE_DIR / "telemetry_pull.py"
REPO_ROOT = Path(__file__).parents[2]
TSARENA_LAYOUT_PATH = REPO_ROOT / "tsarena" / "tsarena" / "telemetry" / "layout.py"
UNIT_PATH = Path(__file__).parents[1] / "systemd" / "sn120-v2-telemetry-pull.service"
SECRET = "fake-secret-value-never-shown"
SYNC_INDEX = "public/telemetry/.sync_index.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_load_module("build", SITE_DIR / "build.py")
telemetry_pull = _load_module("telemetry_pull", TELEMETRY_PULL)
tsarena_layout = _load_module("tsarena_telemetry_layout", TSARENA_LAYOUT_PATH)


@pytest.fixture(scope="module")
def endpoint():
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    yield f"http://{host}:{port}"
    server.stop()


@pytest.fixture
def env(endpoint):
    bucket = f"b-{uuid.uuid4().hex}"
    cfg = {
        "SN120_R2_ENDPOINT": endpoint,
        "SN120_R2_BUCKET": bucket,
        "SN120_R2_ACCESS_KEY_ID": "fake-id",
        "SN120_R2_SECRET_ACCESS_KEY": SECRET,
    }
    raw = boto3.client(
        "s3",
        endpoint_url=endpoint,
        region_name="auto",
        aws_access_key_id="fake-id",
        aws_secret_access_key=SECRET,
    )
    raw.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": "auto"})
    return cfg


@pytest.fixture
def store(env):
    return R2Store.from_env(env, attempts=1)


def run_cli(env: dict[str, str], site: Path, *extra: str) -> subprocess.CompletedProcess:
    if site.parent.is_dir():
        site.mkdir(exist_ok=True)
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("SN120_", "R2_"))}
    done = subprocess.run(
        [sys.executable, str(TELEMETRY_PULL), "--site-dir", str(site), *extra],
        capture_output=True,
        text=True,
        env={**clean_env, **env},
    )
    assert SECRET not in done.stdout + done.stderr
    assert "X-Amz" not in done.stdout + done.stderr
    return done


def tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != telemetry_pull.LOCK_FILENAME
    }


def mtimes(root: Path) -> dict[str, int]:
    return {
        str(p.relative_to(root)): p.stat().st_mtime_ns
        for p in root.rglob("*")
        if p.is_file() and p.name != telemetry_pull.LOCK_FILENAME
    }


class ReadOnlyProxy(BaseHTTPRequestHandler):
    def forward(self):
        upstream = http.client.HTTPConnection(*self.server.target)
        upstream.request(self.command, self.path, headers=dict(self.headers))
        resp = upstream.getresponse()
        body = resp.read()
        self.send_response(resp.status)
        for name, value in resp.getheaders():
            if name.lower() not in ("transfer-encoding", "connection", "content-length", "server", "date"):
                self.send_header(name, value)
        self.send_header("Content-Length", resp.getheader("Content-Length") or str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        upstream.close()

    def deny(self):
        self.server.denied.append(f"{self.command} {self.path}")
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = b"<Error><Code>AccessDenied</Code></Error>"
        self.send_response(403)
        self.send_header("Content-Type", "application/xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_HEAD = forward
    do_PUT = do_POST = do_DELETE = do_PATCH = deny

    def log_message(self, *args):
        pass


@pytest.fixture
def read_only_proxy(endpoint):
    server = ThreadingHTTPServer(("127.0.0.1", 0), ReadOnlyProxy)
    host, _, port = endpoint.removeprefix("http://").partition(":")
    server.target, server.denied = (host, int(port)), []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_allowlist_matches_tsarena_layout_and_rejects_unsafe_keys():
    # Every TELEMETRY_ENDPOINTS entry under public/telemetry/ must be accepted.
    sample_params = {"epoch_id": "e000042", "seat_id": "3", "king_id": "k_2026-01.a", "filename": "adapter_model.safetensors"}
    telemetry_specs = [spec for spec in tsarena_layout.TELEMETRY_ENDPOINTS if spec.key_template.startswith("public/telemetry/")]
    assert len(telemetry_specs) == 20

    for spec in telemetry_specs:
        key = spec.key_template.format(**sample_params)
        assert telemetry_pull.is_allowed_key(key), f"expected allowlist to accept {key}"

    # Also test every key builder helper in tsarena/tsarena/telemetry/layout.py.
    helper_keys = [
        tsarena_layout.static_key("index"),
        tsarena_layout.static_key("network_status"),
        tsarena_layout.static_key("epoch_status"),
        tsarena_layout.static_key("live_series"),
        tsarena_layout.static_key("live_history"),
        tsarena_layout.static_key("hparams"),
        tsarena_layout.static_key("global_env_pool"),
        tsarena_layout.static_key("eval_pool"),
        tsarena_layout.static_key("active_eval_tasks"),
        tsarena_layout.static_key("machines"),
        tsarena_layout.static_key("queue_and_training"),
        tsarena_layout.static_key("scores_latest"),
        tsarena_layout.static_key("kings_index"),
        tsarena_layout.static_key("kings_latest"),
        tsarena_layout.epoch_scores_key("epoch-1"),
        tsarena_layout.epoch_rollouts_manifest_key("epoch-1"),
        tsarena_layout.epoch_rollouts_seat_key("epoch-1", "0"),
        tsarena_layout.king_manifest_key("king-001"),
        tsarena_layout.king_batch_key("king-001"),
        tsarena_layout.king_lora_file_key("king-001", "adapter_config.json"),
    ]
    for key in helper_keys:
        assert telemetry_pull.is_allowed_key(key), f"helper key rejected: {key}"

    rejected = [
        "",
        "private/journal/0001.json",
        "private/ff/v1/miners/hk/batch.json",
        "pending/rounds/r000001/out.json",
        "public/mining.json",
        "public/llms.txt",
        "public/telemetry/",
        "public/telemetry/.sync_index.json",
        "public/telemetry/unknown.json",
        "public/telemetry/../mining.json",
        "public/telemetry/epochs/../index.json",
        "public/telemetry/epochs/e1/../../mining.json",
        "/public/telemetry/index.json",
        "public/telemetry/index.json\n",
        "public/telemetry/epochs/e 1/scores.json",
        "public/telemetry/epochs/e1/extra.json",
        "public/telemetry/epochs/e1/rollouts/seat_0.json",
        "public/telemetry/epochs/e1/rollouts/other_0.jsonl",
        "public/telemetry/kings/k1/lora/nested/file.bin",
        "public/telemetry/kings/k1/lora/..hidden",
        "public/telemetry/kings/k1/lora/file;rm.bin",
        "public/telemetry/kings/k1/lora/file$x.bin",
        "public/telemetry/kings/k1/lora/file\x00.bin",
        "public/telemetry\\index.json",
    ]
    for bad in rejected:
        assert not telemetry_pull.is_allowed_key(bad), f"expected allowlist to reject {bad!r}"


def test_copies_feeds_atomic_idempotent_and_readonly(env, store, read_only_proxy, tmp_path):
    feeds = {
        "public/telemetry/index.json": json.dumps({"schema_version": "v2", "key": "public/telemetry/index.json"}).encode(),
        "public/telemetry/network_status.json": json.dumps({"current_king_hotkey": "5HmYnmUYT6qe3yFMg1Ad8WLLqDvnwtjYakXBpDvoRW1Qqzb8"}).encode(),
        "public/telemetry/live_history.json": json.dumps({"points": [{"t": 1700000000, "score": 0.5}], "version": "1.2.3"}).encode(),
        "public/telemetry/scores/latest.json": json.dumps({"epoch_id": "e1", "finalized": False}).encode(),
        "public/telemetry/epochs/e1/scores.json": json.dumps({"epoch_id": "e1", "finalized": False, "seats": []}).encode(),
        "public/telemetry/epochs/e1/rollouts/manifest.json": json.dumps({"epoch_id": "e1", "finalized": False, "seats": []}).encode(),
        "public/telemetry/epochs/e1/rollouts/seat_0.jsonl": b'{"seat_id":"0","token":"[REDACTED]"}\n',
        "public/telemetry/kings/index.json": json.dumps({"kings": ["k1"]}).encode(),
        "public/telemetry/kings/k1/manifest.json": json.dumps({"king_id": "k1", "batch_key": "public/telemetry/kings/k1/batch.json"}).encode(),
        "public/telemetry/kings/k1/batch.json": json.dumps({"king_id": "k1", "groups": []}).encode(),
        "public/telemetry/kings/k1/lora/adapter_model.safetensors": b"\x00\x01binary-lora-weights",
    }
    for key, data in feeds.items():
        store.put(key, data)

    # Disallowed objects in bucket must never be copied.
    store.put("public/telemetry/not_allowed.json", b'{"bad":true}')
    store.put("public/mining.json", b'{"mining":true}')
    store.put("private/secret.json", b'{"secret":"nope"}')

    site = tmp_path / "site"
    # Pre-existing files outside public/telemetry/ and unowned file inside public/telemetry/ must stay untouched.
    (site / "index.html").parent.mkdir(parents=True, exist_ok=True)
    (site / "index.html").write_bytes(b"<html>affine</html>")
    (site / "public/telemetry").mkdir(parents=True, exist_ok=True)
    (site / "public/telemetry/operator-note.txt").write_bytes(b"keep-me")

    proxy_url = f"http://127.0.0.1:{read_only_proxy.server_address[1]}"
    ro_env = {
        "R2_ENDPOINT": proxy_url,
        "R2_BUCKET": env["SN120_R2_BUCKET"],
        "R2_ACCESS_KEY_ID": "fake-id",
        "R2_SECRET_ACCESS_KEY": SECRET,
    }

    first = run_cli(ro_env, site)
    assert first.returncode == 0, first.stderr
    assert f"wrote {len(feeds)}, unchanged 0, removed 0, skipped 1, failed 0" in first.stdout
    assert read_only_proxy.denied == []
    assert not list(site.rglob(".tmp-*"))

    files = tree(site)
    for key, data in feeds.items():
        assert files[key] == data
        assert ((site / key).stat().st_mode & 0o777) == 0o644
    assert "public/telemetry/not_allowed.json" not in files
    assert "public/mining.json" not in files
    assert "private/secret.json" not in files
    assert files["index.html"] == b"<html>affine</html>"
    assert files["public/telemetry/operator-note.txt"] == b"keep-me"
    assert SYNC_INDEX in files

    # Second run is idempotent: no rewrites, mtimes unchanged.
    before_times = mtimes(site)
    time.sleep(0.05)
    second = run_cli(ro_env, site)
    assert second.returncode == 0, second.stderr
    assert f"wrote 0, unchanged {len(feeds)}, removed 0, skipped 1, failed 0" in second.stdout
    assert mtimes(site) == before_times
    assert read_only_proxy.denied == []


def test_immutable_keys_copied_once_and_vanished_keys_removed(env, store, tmp_path):
    site = tmp_path / "site"
    store.put("public/telemetry/index.json", b'{"v":1}')
    store.put("public/telemetry/epochs/e1/scores.json", b'{"epoch_id":"e1","finalized":false,"v":1}')
    store.put("public/telemetry/epochs/e2/scores.json", b'{"epoch_id":"e2","finalized":true,"v":1}')
    store.put("public/telemetry/kings/k1/manifest.json", b'{"king_id":"k1","v":1}')

    assert run_cli(env, site).returncode == 0
    # Overwrite all four in the store.
    store.put("public/telemetry/index.json", b'{"v":2}')
    store.put("public/telemetry/epochs/e1/scores.json", b'{"epoch_id":"e1","finalized":true,"v":2}')
    store.put("public/telemetry/epochs/e2/scores.json", b'{"epoch_id":"e2","finalized":true,"v":999}')
    store.put("public/telemetry/kings/k1/manifest.json", b'{"king_id":"k1","v":999}')

    done = run_cli(env, site)
    assert done.returncode == 0, done.stderr
    assert "wrote 2, unchanged 2, removed 0" in done.stdout
    assert (site / "public/telemetry/index.json").read_bytes() == b'{"v":2}'
    assert (site / "public/telemetry/epochs/e1/scores.json").read_bytes() == b'{"epoch_id":"e1","finalized":true,"v":2}'
    # Immutable keys were NOT rewritten.
    assert (site / "public/telemetry/epochs/e2/scores.json").read_bytes() == b'{"epoch_id":"e2","finalized":true,"v":1}'
    assert (site / "public/telemetry/kings/k1/manifest.json").read_bytes() == b'{"king_id":"k1","v":1}'

    # Now e1/scores.json is finalized too, so a further overwrite is skipped.
    store.put("public/telemetry/epochs/e1/scores.json", b'{"epoch_id":"e1","finalized":true,"v":999}')
    done2 = run_cli(env, site)
    assert done2.returncode == 0
    assert (site / "public/telemetry/epochs/e1/scores.json").read_bytes() == b'{"epoch_id":"e1","finalized":true,"v":2}'

    # Delete e1/scores.json from the store; it is removed locally (and empty dir cleaned), while unowned file stays.
    (site / "public/telemetry/manual.txt").write_bytes(b"operator-file")
    store.delete("public/telemetry/epochs/e1/scores.json")
    done3 = run_cli(env, site)
    assert done3.returncode == 0, done3.stderr
    assert "removed 1" in done3.stdout
    assert not (site / "public/telemetry/epochs/e1/scores.json").exists()
    assert not (site / "public/telemetry/epochs/e1").exists()
    assert (site / "public/telemetry/manual.txt").read_bytes() == b"operator-file"


def test_lora_size_cap_skips_oversized_files(env, store, tmp_path):
    site = tmp_path / "site"
    store.put("public/telemetry/kings/k1/lora/small.bin", b"small-lora")
    store.put("public/telemetry/kings/k1/lora/huge.safetensors", b"x" * ((1 << 20) + 1024))

    done = run_cli(env, site, "--max-file-mb", "1")
    assert done.returncode == 0, done.stderr
    assert "above --max-file-mb: not copied" in done.stderr
    assert "public/telemetry/kings/k1/lora/huge.safetensors" in done.stderr
    assert (site / "public/telemetry/kings/k1/lora/small.bin").read_bytes() == b"small-lora"
    assert not (site / "public/telemetry/kings/k1/lora/huge.safetensors").exists()


@pytest.mark.parametrize(
    "label,payload,leak_marker",
    [
        ("pem_key", b'{"note":"-----BEGIN RSA PRIVATE KEY-----\\nabc"}', "BEGIN RSA PRIVATE KEY"),
        ("aws_akia", b'{"id":"AKIAIOSFODNN7EXAMPLE"}', "AKIAIOSFODNN7EXAMPLE"),
        ("bearer", b'{"auth":"Bearer supersecretTokenValue123456"}', "supersecretTokenValue123456"),
        ("hex_key", b'{"key":"0123456789abcdef0123456789abcdef01234567"}', "0123456789abcdef0123456789abcdef01234567"),
        ("named_secret", b'{"api_token":"tok_abcdef0123456789abcdef012345"}', "tok_abcdef0123456789abcdef012345"),
        ("raw_ipv4", b'{"addr":"192.168.10.42"}', "192.168.10.42"),
    ],
)
def test_secret_pattern_refusal_logs_only_key_and_exits_nonzero(env, store, tmp_path, label, payload, leak_marker):
    site = tmp_path / f"site-{label}"
    bad_key = "public/telemetry/network_status.json"
    good_key = "public/telemetry/index.json"
    store.put(good_key, b'{"ok":true}')
    store.put(bad_key, payload)

    done = run_cli(env, site)
    assert done.returncode == 1
    assert bad_key in done.stderr
    assert leak_marker not in done.stdout + done.stderr
    assert not (site / bad_key).exists()
    assert (site / good_key).read_bytes() == b'{"ok":true}'


def test_loop_mode_with_injected_clock_and_sleep(store, tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    store.put("public/telemetry/index.json", b'{"tick":1}')

    now = [1000.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        val = now[0]
        now[0] += 0.5  # simulate 0.5s sync work per call pair
        return val

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    # Single iteration: syncs once, does not sleep after final iteration.
    rc1 = telemetry_pull.run_loop(
        store,
        site,
        max_bytes=128 << 20,
        interval_s=5.0,
        clock=fake_clock,
        sleep=fake_sleep,
        max_iterations=1,
    )
    assert rc1 == 0
    assert (site / "public/telemetry/index.json").read_bytes() == b'{"tick":1}'
    assert sleeps == []

    # Two iterations: sleeps once between iteration 1 and 2 for interval_s - elapsed.
    store.put("public/telemetry/index.json", b'{"tick":2}')
    rc2 = telemetry_pull.run_loop(
        store,
        site,
        max_bytes=128 << 20,
        interval_s=5.0,
        clock=fake_clock,
        sleep=fake_sleep,
        max_iterations=2,
    )
    assert rc2 == 0
    assert (site / "public/telemetry/index.json").read_bytes() == b'{"tick":2}'
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(4.5)


def test_cli_validates_interval_and_systemd_unit(env, tmp_path):
    site = tmp_path / "site"
    bad = run_cli(env, site, "--loop", "--interval-s", "1")
    assert bad.returncode == 2
    assert "--interval-s" in bad.stderr

    unit = UNIT_PATH.read_text()
    assert "Type=simple" in unit
    assert "Restart=always" in unit
    assert "UMask=0022" in unit
    assert "NoNewPrivileges=true" in unit
    start = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    flags = re.findall(r"--[\w-]+", start)
    source = TELEMETRY_PULL.read_text()
    assert "SN120_V2_DIR/site/telemetry_pull.py" in start
    assert "--loop" in flags and "--interval-s" in flags and "--site-dir" in flags
    assert all(f'"{flag}"' in source for flag in flags)
    used_placeholders = set(re.findall(r"SN120_[A-Z0-9_]+", unit.split("[Unit]")[1]))
    doc_placeholders = set(re.findall(r"^#   (SN120_[A-Z0-9_]+)", unit, re.M))
    assert used_placeholders == doc_placeholders
