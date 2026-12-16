"""CPU unit tests for tsarena.pipeline.handoff (vLLM swap paths, weight reloader, AsyncCrownPublisher)."""

from __future__ import annotations

import http.server
import json
import socketserver
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    from safetensors.torch import save_file
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]
TSARENA_ROOT = ROOT / "tsarena"
if str(TSARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(TSARENA_ROOT))


class _FakeVllmServer:
    """In-process fake vLLM HTTP server recording /sleep, /wake_up, /collective_rpc, /v1/completions."""

    def __init__(self, *, support_sleep: bool = True):
        self.support_sleep = support_sleep
        self.events: list[tuple[str, Any]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):
                if self.path == "/health":
                    outer.events.append(("GET /health", None))
                    self.send_response(200)
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
                if self.path.startswith("/sleep"):
                    outer.events.append((f"POST {self.path}", body))
                    self.send_response(200 if outer.support_sleep else 404)
                    self.end_headers()
                    return
                if self.path.startswith("/wake_up"):
                    outer.events.append((f"POST {self.path}", body))
                    self.send_response(200)
                    self.end_headers()
                    return
                if self.path == "/collective_rpc":
                    outer.events.append(("POST /collective_rpc", body))
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"ok": True}).encode("utf-8"))
                    return
                if self.path == "/v1/completions":
                    outer.events.append(("POST /v1/completions", body))
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps({"choices": [{"text": "2"}]}).encode("utf-8"))
                    return
                self.send_response(404)
                self.end_headers()

        self._srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class TestPipelineHandoff(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch not installed")
    def test_tsarena_weight_reloader_streams_safetensors(self) -> None:
        from tsarena.pipeline.handoff import TsarenaWeightReloader

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "king_next"
            model_dir.mkdir()
            w1 = torch.randn(8, 8, dtype=torch.bfloat16)
            w2 = torch.randn(4, 8, dtype=torch.bfloat16)
            save_file({"layer0.weight": w1}, str(model_dir / "model-00001-of-00002.safetensors"))
            save_file({"layer1.weight": w2}, str(model_dir / "model-00002-of-00002.safetensors"))

            loaded: dict[str, torch.Tensor] = {}

            class FakeWorker(TsarenaWeightReloader):
                def __init__(self):
                    self.model_config = types.SimpleNamespace(model="/old/dir")
                    self.model_runner = types.SimpleNamespace(
                        model_config=types.SimpleNamespace(model="/old/dir"),
                        model=types.SimpleNamespace(
                            load_weights=lambda it: loaded.update({k: v.clone() for k, v in it})
                        ),
                    )

            worker = FakeWorker()
            res = worker.reload_weights_from_dir(str(model_dir))
            self.assertTrue(res["ok"])
            self.assertEqual(res["shards"], 2)
            self.assertEqual(res["tensors_loaded"], 2)
            self.assertEqual(worker.model_config.model, str(model_dir))
            self.assertTrue(torch.equal(loaded["layer0.weight"], w1))
            self.assertTrue(torch.equal(loaded["layer1.weight"], w2))

    def test_sleep_reload_order_and_while_sleeping_callback(self) -> None:
        from tsarena.pipeline.handoff import VllmServerHandle, swap_sleep_reload

        srv = _FakeVllmServer(support_sleep=True)
        try:
            handle = VllmServerHandle(port=srv.port, gpu=0, model_dir=Path("/base0"))
            merged_while_sleeping = []

            def _do_gpu_merge():
                srv.events.append(("WHILE_SLEEPING_MERGE", None))
                merged_while_sleeping.append(True)

            res = swap_sleep_reload(handle, Path("/base1"), while_sleeping=_do_gpu_merge, probe=True)
            self.assertTrue(res.ok)
            self.assertTrue(res.supported)
            self.assertTrue(res.lora_slots_preserved)
            self.assertEqual(merged_while_sleeping, [True])
            self.assertEqual(handle.model_dir, Path("/base1"))

            names = [e[0] for e in srv.events]
            self.assertEqual(
                names,
                [
                    "POST /sleep?level=2",
                    "WHILE_SLEEPING_MERGE",
                    "POST /wake_up?tags=weights",
                    "POST /collective_rpc",
                    "POST /wake_up?tags=kv_cache",
                    "POST /v1/completions",
                ],
            )
            rpc_body = srv.events[3][1]
            self.assertEqual(rpc_body["method"], "reload_weights_from_dir")
            self.assertEqual(rpc_body["args"], ["/base1"])
            for phase in ("sleep_s", "while_sleeping_s", "wake_weights_s", "load_weights_s", "wake_kv_s", "probe_s"):
                self.assertIn(phase, res.phases)
        finally:
            srv.close()

    def test_swap_king_auto_falls_back_to_warm_restart_when_sleep_unsupported(self) -> None:
        from tsarena.pipeline import handoff

        srv = _FakeVllmServer(support_sleep=False)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                handle = handoff.VllmServerHandle(port=srv.port, gpu=0, model_dir=root / "base0")
                seen_caches: list[Path] = []

                def fake_start(h, model_dir, cache_dir, **kw):
                    seen_caches.append(Path(cache_dir))
                    h.model_dir = Path(model_dir)
                    return 0.01

                with mock.patch.object(handoff, "start_vllm_server", side_effect=fake_start):
                    res = handoff.swap_king(
                        handle,
                        root / "base1",
                        method="auto",
                        cache_dir=root / "persist-cache",
                        work_dir=root / "work",
                        probe=True,
                    )
                self.assertTrue(res.ok)
                self.assertEqual(res.method, "warm_restart")
                self.assertEqual(seen_caches, [root / "persist-cache"])
        finally:
            srv.close()

    def test_build_vllm_swap_argv_and_env(self) -> None:
        from tsarena.pipeline.handoff import VllmServerHandle, build_vllm_swap_argv, build_vllm_swap_env

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            h = VllmServerHandle(port=8120, gpu=0, model_dir=Path("/m"))
            argv = build_vllm_swap_argv(h, Path("/m2"), enable_sleep_mode=True, worker_extension=True)
            self.assertIn("--enable-lora", argv)
            self.assertIn("--enable-sleep-mode", argv)
            self.assertIn("--worker-extension-cls", argv)
            self.assertIn("tsarena.pipeline.handoff.TsarenaWeightReloader", argv)

            env = build_vllm_swap_env(0, cache_dir, dev_mode=True, base_env={})
            self.assertEqual(env["VLLM_SERVER_DEV_MODE"], "1")
            self.assertEqual(env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"], "True")
            self.assertTrue(Path(env["VLLM_CACHE_ROOT"]).is_dir())
            self.assertTrue(Path(env["TORCHINDUCTOR_CACHE_DIR"]).is_dir())
            self.assertTrue(Path(env["TRITON_CACHE_DIR"]).is_dir())

    def test_async_crown_publisher_non_blocking_durable_and_retries(self) -> None:
        from tsarena.pipeline.handoff import AsyncCrownPublisher, CrownArtifact

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal_entries: list[str] = []
            attempts = {"n": 0}

            def slow_flaky_upload(art: CrownArtifact):
                attempts["n"] += 1
                time.sleep(0.15)
                if attempts["n"] == 1:
                    raise RuntimeError("transient R2 503")
                return {"uploaded_hash": art.base_hash}

            def append_journal(art: CrownArtifact, up_res: dict):
                journal_entries.append(f"{art.epoch_id}:{up_res['uploaded_hash']}")

            pub = AsyncCrownPublisher(
                root / "journal",
                upload_fn=slow_flaky_upload,
                journal_fn=append_journal,
                max_retries=3,
                retry_backoff_s=0.02,
            )
            try:
                art = CrownArtifact(
                    epoch_id="e042",
                    base_hash="a" * 64,
                    base_dir=root / "king_e042",
                    lora_dir=root / "lora_e042",
                    metadata={"winner": "seat3"},
                )
                t0 = time.perf_counter()
                ticket = pub.submit(art)
                submit_dt = time.perf_counter() - t0

                # Non-blocking: submit returns immediately while upload runs in background
                self.assertLess(submit_dt, 0.08)
                self.assertTrue(ticket.intent_path.is_file())
                self.assertEqual(len(pub.pending_intents()), 1)

                # Wait for background completion
                pub.wait(ticket, timeout=5.0)
                self.assertEqual(ticket.status, "done")
                self.assertEqual(ticket.attempts, 2)
                self.assertTrue(ticket.done_path.is_file())
                self.assertEqual(pub.pending_intents(), [])
                self.assertEqual(journal_entries, [f"e042:{'a' * 64}"])
            finally:
                pub.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
