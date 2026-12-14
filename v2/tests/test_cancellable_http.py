"""Cancellation aborts live sockets without changing unrelated HTTP failures."""

from __future__ import annotations

import json
import select
import socket
import struct
import threading
import time
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from sn120_v2.gpu.evaluator import CancellableHttp, VllmEvaluator, _Cancelled


class _Server(ThreadingHTTPServer):
    request_queue_size = 1024
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.started = 0
        self.disconnects = []
        self.stream_started = threading.Event()

    def begin(self):
        with self.lock:
            self.started += 1

    def disconnected(self):
        with self.lock:
            self.disconnects.append(time.monotonic())

    def wait_started(self, count, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if self.started >= count:
                    return True
            time.sleep(0.01)
        return False


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.server.begin()
        mode = body.get("_mode", "ok")
        if mode == "reset":
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.connection.close()
            return
        if mode in ("hold", "slow-b", "stream"):
            if mode == "stream":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"x" * 131072)
                self.wfile.flush()
                self.server.stream_started.set()
            deadline = time.monotonic() + (2 if mode == "slow-b" else 10)
            while time.monotonic() < deadline:
                readable, _, _ = select.select([self.connection], [], [], 0.02)
                if readable and self.connection.recv(1, socket.MSG_PEEK) == b"":
                    self.server.disconnected()
                    return
            if mode == "stream":
                return
            if mode != "slow-b":
                return
        data = json.dumps({"ok": True, "model": body["model"]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    instance = _Server()
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    try:
        yield instance
    finally:
        instance.shutdown()
        instance.server_close()
        thread.join(timeout=3)


def _url(server):
    return f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"


def _body(model, mode="ok"):
    return {"model": model, "messages": [], "_mode": mode}


def _call(http, url, model, results, mode="ok"):
    try:
        results.append(http(url, _body(model, mode), 30))
    except BaseException as exc:
        results.append(exc)


def test_cancel_aborts_200_inflight_requests_and_server_sees_disconnects(server):
    http = CancellableHttp()
    results = []
    threads = [threading.Thread(target=_call, args=(http, _url(server), "cand", results, "hold"), daemon=True) for _ in range(200)]
    for thread in threads:
        thread.start()
    assert server.wait_started(200), server.started
    started = time.monotonic()
    http.cancel("cand")
    for thread in threads:
        thread.join(timeout=max(0, 3 - (time.monotonic() - started)))
    assert all(not thread.is_alive() for thread in threads)
    assert time.monotonic() - started < 3
    assert len(results) == 200
    assert all(isinstance(result, _Cancelled) for result in results)
    deadline = time.monotonic() + 3
    while len(server.disconnects) < 190 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(server.disconnects) >= 190


def test_cancel_does_not_disturb_another_model(server):
    http = CancellableHttp()
    results = []
    threads = [threading.Thread(target=_call, args=(http, _url(server), "a", results, "hold"), daemon=True)]
    threads[0].start()
    assert server.wait_started(1)
    threads.append(threading.Thread(target=_call, args=(http, _url(server), "b", results, "slow-b"), daemon=True))
    threads[1].start()
    assert server.wait_started(2)
    http.cancel("a")
    for thread in threads:
        thread.join(timeout=3)
    assert not any(thread.is_alive() for thread in threads)
    assert len(results) == 2
    cancelled = [result for result in results if isinstance(result, _Cancelled)]
    completed = [result for result in results if isinstance(result, dict)]
    assert len(cancelled) == 1
    assert completed == [{"ok": True, "model": "b"}]


def test_call_after_cancel_does_not_contact_server(server):
    http = CancellableHttp()
    http.cancel("cand")
    with pytest.raises(_Cancelled):
        http("http://127.0.0.1:1/v1/chat/completions", _body("cand"), 30)
    with pytest.raises(_Cancelled):
        http(_url(server), _body("cand"), 30)
    assert server.started == 0


def test_reset_clears_cancellation(server):
    http = CancellableHttp()
    http.cancel("cand")
    http.reset()
    assert http(_url(server), _body("cand"), 30) == {"ok": True, "model": "cand"}
    assert server.started == 1


def test_noncancelled_server_reset_surfaces_original_error(server):
    http = CancellableHttp()
    with pytest.raises((OSError, HTTPException)) as raised:
        http(_url(server), _body("cand", "reset"), 30)
    assert not isinstance(raised.value, _Cancelled)


def test_cancel_aborts_slow_body_after_response_headers(server):
    http = CancellableHttp()
    results = []
    thread = threading.Thread(target=_call, args=(http, _url(server), "cand", results, "stream"), daemon=True)
    thread.start()
    assert server.stream_started.wait(timeout=5)
    started = time.monotonic()
    http.cancel("cand")
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert time.monotonic() - started < 3
    assert len(results) == 1
    # Shutdown can wake a close-delimited response with EOF rather than a
    # socket error; either way, the caller is released immediately.
    assert isinstance(results[0], (_Cancelled, dict))
    deadline = time.monotonic() + 3
    while not server.disconnects and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.disconnects


def test_rollout_cancel_returns_immediately_without_retry_sleep_or_log(monkeypatch, capsys):
    http = CancellableHttp()
    http.cancel("cand")
    sleeps = []
    monkeypatch.setattr("sn120_v2.gpu.evaluator.time.sleep", sleeps.append)
    evaluator = SimpleNamespace(
        http=http,
        settings=SimpleNamespace(retries=3, rollout_timeout_s=30),
        pool=SimpleNamespace(task=lambda task: SimpleNamespace(messages=lambda: [])),
        _inflight={},
        _solo_lock=threading.RLock(),
        _rollout_failures={},
        capture=None,
    )
    request = SimpleNamespace(
        task_ids=("task",), round_seed="seed", params=SimpleNamespace(
            eval_time_budget_s=30, max_output_tokens=1, temperature=1.0,
            top_p=1.0, top_k=-1,
        ), deadline=0,
    )
    started = time.monotonic()
    assert VllmEvaluator._rollout(evaluator, request, "http://unused", ("cand", 0, 0), []) is None
    assert time.monotonic() - started < 1
    assert sleeps == []
    assert evaluator._rollout_failures == {}
    assert capsys.readouterr().err == ""


def test_rollout_generic_oserror_cancel_guard_is_quiet(monkeypatch, capsys):
    class UncooperativeHttp:
        _cancelled = {"cand"}

        def __call__(self, *args):
            raise OSError("socket closed")

    sleeps = []
    monkeypatch.setattr("sn120_v2.gpu.evaluator.time.sleep", sleeps.append)
    evaluator = SimpleNamespace(
        http=UncooperativeHttp(), settings=SimpleNamespace(retries=3, rollout_timeout_s=30),
        pool=SimpleNamespace(task=lambda task: SimpleNamespace(messages=lambda: [])),
        _inflight={}, _solo_lock=threading.RLock(), _rollout_failures={}, capture=None,
    )
    request = SimpleNamespace(
        task_ids=("task",), round_seed="seed", params=SimpleNamespace(
            eval_time_budget_s=30, max_output_tokens=1, temperature=1.0,
            top_p=1.0, top_k=-1,
        ), deadline=0,
    )
    assert VllmEvaluator._rollout(evaluator, request, "http://unused", ("cand", 0, 0), []) is None
    assert sleeps == []
    assert evaluator._rollout_failures == {}
    assert capsys.readouterr().err == ""
