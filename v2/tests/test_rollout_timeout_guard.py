"""AFF-145: a slow complete sample is not replaced by a short retry."""

from __future__ import annotations

import dataclasses
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from sn120_v2.errors import InfraError
from sn120_v2.gpu.evaluator import (
    HttpError,
    RolloutTimeout,
    ServeSettings,
    VllmEvaluator,
    _Deadline,
    rollout_timeout,
)
from sn120_v2.gpu.plan import BoxConfig
from sn120_v2.types import NULL_MODEL


class Pool:
    def task(self, task_id):
        return SimpleNamespace(messages=lambda: [{"role": "user", "content": task_id}])


def make_evaluator(tmp_path: Path, build, http, *, settings=ServeSettings()):
    evaluator = VllmEvaluator(
        object(), BoxConfig(tmp_path / "work", build.image), Pool(), object(),
        http=http, settings=settings,
    )
    evaluator.capture = None
    return evaluator


def request(build, **changes):
    params = build.params(n_gpus=1, **changes.pop("params", {}))
    return build.replace(build.ticket(n_entries=1, n_tasks=1, params=params), **changes)


def request_for_rollout(build, **changes):
    deadline = changes.pop("deadline", 0)
    ticket = request(build, **changes)
    from sn120_v2.types import EvalRequest
    return EvalRequest(ticket.round_id, ticket.head, (), ticket.draw.task_ids,
                       ticket.draw.round_seed, 0, ticket.params, deadline, 0)


def test_override_is_execution_only_and_contract_is_byte_identical(build, monkeypatch):
    ticket = request(build)
    before_json = json.dumps(ticket.params.to_dict(), sort_keys=True).encode()
    before_params = dataclasses.astuple(ticket.params)
    before_hash = ticket.params.params_hash
    before_contract = ticket.digest()

    for override in (None, "1", "7200", "14400"):
        if override is None:
            monkeypatch.delenv("SN120_ROLLOUT_TIMEOUT_S", raising=False)
        else:
            monkeypatch.setenv("SN120_ROLLOUT_TIMEOUT_S", override)
        assert rollout_timeout(ServeSettings(), ticket.params) >= ticket.params.eval_time_budget_s
        assert rollout_timeout(ServeSettings(rollout_timeout_s=123), ticket.params) == 3600
        assert ticket.params.params_hash == before_hash
        assert dataclasses.astuple(ticket.params) == before_params
        assert json.dumps(ticket.params.to_dict(), sort_keys=True).encode() == before_json
        assert ticket.digest() == before_contract


def test_http_gets_raised_timeout_with_env_floor_and_deadline_clamp(tmp_path, build, monkeypatch):
    timeouts = []

    def http(url, body, timeout_s):
        timeouts.append(timeout_s)
        return {"choices": [{"message": {"content": "complete reply"}, "finish_reason": "stop"}]}

    seam = make_evaluator(tmp_path, build, http)
    monkeypatch.delenv("SN120_ROLLOUT_TIMEOUT_S", raising=False)
    job = (NULL_MODEL, 0, 0)
    assert seam._rollout(request_for_rollout(build), "http://local", job, []) == ("complete reply", False)
    assert timeouts == [14400.0]

    monkeypatch.setenv("SN120_ROLLOUT_TIMEOUT_S", "7200")
    assert seam._rollout(request_for_rollout(build), "http://local", job, []) == ("complete reply", False)
    assert timeouts[-1] == 7200.0

    monkeypatch.setenv("SN120_ROLLOUT_TIMEOUT_S", "1")
    assert seam._rollout(request_for_rollout(build, params={"eval_time_budget_s": 5000}), "http://local", job, []) == ("complete reply", False)
    assert timeouts[-1] == 5000.0

    import time
    deadline = int(time.time()) + 30
    assert seam._rollout(request_for_rollout(build, deadline=deadline), "http://local", job, []) == ("complete reply", False)
    assert 0 < timeouts[-1] <= 30


def test_explicit_setting_wins_and_invalid_override_fails_closed(build, monkeypatch):
    params = request(build).params
    monkeypatch.setenv("SN120_ROLLOUT_TIMEOUT_S", "7200")
    assert rollout_timeout(ServeSettings(rollout_timeout_s=10000), params) == 10000
    for bad in ("0", "-1", "nan", "inf", "not-a-number"):
        monkeypatch.setenv("SN120_ROLLOUT_TIMEOUT_S", bad)
        with pytest.raises(InfraError):
            rollout_timeout(ServeSettings(), params)


@pytest.mark.parametrize("error", [TimeoutError("slow generation"), socket.timeout("slow generation")])
def test_timeout_is_immediate_infra_without_retry_or_scored_result(tmp_path, build, error):
    calls = []

    def http(url, body, timeout_s):
        calls.append((url, body, timeout_s))
        raise error

    seam = make_evaluator(tmp_path, build, http)
    written = []
    with pytest.raises(RolloutTimeout, match="without a complete sample") as caught:
        seam._rollout(request_for_rollout(build), "http://local", (NULL_MODEL, 0, 0), written)
    assert isinstance(caught.value, InfraError)
    assert len(calls) == 1
    assert written == []
    assert seam._rollout_failures[NULL_MODEL, 0, 0]["timeout"] == 1


def test_evaluate_thread_pool_does_not_score_a_timeout(tmp_path, build, monkeypatch):
    seam = make_evaluator(tmp_path, build, lambda *args: (_ for _ in ()).throw(TimeoutError()))
    monkeypatch.setattr(seam, "_prepare", lambda req: ([NULL_MODEL], 1, 1))
    seam._urls = ["http://local"]
    seam._servers = [SimpleNamespace(alive=lambda: True)]
    with pytest.raises(RolloutTimeout):
        seam.evaluate(request_for_rollout(build))


def test_stream_worker_propagates_timeout_as_infra(tmp_path, build, monkeypatch):
    seam = make_evaluator(tmp_path, build, lambda *args: (_ for _ in ()).throw(TimeoutError()))
    monkeypatch.setattr(seam, "_prepare", lambda req: ([NULL_MODEL], 1, 1))
    seam._urls = ["http://local"]
    seam._servers = [SimpleNamespace(alive=lambda: True)]
    with pytest.raises(InfraError, match="request worker failed") as caught:
        seam.stream(request_for_rollout(build), lambda *args: None)
    assert isinstance(caught.value.__cause__, RolloutTimeout)


def test_http_5xx_still_uses_the_existing_retries(tmp_path, build):
    calls = []

    def http(url, body, timeout_s):
        calls.append(url)
        if len(calls) == 1:
            raise HttpError(503)
        return {"choices": [{"message": {"content": "complete reply"}, "finish_reason": "stop"}]}

    seam = make_evaluator(tmp_path, build, http)
    assert seam._rollout(request_for_rollout(build), "http://local", (NULL_MODEL, 0, 0), []) == ("complete reply", False)
    assert len(calls) == 2
    assert seam._rollout_failures[NULL_MODEL, 0, 0]["http"] == 1


def test_deadline_still_wins_over_a_late_socket_timeout(tmp_path, build, monkeypatch):
    import time
    now = [time.time()]
    monkeypatch.setattr(time, "time", lambda: now[0])
    deadline = int(now[0]) + 30

    def http(url, body, timeout_s):
        now[0] = deadline + 1
        raise TimeoutError()

    seam = make_evaluator(tmp_path, build, http)
    req = dataclasses.replace(request_for_rollout(build), deadline=deadline)
    with pytest.raises(_Deadline):
        seam._rollout(req, "http://local", (NULL_MODEL, 0, 0), [])


def test_local_runner_does_not_retry_rollout_timeout(build):
    from sn120_v2.worker import LocalRunner

    class TimedOutEvaluator:
        calls = 0

        def close(self):
            pass

        def evaluate(self, req):
            self.calls += 1
            raise RolloutTimeout("incomplete sample")

    evaluator = TimedOutEvaluator()
    runner = LocalRunner(object(), evaluator, lambda: 1000, build.image)
    with pytest.raises(RolloutTimeout):
        runner._look(request_for_rollout(build))
    assert evaluator.calls == 1

    class TimedOutStream(TimedOutEvaluator):
        def stream(self, *args):
            self.calls += 1
            raise RolloutTimeout("incomplete sample")

    evaluator = TimedOutStream()
    runner = LocalRunner(object(), evaluator, lambda: 1000, build.image)
    ticket = request(build)
    trained = {0: build.artifact(ticket.head, ticket.entries[0], ticket.params)}
    with pytest.raises(RolloutTimeout):
        runner._evaluate(ticket, trained, 4000)
    assert evaluator.calls == 1


def test_stream_timeout_does_not_grade_another_completed_reply(tmp_path, build, monkeypatch):
    import threading

    started = threading.Event()
    release = threading.Event()

    def http(url, body, timeout_s):
        if body["messages"][-1]["content"] == "t001":
            started.set()
            release.wait(5)
            raise TimeoutError()
        assert started.wait(5)
        return {"choices": [{"message": {"content": "complete reply"}, "finish_reason": "stop"}]}

    seam = make_evaluator(tmp_path, build, http, settings=ServeSettings(clients_per_server=2))
    req = dataclasses.replace(request_for_rollout(build, params={"n_tasks": 2}), task_ids=("t000", "t001"))
    monkeypatch.setattr(seam, "_prepare", lambda request: ([NULL_MODEL], 1, 2))
    seam._urls = ["http://local"]
    seam._servers = [SimpleNamespace(alive=lambda: True)]

    def grade(tasks, jobs, replies, request):
        release.set()
        return {job: "P" for job in jobs}

    seam._grade = grade
    with pytest.raises(InfraError) as caught:
        seam.stream(req, lambda *args: None)
    assert isinstance(caught.value.__cause__, RolloutTimeout)


def test_effective_timeout_is_an_operator_execution_fact(tmp_path, build):
    def http(url, body, timeout_s):
        return {"choices": [{"message": {"content": "complete reply"}, "finish_reason": "stop"}]}

    seam = make_evaluator(tmp_path, build, http)
    seam._prepare = lambda req: ([NULL_MODEL], 1, 1)
    seam._urls = ["http://local"]
    seam._servers = [SimpleNamespace(alive=lambda: True)]
    seam._grade = lambda tasks, jobs, replies, req: {job: "P" for job in jobs}
    seam.evaluate(request_for_rollout(build))
    row = json.loads((tmp_path / "work" / "logs" / "phases.jsonl").read_text().splitlines()[-1])
    assert row["phase"] == "eval"
    assert row["rollout_timeout_s"] == 14400.0
    assert "rollout_timeout_s" not in request(build).params.to_dict()
