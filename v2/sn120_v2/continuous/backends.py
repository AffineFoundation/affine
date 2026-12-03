"""Local vLLM-shaped HTTP fake using production request/reply/grader seams."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from random import Random

from ..canonical import sha256_hex
from ..envs.math_grader import grade_answer
from ..gpu.evaluator import chat_body, http_json, read_reply, server_argv, server_env
from ..gpu.merged import candidate_fold_settings, candidate_in_child
from ..gpu.plan import BoxConfig
from ..gpu.resident import Resident, resident_head
from ..gpu.trainer import LoraTrainer
from ..params import Params
from ..sampling import rollout_seed
from ..types import CAP, ERROR, FAIL, PASS


class FakeTrainer:
    def __init__(self, effects: dict[str, float] | None = None, train_s: float = 0.001):
        self.effects = effects or {}
        self.train_s = train_s

    def train(self, batch, gpu: int, head_version: str, work_dir: Path):
        time.sleep(self.train_s)
        return {"lora_hash": sha256_hex(batch.batch_id.encode()), "effect": self.effects.get(batch.batch_id, batch.effect)}

    def close(self):
        pass


class FakeGates:
    def check(self, batch, artifact, params, pool=None) -> dict:
        return {"ok": True, "reasons": [], "recite_share": 0.0}


class FakeServer:
    """A real local HTTP endpoint with per-task deterministic paired outcomes."""
    def __init__(self, model_id: str, effect: float, task_p: dict[str, float], gpu: int):
        self.model_id, self.effect, self.task_p, self.gpu = model_id, effect, task_p, gpu
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                task_id = body.get("task_id", "")
                p = min(1, max(0, outer.task_p.get(task_id, .68) + outer.effect))
                rng = Random(f"{body.get('seed', 0)}|{task_id}")
                ok = rng.random() < p
                # The real grader receives an exact boxed reference answer.
                text = "\\boxed{2}" if ok else "\\boxed{3}"
                payload = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                           "usage": {"completion_tokens": 10}}
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def score(self, task, seed: int, sample: int, params: Params, grader=None) -> dict:
        # Real chat request builder, HTTP client and reply parser. The caller
        # supplies a process grader for live use; the fake uses the main thread.
        body = chat_body(self.model_id, task.messages(), seed, params)
        body["task_id"] = task.task_id
        reply = http_json(f"http://127.0.0.1:{self.port}/v1/chat/completions", body, 10.0)
        text, capped = read_reply(reply)
        if grader is None:
            return task, text, capped
        grade = grader.grade_many([(task, text, capped)])[0]
        return {"code": grade.code, "pass": int(grade.code == PASS)}

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class FakeBackend:
    def __init__(self, effects=None, task_p=None, train_s=.001):
        self.effects = effects or {}
        self.task_p = task_p or {}
        self.trainer = FakeTrainer(self.effects, train_s)
        self.gates = FakeGates()
        self.servers: dict[int, FakeServer] = {}
        self.stopped = set()
        self.grade_pool = None
        self.grade_lock = threading.Lock()

    def merge_and_serve(self, batch, gpu: int, artifact: dict, head_version: str, work_dir: Path):
        self.stop(gpu)
        self.servers[gpu] = FakeServer(batch.batch_id, artifact.get("effect", batch.effect), self.task_p, gpu)
        return {"base_hash": sha256_hex((head_version + batch.batch_id).encode()), "port": self.servers[gpu].port}

    def serve_initial(self, gpu: int, model: str, work_dir: Path):
        self.stop(gpu)
        self.servers[gpu] = FakeServer(model, self.effects.get(model, 0), self.task_p, gpu)

    def score(self, gpu: int, task, seed: int, sample: int, params: Params, draw=None):
        return self.servers[gpu].score(task, seed, sample, params)

    def release(self, gpu: int):
        self.stop(gpu)

    def reload(self, gpu: int, model: str):
        self.serve_initial(gpu, model, self.work_dir)

    def stop(self, gpu: int):
        server = self.servers.pop(gpu, None)
        if server:
            server.stop()
        self.stopped.add(gpu)

    def grade_many(self, jobs):
        # Exact answers use the production grade implementation. This method is
        # deliberately main-thread-only, as required by the production grader.
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("fake grading must run on the main thread")
        return [grade_answer(task.answer, task.problem, text, capped) for task, text, capped in jobs]

    def close(self):
        for gpu in list(self.servers):
            self.stop(gpu)
        self.trainer.close()
