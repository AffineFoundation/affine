"""AFF-91: the one-hour training rule, the sandbox plan and the miner training bundle (CPU, backend none, fake clock)."""
from __future__ import annotations

import dataclasses
import io
import json
import os
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from sn120_v2.continuous import sandbox as sb
from sn120_v2.continuous import train1h
from sn120_v2.continuous.adapter import InvalidAdapter, base_linear_shapes, check_and_convert, complete_checkpoints
from sn120_v2.continuous.bundle import (BUNDLE_FORMAT, BundleRejected, check_bundle, data_prompts, excluded_task_ids,
                                        extract_bundle, is_bundle, recite_rows)
from sn120_v2.continuous.config import ContinuousConfig
from sn120_v2.continuous.train1h import MinerCodeTrainer, SandboxedRecipeTrainer, TimedTrainer, TrainFailed
from sn120_v2.errors import BatchRejected, ConfigError, InfraError
from sn120_v2.params import Params, Recipe

MODULES = ("q_proj", "v_proj")
SHAPES = {"model.layers.0.self_attn.q_proj": (16, 8), "model.layers.0.self_attn.v_proj": (16, 8),
          "model.layers.1.self_attn.q_proj": (16, 8), "model.layers.1.self_attn.v_proj": (16, 8)}
HOTKEY = "5MinerHotkey"


# ---------------------------------------------------------------- helpers

def cont(**changes) -> ContinuousConfig:
    base = dict(sandbox_backend="none", allow_unsandboxed_for_tests=True, train_wall_s=100, load_cap_s=20,
                kill_grace_s=1.0, train_log_max_bytes=4096, sandbox_cpus=2)
    return ContinuousConfig(**(base | changes))


@pytest.fixture
def model_dir(tmp_path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    tensors = {f"{name}.weight": np.zeros(shape, dtype=np.float32) for name, shape in SHAPES.items()}
    tensors["model.layers.0.mlp.gate_proj.weight"] = np.zeros((32, 8), dtype=np.float32)
    tensors["model.norm.weight"] = np.zeros((8,), dtype=np.float32)
    save_file(tensors, str(path / "model.safetensors"))
    return path


def adapter_tensors(rank=8, modules=MODULES, value=0.01, dtype=np.float32, shapes=SHAPES):
    out = {}
    for path, (o, i) in shapes.items():
        if path.rsplit(".", 1)[-1] in modules:
            out[f"base_model.model.{path}.lora_A.weight"] = np.full((rank, i), value, dtype=dtype)
            out[f"base_model.model.{path}.lora_B.weight"] = np.full((o, rank), value, dtype=dtype)
    return out


def write_ckpt(out: Path, n, *, complete=True, tmp=False, config=None, tensors=None, rank=8, modules=MODULES):
    path = out / "ckpt" / (f".tmp-{n}" if tmp else str(n))
    path.mkdir(parents=True, exist_ok=True)
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": 16, "lora_dropout": 0.0,
           "target_modules": list(modules)} | (config or {})
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    save_file(tensors if tensors is not None else adapter_tensors(rank, modules), str(path / "adapter_model.safetensors"))
    if complete:
        (path / "COMPLETE").write_bytes(b"")
    return path


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeHandle:
    """A sandbox that runs ``script(handle, elapsed)`` on every poll. ``exit_with`` ends it."""

    def __init__(self, plan, sink, clock, script, oom=0, setup_failed=False):
        self.plan, self.sink, self.clock, self.script = plan, sink, clock, script
        self.started = clock()
        self.code, self.signals = None, []
        self._oom, self._setup_failed = oom, setup_failed
        self.out = Path(plan.env["AFFINE_OUT"])
        self.run_dir = Path(plan.env["AFFINE_DEADLINE_FILE"]).parent

    def exit_with(self, code):
        self.code = code

    def poll(self):
        if self.code is None:
            self.script(self, self.clock() - self.started)
        return self.code

    def kill(self, grace_s):
        if self.code is None:
            self.signals.append("TERM")
            self.code = -15
        return self.code

    def finish(self):
        return self.sink.close()

    def oom_kills(self):
        return self._oom

    def setup_failed(self, code):
        return self._setup_failed


def make_timed(tmp_path, script, *, config=None, clock=None, probe=(True, {"gpu_class": "FAKE"}), events=None, handles=None,
               plan_backend=None, runtime_check=(True, {"docker_info_code": 0}), **handle_kw):
    clock = clock or Clock()
    events = events if events is not None else []
    handles = handles if handles is not None else []

    def launcher(plan, sink):
        if plan_backend is not None:
            plan = dataclasses.replace(plan, backend=plan_backend)
        handle = FakeHandle(plan, sink, clock, script, **handle_kw)
        handles.append(handle)
        return handle
    timed = TimedTrainer(config or cont(), tmp_path / "timed", emit=lambda kind, data: events.append((kind, data)),
                         probe=lambda gpu: probe, pins=lambda gpu: {"backend": "none", "torch": "x"}, launcher=launcher,
                         clock=clock, sleep=clock.sleep, poll_s=1.0, lib_dir=tmp_path / "lib",
                         runtime_check=lambda: runtime_check)
    return timed, clock, events, handles


def run_seat(timed, model_dir, tmp_path, *, seed=7, recipe=None, read_result=False):
    return timed.run(label=f"seat-{seed}", batch_id="b" * 64, gpu=3, seed=seed, model_dir=model_dir, argv=["-c", "pass"],
                     cwd="", prepare_in=lambda d: None, recipe=recipe or Recipe(), base_hash="h" * 64,
                     dest=tmp_path / f"dest-{seed}", read_result=read_result)


# ---------------------------------------------------------------- config / admission

def test_cap_override_replaces_only_the_token_step_cap():
    params = Params()
    assert params.max_train_token_steps > 0
    out, record = cont().admission_params(params)
    assert out.max_train_token_steps == 0
    assert dataclasses.replace(out, max_train_token_steps=params.max_train_token_steps) == params
    assert record["max_train_token_steps"] == {"live": params.max_train_token_steps, "continuous": 0}
    assert record["params_hash_live"] == params.params_hash != record["params_hash_continuous"] == out.params_hash
    assert cont(max_train_token_steps_override=5).admission_params(params)[0].max_train_token_steps == 5


def test_config_defaults_and_refusals():
    default = ContinuousConfig()
    assert (default.train_wall_s, default.load_cap_s, default.sandbox_backend) == (3600, 300, "jail")
    assert default.disk_check_s == 5.0 and default.max_infra_requeues == 2
    assert default.bundle_max_bytes == 512 * 1024 ** 2 and default.train_log_max_bytes == 64 * 1024 ** 2
    assert default.max_train_token_steps_override == 0 and default.miner_code_enabled
    with pytest.raises(ValueError):
        ContinuousConfig(sandbox_backend="none")
    with pytest.raises(ValueError):
        ContinuousConfig(sandbox_backend="docker", pinned_image="repo:latest")
    ContinuousConfig(sandbox_backend="docker", pinned_image="repo@sha256:" + "a" * 64)
    with pytest.raises(ValueError):
        dataclasses.replace(cont(), allow_unsandboxed_for_tests=False)  # replace re-runs __post_init__


def test_unsandboxed_trainer_refused_without_test_flag(tmp_path):
    config = SimpleNamespace(sandbox_backend="none", allow_unsandboxed_for_tests=False)
    with pytest.raises(InfraError):
        TimedTrainer(config, tmp_path)


# ---------------------------------------------------------------- the clock

def test_ready_starts_the_clock_and_writes_the_deadline(tmp_path, model_dir):
    seen = {}

    def script(h, elapsed):
        if elapsed >= 5 and not (h.out / "READY").exists():
            (h.out / "READY").write_text("x")
        if elapsed >= 30:
            seen["deadline"] = float((h.run_dir / "deadline").read_text())
            write_ckpt(h.out, 1)
            h.exit_with(0)
    timed, clock, events, _ = make_timed(tmp_path, script)
    start = clock()
    run = run_seat(timed, model_dir, tmp_path)
    assert run.outcome == "ok" and run.ckpt == 1
    assert run.report["clock_start"] == "ready"
    assert run.report["train_start"] == start + 6  # first poll that sees READY
    assert seen["deadline"] == pytest.approx(run.report["deadline"]) == pytest.approx(start + 6 + 100)
    phases = [data["phase"] for kind, data in events if kind == "train_phase"]
    assert phases == ["stage", "load", "train", "end"]
    assert all("at_unix" in data for _, data in events)
    assert (tmp_path / "timed" / "train-reports" / "seat-7.json").exists()
    assert not (tmp_path / "timed" / "seats" / "seat-7").exists()  # the seat is removed after the run


def test_load_cap_starts_the_clock_without_ready(tmp_path, model_dir):
    def script(h, elapsed):
        if elapsed >= 30:
            write_ckpt(h.out, 1)
            h.exit_with(0)
    timed, clock, _, _ = make_timed(tmp_path, script)
    start = clock()
    run = run_seat(timed, model_dir, tmp_path)
    assert run.report["clock_start"] == "load_cap"
    assert run.report["train_start"] == start + 20
    assert run.report["deadline"] == start + 100  # load time counts toward the hour


def test_timeout_scores_newest_complete_and_ignores_tmp_and_incomplete(tmp_path, model_dir):
    def script(h, elapsed):
        if elapsed == 0:
            (h.out / "READY").write_text("x")
            write_ckpt(h.out, 3)
            write_ckpt(h.out, 5)
            write_ckpt(h.out, 7, complete=False)
            write_ckpt(h.out, 9, tmp=True)
    timed, clock, _, handles = make_timed(tmp_path, script)
    run = run_seat(timed, model_dir, tmp_path)
    assert run.outcome == "timeout_scored" and run.ckpt == 5
    assert handles[0].signals == ["TERM"]
    assert run.report["train_s"] == pytest.approx(100)
    dest = tmp_path / "dest-7"
    assert sorted(p.name for p in dest.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    config = json.loads((dest / "adapter_config.json").read_text())
    assert config["r"] == 8 and config["target_modules"] == ["q_proj", "v_proj"] and config["base_model_name_or_path"] == "h" * 64


def test_timeout_falls_back_to_an_older_valid_checkpoint(tmp_path, model_dir):
    def script(h, elapsed):
        if elapsed == 0:
            (h.out / "READY").write_text("x")
            write_ckpt(h.out, 2)
            bad = adapter_tensors()
            next(iter(bad.values()))[0, 0] = np.nan
            write_ckpt(h.out, 4, tensors=bad)
    timed, _, _, _ = make_timed(tmp_path, script)
    run = run_seat(timed, model_dir, tmp_path)
    assert run.outcome == "timeout_scored" and run.ckpt == 2


def test_timeout_without_checkpoint_fails_the_seat(tmp_path, model_dir):
    timed, _, events, _ = make_timed(tmp_path, lambda h, e: None)
    run = run_seat(timed, model_dir, tmp_path)
    assert run.outcome == "timeout_no_adapter" and run.checked is None
    assert run.report["probe"] == {"gpu_class": "FAKE"}  # probed after a non-ok end
    assert events[-1][1]["outcome"] == "timeout_no_adapter"


def test_nonzero_exit_is_a_crash_even_with_a_checkpoint(tmp_path, model_dir):
    def script(h, elapsed):
        write_ckpt(h.out, 1)
        h.exit_with(1)
    timed, _, _, _ = make_timed(tmp_path, script)
    run = run_seat(timed, model_dir, tmp_path)
    assert (run.outcome, run.detail, run.ckpt) == ("crash", "exit 1", None)


@pytest.mark.parametrize("how", ["cgroup", "log"])
def test_oom_is_a_crash(tmp_path, model_dir, how):
    def script(h, elapsed):
        if how == "log":
            h.sink.write(b"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate\n")
        write_ckpt(h.out, 1)
        h.exit_with(-9 if how == "cgroup" else 1)
    timed, _, _, _ = make_timed(tmp_path, script, oom=1 if how == "cgroup" else 0)
    run = run_seat(timed, model_dir, tmp_path)
    assert (run.outcome, run.detail) == ("crash", "oom")


def test_failed_probe_after_a_miner_failure_is_infra(tmp_path, model_dir):
    timed, _, events, _ = make_timed(tmp_path, lambda h, e: h.exit_with(1), probe=(False, {"torch_code": 1}))
    with pytest.raises(InfraError):
        run_seat(timed, model_dir, tmp_path)
    assert events[-1][1]["outcome"] == "infra"
    report = json.loads((tmp_path / "timed" / "train-reports" / "seat-7.json").read_text())
    assert report["outcome"] == "infra"


def test_runtime_setup_failure_is_infra(tmp_path, model_dir):
    timed, _, _, _ = make_timed(tmp_path, lambda h, e: h.exit_with(121), setup_failed=True)
    with pytest.raises(InfraError):
        run_seat(timed, model_dir, tmp_path)


def test_docker_125_with_healthy_checks_is_a_miner_crash(tmp_path, model_dir):
    def script(h, elapsed):
        write_ckpt(h.out, 1)
        h.exit_with(125)
    timed, _, _, _ = make_timed(tmp_path, script, setup_failed=True, plan_backend="docker",
                                runtime_check=(True, {"docker_info_code": 0}))
    run = run_seat(timed, model_dir, tmp_path)
    assert (run.outcome, run.detail, run.ckpt) == ("crash", "exit 125", None)
    assert run.report["runtime_check"] == {"docker_info_code": 0}


def test_docker_125_with_failed_probe_is_infra(tmp_path, model_dir):
    timed, _, events, _ = make_timed(tmp_path, lambda h, e: h.exit_with(125), setup_failed=True, plan_backend="docker",
                                     probe=(False, {"torch_code": 1}), runtime_check=(True, {"docker_info_code": 0}))
    with pytest.raises(InfraError):
        run_seat(timed, model_dir, tmp_path)
    assert events[-1][1]["outcome"] == "infra"


def test_docker_125_with_failed_daemon_check_is_infra(tmp_path, model_dir):
    timed, _, events, _ = make_timed(tmp_path, lambda h, e: h.exit_with(126), setup_failed=True, plan_backend="docker",
                                     runtime_check=(False, {"docker_info_code": 1}))
    with pytest.raises(InfraError):
        run_seat(timed, model_dir, tmp_path)
    assert events[-1][1]["outcome"] == "infra"


def test_disk_limit_is_a_crash(tmp_path, model_dir):
    def script(h, elapsed):
        (h.out / "big").write_bytes(b"x" * 300_000)
    config = cont(sandbox_disk_bytes=100_000)
    timed, _, _, _ = make_timed(tmp_path, script, config=config)
    timed.disk_check_s = 1
    run = run_seat(timed, model_dir, tmp_path)
    assert (run.outcome, run.detail) == ("crash", "disk_limit")


def test_closed_trainer_refuses_and_kills(tmp_path, model_dir):
    timed, _, _, _ = make_timed(tmp_path, lambda h, e: None)
    timed.close()
    with pytest.raises(InfraError):
        run_seat(timed, model_dir, tmp_path)


# ---------------------------------------------------------------- adapter checks

def check(tmp_path, model_dir, **kw):
    path = write_ckpt(tmp_path / "out", 1, **kw)
    return check_and_convert(path, Recipe(), base_linear_shapes(model_dir), tmp_path / "conv", base_hash="h")


@pytest.mark.parametrize("kw, rule", [
    (dict(rank=4), "bounds"),
    (dict(rank=128), "bounds"),
    (dict(modules=("q_proj", "lm_head")), "bounds"),
    (dict(config={"lora_dropout": 0.1}), "dropout"),
    (dict(config={"use_dora": True}), "use_dora"),
    (dict(config={"peft_type": "IA3"}), "LORA"),
    (dict(config={"surprise": 1}), "keys"),
])
def test_invalid_adapter_configs(tmp_path, model_dir, kw, rule):
    with pytest.raises(InvalidAdapter, match=rule):
        check(tmp_path, model_dir, **kw)


def test_invalid_adapter_tensors(tmp_path, model_dir):
    wrong = adapter_tensors()
    key = next(k for k in wrong if k.endswith("lora_A.weight"))
    wrong[key] = np.zeros((8, 9), dtype=np.float32)
    with pytest.raises(InvalidAdapter, match="shape"):
        check(tmp_path, model_dir, tensors=wrong)
    nan = adapter_tensors()
    nan[key][0, 0] = np.inf
    with pytest.raises(InvalidAdapter, match="finite"):
        check(tmp_path / "b", model_dir, tensors=nan)
    missing = adapter_tensors()
    missing.pop(key)
    with pytest.raises(InvalidAdapter, match="names"):
        check(tmp_path / "c", model_dir, tensors=missing)
    with pytest.raises(InvalidAdapter, match="global_norm_cap"):
        check(tmp_path / "d", model_dir, tensors=adapter_tensors(value=1.0))
    ints = {k: v.astype(np.int32) for k, v in adapter_tensors().items()}
    with pytest.raises(InvalidAdapter, match="dtype"):
        check(tmp_path / "e", model_dir, tensors=ints)


def test_symlinked_checkpoint_files_are_refused(tmp_path, model_dir):
    path = write_ckpt(tmp_path / "out", 1)
    real = tmp_path / "elsewhere.json"
    real.write_text((path / "adapter_config.json").read_text())
    (path / "adapter_config.json").unlink()
    (path / "adapter_config.json").symlink_to(real)
    with pytest.raises(InvalidAdapter, match="regular"):
        check_and_convert(path, Recipe(), base_linear_shapes(model_dir), tmp_path / "conv")
    (tmp_path / "out" / "ckpt" / "8").symlink_to(path)
    assert [n for n, _ in complete_checkpoints(tmp_path / "out")] == [1]


def test_bf16_adapter_is_converted_to_fp32(tmp_path, model_dir):
    import torch
    from safetensors.torch import load_file
    from safetensors.torch import save_file as save_torch
    path = tmp_path / "out" / "ckpt" / "1"
    path.mkdir(parents=True)
    tensors = {k: torch.from_numpy(v).to(torch.bfloat16) for k, v in adapter_tensors().items()}
    save_torch(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["v_proj", "q_proj"]}))
    checked = check_and_convert(path, Recipe(), base_linear_shapes(model_dir), tmp_path / "conv")
    assert checked.source_dtype == "BF16" and checked.rank == 8 and checked.target_modules == ("q_proj", "v_proj")
    out = load_file(str(tmp_path / "conv" / "adapter_model.safetensors"))
    assert {t.dtype for t in out.values()} == {torch.float32}
    for name, value in tensors.items():
        assert torch.equal(out[name], value.float())


def test_exit_zero_without_complete_checkpoint_is_invalid(tmp_path, model_dir):
    def script(h, elapsed):
        write_ckpt(h.out, 1, complete=False)
        h.exit_with(0)
    timed, _, _, _ = make_timed(tmp_path, script)
    run = run_seat(timed, model_dir, tmp_path)
    assert run.outcome == "invalid_adapter"


def test_exit_zero_scores_only_the_newest_checkpoint(tmp_path, model_dir):
    def script(h, elapsed):
        write_ckpt(h.out, 1)
        write_ckpt(h.out, 2, rank=4)
        h.exit_with(0)
    timed, _, _, _ = make_timed(tmp_path, script)
    run = run_seat(timed, model_dir, tmp_path)
    assert run.outcome == "invalid_adapter" and "bounds" in run.detail


# ---------------------------------------------------------------- bundles

def make_tar(files: dict, *, gz=False, extra=None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz" if gz else "w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for info in extra or ():
            tar.addfile(info)
    return buf.getvalue()


def manifest(**changes) -> bytes:
    return json.dumps({"version": BUNDLE_FORMAT, "hotkey": HOTKEY, "entrypoint": ["train.py", "--x"], "data": ["data/rows.jsonl"]}
                      | changes).encode()


ROWS = b'{"prompt": "What is 2+2?", "output": "4"}\n{"question": "What is 3+1?", "answer": "4"}\n'


def test_bundle_check_and_extract(tmp_path):
    raw = make_tar({"train.json": manifest(), "train.py": b"print(1)\n", "data/rows.jsonl": ROWS}, gz=True)
    assert is_bundle(raw) and not is_bundle(b'{"version": "affine-batch-v1"}')
    bundle = check_bundle(raw, HOTKEY, 1 << 20)
    assert bundle.entrypoint == ("train.py", "--x") and bundle.data == ("data/rows.jsonl",)
    extract_bundle(raw, HOTKEY, tmp_path / "b", 1 << 20)
    assert (tmp_path / "b" / "train.py").read_bytes() == b"print(1)\n"
    assert oct((tmp_path / "b" / "train.py").stat().st_mode & 0o777) == "0o644"
    assert data_prompts(raw, bundle, 1 << 20) == ["What is 2+2?", "What is 3+1?"]
    assert recite_rows(raw, bundle, 1 << 20) == [("What is 2+2?", "4"), ("What is 3+1?", "4")]
    pool = SimpleNamespace(task_for_prompt=lambda p: SimpleNamespace(task_id="t-" + p[8]) if p.startswith("What is 2") else None)
    assert excluded_task_ids(data_prompts(raw, bundle, 1 << 20), pool) == frozenset({"t-2"})


def _info(name, kind, **kw):
    info = tarfile.TarInfo(name)
    info.type = kind
    for key, value in kw.items():
        setattr(info, key, value)
    return info


@pytest.mark.parametrize("files, extra, rule", [
    ({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS, "../evil": b"x"}, None, "path"),
    ({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS, "/abs": b"x"}, None, "path"),
    ({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS}, [_info("link", tarfile.SYMTYPE, linkname="/etc/passwd")], "link"),
    ({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS}, [_info("hard", tarfile.LNKTYPE, linkname="train.py")], "link"),
    ({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS}, [_info("dev", tarfile.CHRTYPE, devmajor=1, devminor=3)], "type"),
    ({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS}, [_info("fifo", tarfile.FIFOTYPE)], "type"),
    ({"train.json": manifest(hotkey="other"), "train.py": b"x", "data/rows.jsonl": ROWS}, None, "hotkey"),
    ({"train.json": manifest(version="v0"), "train.py": b"x", "data/rows.jsonl": ROWS}, None, "version"),
    ({"train.json": manifest(entrypoint=["missing.py"]), "data/rows.jsonl": ROWS}, None, "entrypoint"),
    ({"train.json": manifest(entrypoint=["-c", "x"]), "data/rows.jsonl": ROWS}, None, "entrypoint"),
    ({"train.json": manifest(data=["nope"]), "train.py": b"x"}, None, "data"),
    ({"train.py": b"x"}, None, "train_json"),
    ({"train.json": manifest(), "train.py": b"x" * 5000, "data/rows.jsonl": ROWS}, None, "size"),
])
def test_bundle_rejections(files, extra, rule):
    raw = make_tar(files, extra=extra)
    with pytest.raises(BundleRejected) as caught:
        check_bundle(raw, HOTKEY, 4096 if rule == "size" else 1 << 20)
    assert caught.value.rule == rule
    assert isinstance(caught.value, BatchRejected)


def test_bundle_compressed_size_cap():
    raw = make_tar({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS})
    with pytest.raises(BundleRejected, match="size"):
        check_bundle(raw, HOTKEY, len(raw) - 1)
    with pytest.raises(BundleRejected, match="tar"):
        check_bundle(b"\x1f\x8bnot gzip at all", HOTKEY, 1 << 20)


def test_extract_needs_an_empty_dir(tmp_path):
    raw = make_tar({"train.json": manifest(), "train.py": b"x", "data/rows.jsonl": ROWS})
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "x").write_text("x")
    with pytest.raises(ValueError):
        extract_bundle(raw, HOTKEY, tmp_path / "b", 1 << 20)


# ---------------------------------------------------------------- sandbox plan

def spec(tmp_path, backend, **changes) -> sb.Spec:
    dirs = {name: tmp_path / "state" / "seats" / "s" / name for name in ("in", "out", "run", "tmp", "root")}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "model").mkdir(exist_ok=True)
    (tmp_path / "state" / "lib").mkdir(exist_ok=True)
    base = dict(backend=backend, name="affine-seat-x", gpu=5, seed=11, argv=("-m", "pkg.train"), cwd="/in/bundle",
                model_dir=str(tmp_path / "model"), in_dir=str(dirs["in"]), out_dir=str(dirs["out"]), run_dir=str(dirs["run"]),
                tmp_dir=str(dirs["tmp"]), root_dir=str(dirs["root"]), lib_dir=str(tmp_path / "state" / "lib"),
                python="/usr/bin/python3", python_roots=(), cpus=16, mem_bytes=1 << 30, disk_bytes=1 << 31, pids=99,
                image="repo/img@sha256:" + "a" * 64, forbidden=(str(tmp_path / "state"),))
    return sb.Spec(**(base | changes))


def test_docker_plan_flags_and_env_by_name(tmp_path):
    plan = sb.plan(spec(tmp_path, "docker"))
    argv = list(plan.argv)
    for flag in ("--rm", "--read-only", "--init"):
        assert flag in argv
    pairs = {(argv[i], argv[i + 1]) for i in range(len(argv) - 1)}
    for pair in (("--network", "none"), ("--gpus", "device=5"), ("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges"),
                 ("--user", "65534:65534"), ("--pids-limit", "99"), ("--memory", str(1 << 30)), ("--memory-swap", str(1 << 30)),
                 ("--cpus", "16"), ("--ipc", "private")):
        assert pair in pairs
    assert f"{tmp_path / 'model'}:/model:ro" in argv and f"{tmp_path / 'state/seats/s/out'}:/out:rw" in argv
    assert f"{tmp_path / 'state/seats/s/in'}:/in:ro" in argv
    names = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
    assert sorted(names) == sorted(plan.env) and all("=" not in name for name in names)  # values never on argv
    assert set(plan.env) <= set(sb.ENV_ALLOWLIST)
    assert plan.env["CUDA_VISIBLE_DEVICES"] == "0" and plan.env["AFFINE_SEED"] == "11" and plan.env["AFFINE_OUT"] == "/out"
    assert argv[-5:] == ["repo/img@sha256:" + "a" * 64, "/usr/bin/python3", "-s", "-m", "pkg.train"]
    assert not any("docker.sock" in a for a in argv)
    assert not any("unconfined" in a for a in argv)  # default docker seccomp stays on
    with pytest.raises(ConfigError):
        sb.plan(spec(tmp_path, "docker", image="repo/img:latest"))


def test_jail_plan_mounts_devices_and_limits(tmp_path):
    plan = sb.plan(spec(tmp_path, "jail", python_roots=(sys.prefix,)))
    targets = {m.target: m for m in plan.mounts}
    assert targets["/model"].read_only and targets["/in"].read_only and targets["/run/affine"].read_only
    assert not targets["/out"].read_only and targets["/tmp"].kind == "tmpfs"
    assert targets["/proc"].kind == "proc" and targets["/dev"].kind == "dev"
    assert all(m.read_only for m in plan.mounts if m.kind == "bind" and m.target != "/out")
    assert not any(m.source in ("/", "/home", "/root", "/etc") for m in plan.mounts)
    assert plan.devices[:4] == ("/dev/nvidia5", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")
    assert not any(d.startswith("/dev/nvidia") and d[11:].isdigit() and d != "/dev/nvidia5" for d in plan.devices)
    assert plan.network == "none" and plan.uid == 65534 and plan.cgroup.endswith("/affine-seat-x")
    assert plan.limits["swap_bytes"] == 0 and plan.limits["pids"] == 99
    assert plan.exec_argv == ("/usr/bin/python3", "-s", "-m", "pkg.train") and plan.argv[-1] == "sn120_v2.continuous.jail"
    assert json.loads(plan.to_json())["root"] == str(tmp_path / "state/seats/s/root")


def test_forbidden_mount_sources(tmp_path):
    with pytest.raises(ConfigError, match="forbidden"):
        sb.plan(spec(tmp_path, "jail", python_roots=(str(tmp_path / "state" / "venv"),)))
    secret = tmp_path / ".ssh" / "model"
    secret.mkdir(parents=True)
    with pytest.raises(ConfigError, match="forbidden"):
        sb.plan(spec(tmp_path, "docker", model_dir=str(secret)))
    with pytest.raises(ConfigError, match="exposes"):
        sb.plan(spec(tmp_path, "jail", python_roots=("/home",)))
    with pytest.raises(ConfigError):
        sb.plan(spec(tmp_path, "bogus"))


def test_none_plan_is_host_paths(tmp_path):
    plan = sb.plan(spec(tmp_path, "none"))
    assert plan.network == "host" and plan.mounts == ()
    assert plan.env["CUDA_VISIBLE_DEVICES"] == "5" and plan.env["AFFINE_IN"].endswith("seats/s/in")


def test_pins_mismatch_is_infra():
    params = SimpleNamespace(recipe=SimpleNamespace(image_digests=("img-1",), code_digest="code-1"))
    smi = lambda argv, timeout, env=None: subprocess.CompletedProcess(argv, 0, "550.1\n", "")  # noqa: E731
    jail = ContinuousConfig()
    pins = verify = sb.verify_pins(jail, params, gpu=0, image_digest="x", run=smi, installed=lambda: "img-1",
                                   code=lambda: "code-1", torch_version=lambda: "2.9")
    assert verify == {"backend": "jail", "install_digest": "img-1", "code_digest": "code-1", "torch": "2.9", "cuda_driver": "550.1"}
    assert pins["cuda_driver"] == "550.1"
    for kw in (dict(installed=lambda: "img-2"), dict(code=lambda: "code-2")):
        args = dict(installed=lambda: "img-1", code=lambda: "code-1", torch_version=lambda: "2.9") | kw
        with pytest.raises(InfraError):
            sb.verify_pins(jail, params, gpu=0, image_digest="x", run=smi, **args)
    for config in (ContinuousConfig(pinned_torch="2.8"), ContinuousConfig(pinned_cuda_driver="560.0")):
        with pytest.raises(InfraError):
            sb.verify_pins(config, params, gpu=0, image_digest="x", run=smi, installed=lambda: "img-1",
                           code=lambda: "code-1", torch_version=lambda: "2.9")
    docker = ContinuousConfig(sandbox_backend="docker", pinned_image="repo@sha256:" + "a" * 64)
    other = lambda argv, timeout, env=None: subprocess.CompletedProcess(argv, 0, json.dumps(["repo@sha256:" + "b" * 64]), "")  # noqa: E731
    with pytest.raises(InfraError):
        sb.verify_pins(docker, params, gpu=0, image_digest="x", run=other)
    same = lambda argv, timeout, env=None: subprocess.CompletedProcess(argv, 0, json.dumps(["repo@sha256:" + "a" * 64]) if "image" in argv else "550.1", "")  # noqa: E731
    assert sb.verify_pins(docker, params, gpu=0, image_digest="x", run=same)["image"] == docker.pinned_image


def test_gpu_probe_facts():
    def run(argv, timeout, env=None):
        if argv[0] == "nvidia-smi":
            return subprocess.CompletedProcess(argv, 0, "0, H200, 550.1, 1 MiB\n", "")
        assert env == {"PATH": "/usr/local/bin:/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "2", "HOME": "/tmp"}
        return subprocess.CompletedProcess(argv, 0, "NVIDIA H200\n", "")
    ok, facts = sb.gpu_probe(2, run=run)
    assert ok and facts["gpu_class"] == "NVIDIA H200"
    bad = lambda argv, timeout, env=None: subprocess.CompletedProcess(argv, 9, "", "")  # noqa: E731
    assert sb.gpu_probe(2, run=bad)[0] is False


def test_log_sink_keeps_head_and_tail(tmp_path):
    sink = sb.LogSink(tmp_path / "l.log", 20)
    for i in range(10):
        sink.write(bytes([65 + i]) * 10)
    facts = sink.close()
    data = (tmp_path / "l.log").read_bytes()
    assert data.startswith(b"A" * 10) and data.endswith(b"J" * 10) and b"80 bytes truncated" in data
    assert facts == {"log_bytes": 100, "log_truncated": True}


def test_seed_is_logged_and_passed(tmp_path, model_dir):
    plans = []

    def script(h, elapsed):
        plans.append((h.plan.env["AFFINE_SEED"], json.loads((Path(h.plan.env["AFFINE_IN"]) / "seed.json").read_text())))
        write_ckpt(h.out, 1)
        h.exit_with(0)
    timed, _, events, _ = make_timed(tmp_path, script)
    run_seat(timed, model_dir, tmp_path, seed=4242)
    assert plans[0] == ("4242", {"seed": 4242})
    stage = next(data for kind, data in events if data["phase"] == "stage")
    end = next(data for kind, data in events if data["phase"] == "end")
    assert stage["seed"] == end["seed"] == 4242 and end["pins"] == {"backend": "none", "torch": "x"}


# ---------------------------------------------------------------- real subprocesses (backend none)

def real_timed(tmp_path, **changes):
    events = []
    timed = TimedTrainer(cont(**changes), tmp_path / "timed", emit=lambda k, d: events.append((k, d)),
                         probe=lambda gpu: (True, {"gpu_class": "CPU"}), pins=lambda gpu: {"backend": "none"}, poll_s=0.05)
    return timed, events


def test_no_validator_env_reaches_the_child(tmp_path, model_dir, monkeypatch):
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "dummy-not-a-secret")
    monkeypatch.setenv("BT_WALLET_PASSWORD", "dummy-not-a-secret")
    timed, _ = real_timed(tmp_path)
    code = "import os, json; print('KEYS=' + json.dumps(sorted(os.environ))); print('VALS=' + str('dummy-not-a-secret' in str(os.environ)))"
    run = timed.run(label="env", batch_id="b", gpu=0, seed=1, model_dir=model_dir, argv=["-c", code], cwd="",
                    prepare_in=lambda d: None, recipe=Recipe(), base_hash="h", dest=tmp_path / "d")
    assert run.outcome == "invalid_adapter"  # exit 0 without a checkpoint
    log = (tmp_path / "timed" / "train-logs" / "env.log").read_text()
    keys = set(json.loads(log.split("KEYS=")[1].splitlines()[0]))
    assert keys - {"LC_CTYPE"} <= set(sb.ENV_ALLOWLIST)  # python itself may add LC_CTYPE (PEP 538)
    assert "R2_SECRET_ACCESS_KEY" not in keys and "VALS=False" in log and "dummy-not-a-secret" not in log


def test_real_process_timeout_is_killed_and_scored(tmp_path, model_dir):
    timed, events = real_timed(tmp_path, train_wall_s=1, load_cap_s=0, kill_grace_s=0.5)
    script = textwrap.dedent(f"""
        import json, os, time
        from pathlib import Path
        import numpy as np
        from safetensors.numpy import save_file
        out = Path(os.environ["AFFINE_OUT"])
        tmp = out / "ckpt" / ".tmp-1"
        tmp.mkdir(parents=True)
        tensors = {{}}
        for path in {sorted(SHAPES)!r}:
            if path.endswith(("q_proj", "v_proj")):
                tensors[f"base_model.model.{{path}}.lora_A.weight"] = np.full((8, 8), 0.01, dtype=np.float32)
                tensors[f"base_model.model.{{path}}.lora_B.weight"] = np.full((16, 8), 0.01, dtype=np.float32)
        save_file(tensors, str(tmp / "adapter_model.safetensors"))
        (tmp / "adapter_config.json").write_text(json.dumps({{"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]}}))
        (tmp / "COMPLETE").write_bytes(b"")
        os.rename(tmp, out / "ckpt" / "1")
        print("deadline file", Path(os.environ["AFFINE_DEADLINE_FILE"]).exists(), flush=True)
        time.sleep(600)
    """)
    (tmp_path / "s.py").write_text(script)
    run = timed.run(label="slow", batch_id="b", gpu=0, seed=1, model_dir=model_dir, argv=[str(tmp_path / "s.py")], cwd="",
                    prepare_in=lambda d: None, recipe=Recipe(), base_hash="h", dest=tmp_path / "d")
    assert run.outcome == "timeout_scored" and run.ckpt == 1 and run.exit_code is not None and run.exit_code < 0
    assert run.report["clock_start"] == "load_cap" and run.report["train_s"] <= 1.0 + 1e-6


# ---------------------------------------------------------------- the two paths

def recipe_request(recipe, seed=7, train=None):
    batch = SimpleNamespace(train=train or {}, batch_sha256="a" * 64, hotkey=HOTKEY, uri="unused", format="affine-batch-v1")
    return SimpleNamespace(params=SimpleNamespace(recipe=recipe), entry=SimpleNamespace(batch=batch, queue_pos=0), seed=seed,
                           gpu_ids=[0], round_id="r1", out_prefix="local/loras/x")


def box(tmp_path):
    from sn120_v2.gpu.plan import BoxConfig
    return BoxConfig(tmp_path / "work", "sha256:" + "0" * 64)


def test_recipe_timeout_writes_a_report_without_loss(tmp_path, model_dir):
    from sn120_v2.store import LocalStore

    def script(h, elapsed):
        if elapsed == 0:
            (h.out / "READY").write_text("x")
            write_ckpt(h.out, 2)
    timed, _, _, _ = make_timed(tmp_path, script)
    trainer = SandboxedRecipeTrainer(LocalStore(tmp_path / "store"), box(tmp_path), lambda *a: None, timed)
    job_dir = tmp_path / "job"
    (job_dir / "lora").mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps({"base_dir": str(model_dir), "base_hash": "h" * 64, "rows": []}))
    report = trainer._run(job_dir, recipe_request(Recipe()))
    assert report["status"] == "ok" and report["outcome"] == "timeout_scored" and report["loss"] == 0.0
    assert report["train_steps"] == 2 and report["tokens"] == 0
    written = json.loads((job_dir / "lora" / "train_report.json").read_text())
    assert written["loss_unknown"] is True and written["checkpoint"] == 2 and written["seed"] == 7
    assert sorted(p.name for p in (job_dir / "lora").iterdir()) == ["adapter_config.json", "adapter_model.safetensors", "train_report.json"]
    assert not (job_dir / "job.json").exists()  # the rows live only in the seat input


def test_recipe_failures_map_to_verdicts(tmp_path, model_dir):
    from sn120_v2.store import LocalStore
    for code, status, error in ((3, "rejected", BatchRejected), (4, "infra", InfraError), (1, "", TrainFailed)):
        def script(h, elapsed, code=code, status=status):
            if status:
                (h.out / "result.json").write_text(json.dumps({"status": status, "reason": "r"}))
            h.exit_with(code)
        timed, _, _, _ = make_timed(tmp_path / str(code), script)
        trainer = SandboxedRecipeTrainer(LocalStore(tmp_path / "store"), box(tmp_path), lambda *a: None, timed)
        job_dir = tmp_path / f"job{code}"
        (job_dir / "lora").mkdir(parents=True)
        (job_dir / "job.json").write_text(json.dumps({"base_dir": str(model_dir), "base_hash": "h" * 64, "rows": []}))
        with pytest.raises(error) as caught:
            trainer._run(job_dir, recipe_request(Recipe()))
        if error is TrainFailed:
            assert caught.value.outcome == "crash"
        if error is BatchRejected:
            assert not isinstance(caught.value, TrainFailed)


MINER_SCRIPT = textwrap.dedent("""
    import json, os, sys
    from pathlib import Path
    import numpy as np
    from safetensors.numpy import save_file
    out = Path(os.environ["AFFINE_OUT"])
    model = Path(os.environ["AFFINE_MODEL"])
    assert (model / "model.safetensors").exists()
    seed = json.loads((Path(os.environ["AFFINE_IN"]) / "seed.json").read_text())["seed"]
    assert seed == int(os.environ["AFFINE_SEED"])
    rows = (Path.cwd() / "data" / "rows.jsonl").read_text()
    (out / "READY").write_text("1")
    shapes = json.loads(sys.argv[1])
    for n in (1, 2):
        tmp = out / "ckpt" / f".tmp-{n}"
        tmp.mkdir(parents=True)
        tensors = {}
        for path, (o, i) in shapes.items():
            tensors[f"base_model.model.{path}.lora_A.weight"] = np.full((8, i), 0.01 * n, dtype=np.float32)
            tensors[f"base_model.model.{path}.lora_B.weight"] = np.full((o, 8), 0.01, dtype=np.float32)
        save_file(tensors, str(tmp / "adapter_model.safetensors"))
        (tmp / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]}))
        (tmp / "COMPLETE").write_bytes(b"")
        os.rename(tmp, out / "ckpt" / str(n))
""")


def test_miner_code_end_to_end(tmp_path, model_dir, monkeypatch):
    from sn120_v2.gpu import plan as gpu_plan
    from sn120_v2.store import LocalStore
    monkeypatch.setattr(gpu_plan, "check_pins", lambda image, params: None)
    monkeypatch.setattr(train1h, "resident_head", lambda resident, head: model_dir)
    shapes = {k: list(v) for k, v in SHAPES.items()}
    raw = make_tar({"train.json": manifest(entrypoint=["train.py", json.dumps(shapes)]), "train.py": MINER_SCRIPT.encode(),
                    "data/rows.jsonl": ROWS})
    timed, events = real_timed(tmp_path)
    store = LocalStore(tmp_path / "store")
    trainer = MinerCodeTrainer(store, box(tmp_path), cont(), timed)
    request = recipe_request(Recipe(), seed=99)
    request.head = SimpleNamespace(base_hash="h" * 64, version_id="head-1")
    request.entry.batch.batch_sha256 = check_bundle(raw, HOTKEY, 1 << 20).sha256
    artifact = trainer.train(request, raw)
    assert artifact.rank == 8 and artifact.target_modules == ("q_proj", "v_proj") and artifact.report.steps == 2
    assert artifact.report.seed == 99 and artifact.report.gpu_class == "unknown"
    assert sorted(artifact.files) == ["adapter_config.json", "adapter_model.safetensors", "train_report.json"]
    report = json.loads(store.get(f"{artifact.prefix}/train_report.json"))
    assert report["format"] == BUNDLE_FORMAT and report["checkpoint"] == 2 and report["outcome"] == "ok"
    assert trainer.last_run.report["clock_start"] == "ready"
    assert [d["phase"] for k, d in events] == ["stage", "load", "train", "end"]


def test_miner_code_bad_bundle_is_rejected_before_running(tmp_path, model_dir, monkeypatch):
    from sn120_v2.gpu import plan as gpu_plan
    from sn120_v2.store import LocalStore
    monkeypatch.setattr(gpu_plan, "check_pins", lambda image, params: None)
    monkeypatch.setattr(train1h, "resident_head", lambda resident, head: model_dir)
    raw = make_tar({"train.json": manifest(hotkey="someone-else"), "train.py": b"x", "data/rows.jsonl": ROWS})
    timed, events = real_timed(tmp_path)
    trainer = MinerCodeTrainer(LocalStore(tmp_path / "store"), box(tmp_path), cont(), timed)
    request = recipe_request(Recipe())
    request.head = SimpleNamespace(base_hash="h" * 64, version_id="head-1")
    with pytest.raises(BundleRejected):
        trainer.train(request, raw)
    assert events == []


# ---------------------------------------------------------------- recipe end to end on a tiny model (CPU)

def test_recipe_entry_end_to_end_on_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    sys.modules.setdefault("fla", None)  # the plain torch path, as tests/test_gpu_torch.py
    import string

    from sn120_v2.store import LocalStore
    head = tmp_path / "head"
    text = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2, head_dim=16)
    text.update(linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=256, eos_token_id=2, dtype="bfloat16")
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    config = transformers.Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63)
    torch.manual_seed(0)
    transformers.Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(head)
    words = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "Ġ", "Ċ", *string.ascii_lowercase]
    special = [dict(id=i, content=words[i], single_word=False, lstrip=False, rstrip=False, normalized=False, special=True) for i in range(3)]
    model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="", end_of_word_suffix="", fuse_unk=False, byte_fallback=False, vocab={w: i for i, w in enumerate(words)}, merges=[])
    byte_level = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True)
    (head / "tokenizer.json").write_text(json.dumps(dict(version="1.0", truncation=None, padding=None, added_tokens=special, normalizer=None,
                                                         pre_tokenizer=byte_level, post_processor=None, decoder=byte_level, model=model)))
    (head / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>"}))
    (head / "chat_template.jinja").write_text("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")

    rows = [{"prompt": "ab c", "output": "abc", "reward": 1.0, "advantage": 0.5},
            {"prompt": "ab c", "output": "ba", "reward": 0.0, "advantage": -0.5},
            {"prompt": "x", "output": "ccdd", "reward": 1.0, "advantage": 1.0}]
    recipe = Recipe(steps=2, lora_lr=1e-4)
    job_dir = tmp_path / "job"
    (job_dir / "lora").mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps({"base_dir": str(head), "base_hash": "b" * 64, "dtype": "float32",
                                                  "recipe": recipe.to_dict(), "seed": 7, "rows": rows}))
    timed, events = real_timed(tmp_path, recipe_ckpt_min_interval_s=0, train_wall_s=900, load_cap_s=600)
    trainer = SandboxedRecipeTrainer(LocalStore(tmp_path / "store"), box(tmp_path), lambda *a: None, timed,
                                     entry_args=("--devices", "cpu"))
    report = trainer._run(job_dir, recipe_request(recipe))
    run = trainer.last_run
    log = Path(run.report["log"]).read_text(errors="replace")
    assert run.outcome == "ok", log[-2000:]
    assert run.report["clock_start"] == "ready"
    assert run.result["status"] == "ok" and run.result["updates_seen"] >= 2  # the post-step hook saw every update
    assert run.ckpt == run.result["final_ckpt"] == run.result["updates_seen"] + 1
    assert report["step_norm"] == pytest.approx(run.result["step_norm"], rel=1e-5)
    assert report["loss"] == run.result["loss"] and report["tokens"] == run.result["tokens"] > 0
    prod_report = json.loads((job_dir / "lora" / "train_report.json").read_text())
    assert prod_report["optimizer"].startswith("adam") and len(prod_report["losses"]) == 2
    config = json.loads((job_dir / "lora" / "adapter_config.json").read_text())
    assert (config["r"], config["lora_alpha"]) == (16, 32.0)
    assert trainer._check(report, recipe) is report  # production's own report check accepts it


# ---------------------------------------------------------------- own-prompt exclusion and exact replay

def test_own_prompt_exclusion_voids_draws_and_replays_exactly(tmp_path):
    from test_continuous import Source, config as engine_config

    from sn120_v2.continuous.backends import FakeBackend
    from sn120_v2.continuous.controller import Controller, replay
    from sn120_v2.continuous.engine import Batch
    from sn120_v2.continuous.logs import read_draws
    from sn120_v2.journal import read_journal

    effects = {"b0": 0.0, "b1": 0.0, "b2": 0.0}
    backend = FakeBackend(effects, train_s=.0001)
    state = tmp_path / "state"
    own = frozenset(f"task-{i}" for i in range(10))
    batches = [Batch(f"b{i}", f"hk{i}", i, i, f"lora{i}", effect=effects[f"b{i}"]) for i in range(3)]
    batches[1] = dataclasses.replace(batches[1], excluded_tasks=own)
    batches = [dataclasses.replace(b, frozen=SimpleNamespace(uri="unused")) for b in batches]
    controller = Controller(state, engine_config(task_cap=64), list(range(4)), backend, Source(), params=None)
    controller.params = controller.engine.params = type(controller.params)(n_tasks=1, min_scored_tasks=2, anchor_n=0)
    controller.engine.guard_policy.params = controller.params
    controller.queue(batches)
    controller.run(max_draws=200)
    rows = read_draws(state / "draws")
    excluded = [row for row in rows if row.get("excluded")]
    assert excluded and all(row["model"] == "b1" and row["task_id"] in own for row in excluded)
    assert not any(row.get("excluded") for row in rows if row["model"] != "b1")
    journal = read_journal(state / "journal.jsonl")
    serving = {r.data["batch_id"]: r.data for r in journal if r.kind == "seat_serving"}
    assert serving["b1"]["excluded_tasks"] == 10 and serving["b0"]["excluded_tasks"] == 0
    assert all("task-" not in json.dumps(r.data.get("excluded_tasks", 0)) for r in journal)  # counts only
    removed = [r.data for r in journal if r.kind == "seat_removed" and r.data["batch_id"] == "b1"]
    if removed:
        assert removed[0].get("excluded_draws", 0) > 0
    assert replay(state)["ok"]


# ---------------------------------------------------------------- jail smoke

def _jail_supported() -> bool:
    if sys.platform != "linux" or os.geteuid() != 0:
        return False
    return Path("/sys/fs/cgroup/cgroup.controllers").exists()


@pytest.mark.skipif(not _jail_supported(), reason="the jail backend needs root and cgroup v2 (the bb test server runs unprivileged)")
def test_jail_smoke(tmp_path, model_dir):
    config = ContinuousConfig(train_wall_s=30, load_cap_s=5, kill_grace_s=1, sandbox_mem_bytes=2 << 30,
                              sandbox_disk_bytes=1 << 30, sandbox_cpus=1)
    timed = TimedTrainer(config, tmp_path / "timed", probe=lambda gpu: (True, {}), pins=lambda gpu: {}, poll_s=0.1,
                         cgroup_parent=f"/sys/fs/cgroup/affine-test-{os.getpid()}")
    code = ("import os, socket; "
            "assert os.getuid() == 65534; "
            "assert not os.path.exists('/home') and not os.path.exists('/root/.ssh'); "
            "assert sorted(n for _, n in socket.if_nameindex()) == ['lo']; "
            "open(os.environ['AFFINE_OUT'] + '/READY', 'w').write('1')")
    run = timed.run(label="jail", batch_id="b", gpu=0, seed=1, model_dir=model_dir, argv=["-c", code], cwd="",
                    prepare_in=lambda d: None, recipe=Recipe(), base_hash="h", dest=tmp_path / "d")
    log = Path(run.report["log"]).read_text(errors="replace")
    assert run.outcome == "invalid_adapter" and run.exit_code == 0, log  # exit 0, no checkpoint

# ---------------------------------------------------------------- AFF-91 follow-up: load counts, re-queue limit, seccomp, disk interval


def test_late_ready_counts_load_toward_the_hour(tmp_path, model_dir):
    def script(h, elapsed):
        if elapsed >= 40:
            (h.out / "READY").write_text("x")
            write_ckpt(h.out, 1)
            h.exit_with(0)
    timed, clock, _, _ = make_timed(tmp_path, script)
    start = clock()
    run = run_seat(timed, model_dir, tmp_path)
    assert run.report["clock_start"] == "load_cap"
    assert run.report["train_start"] == start + 20
    assert run.report["deadline"] == start + 100
    assert run.outcome == "ok"


def test_on_time_ready_does_not_count_load(tmp_path, model_dir):
    # READY inside the load cap: the hour starts at READY, not at sandbox start.
    def script(h, elapsed):
        if elapsed >= 5 and not (h.out / "READY").exists():
            (h.out / "READY").write_text("x")
        if elapsed >= 20:
            write_ckpt(h.out, 1)
            h.exit_with(0)
    timed, clock, _, _ = make_timed(tmp_path, script)
    start = clock()
    run = run_seat(timed, model_dir, tmp_path)
    assert run.report["clock_start"] == "ready"
    assert run.report["deadline"] == pytest.approx(start + 6 + 100)


def test_disk_check_default_is_five_seconds(tmp_path):
    assert ContinuousConfig().disk_check_s == 5.0
    timed = TimedTrainer(cont(), tmp_path, pins=lambda gpu: {}, probe=lambda gpu: (True, {}),
                         launcher=lambda p, s: None, lib_dir=tmp_path / "lib")
    assert timed.disk_check_s == 5.0


def test_infra_requeue_decision_and_journal_count():
    from sn120_v2.continuous.train1h import infra_requeue_decision, infra_requeues_from_journal
    assert infra_requeue_decision(0, 2) == ("infra", 1)
    assert infra_requeue_decision(1, 2) == ("infra", 2)
    assert infra_requeue_decision(2, 2) == ("infra_limit", 2)
    assert infra_requeue_decision(5, 2) == ("infra_limit", 5)

    class Rec:
        def __init__(self, kind, data):
            self.kind, self.data = kind, data
    records = [
        Rec("seat_removed", {"batch_id": "A", "reason": "infra", "infra_requeues": 1}),
        Rec("seat_removed", {"batch_id": "A", "reason": "infra", "infra_requeues": 2}),
        Rec("seat_removed", {"batch_id": "B", "reason": "rejected"}),
        Rec("seat_removed", {"batch_id": "C", "reason": "infra"}),  # missing count: counted as one
        Rec("seat_removed", {"batch_id": "A", "reason": "infra_limit", "infra_requeues": 2}),
    ]
    assert infra_requeues_from_journal(records) == {"A": 2, "C": 1}
    assert infra_requeues_from_journal(records, "A") == {"A": 2}


def test_third_infra_end_fails_the_batch(tmp_path):
    from sn120_v2.continuous.controller import Controller
    from sn120_v2.continuous.engine import Batch
    from sn120_v2.errors import InfraError
    from test_continuous import Source, config as engine_config

    served = []

    class Boom:
        exclusive = None
        def train(self, batch, gpu, head, state):
            raise InfraError("synthetic gpu death")
        def release(self, gpu):
            pass
        def close(self):
            pass
        def serve_initial(self, *args, **kwargs):
            pass
        def mark_served(self, batch_id):
            served.append(batch_id)

    controller = Controller(tmp_path / "ctrl", engine_config(task_cap=64, king_gpus=1, seat_gpus=1), list(range(2)), Boom(), Source(), params=None)
    batch = Batch("batch-x", "hk", 1, 0, "")
    for _ in range(3):
        controller._train(batch, 0, "head")
    removed = []
    for line in (tmp_path / "ctrl" / "journal.jsonl").read_text().splitlines():
        ev = json.loads(line)
        if ev.get("kind") == "seat_removed":
            removed.append(ev["data"])
    assert [r["reason"] for r in removed] == ["infra", "infra", "infra_limit"]
    assert [r["infra_requeues"] for r in removed] == [1, 2, 2]
    assert served == ["batch-x"]


def test_seccomp_allowlist_excludes_dangerous_syscalls():
    from sn120_v2.continuous import seccomp
    for name in ("mount", "umount2", "ptrace", "kexec_load", "bpf", "unshare", "setns", "keyctl", "perf_event_open",
                 "init_module", "reboot", "userfaultfd", "io_uring_setup", "pivot_root"):
        assert name in seccomp.DENIED and name not in seccomp.ALLOWED
    for name in ("mmap", "ioctl", "clone", "futex", "socket", "connect", "epoll_wait", "memfd_create", "prctl",
                 "clock_gettime", "read", "write", "exit_group"):
        assert name in seccomp.ALLOWED
    assert seccomp.DENIED.isdisjoint(seccomp.ALLOWED)
    present = set(seccomp.denied_on_this_arch())
    assert {"mount", "ptrace", "bpf", "unshare", "setns", "keyctl", "perf_event_open"} <= present


def test_seccomp_blocks_denied_syscalls_in_a_child():
    from sn120_v2.continuous import seccomp
    code = textwrap.dedent("""
        import ctypes, errno, sys
        sys.path.insert(0, sys.argv[1])
        from sn120_v2.continuous.seccomp import apply, resolve_name, _lib
        apply()
        lib = ctypes.CDLL(None, use_errno=True)
        lib.syscall.restype = ctypes.c_long
        nr = resolve_name("ptrace", _lib())
        ctypes.set_errno(0)
        rc = lib.syscall(nr, 0, 0, 0, 0)
        err = ctypes.get_errno()
        print(rc, err)
        sys.exit(0 if rc == -1 and err == errno.EPERM else 2)
    """)
    proc = subprocess.run([sys.executable, "-s", "-c", code, str(Path(__file__).resolve().parents[1])],
                          capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stdout + proc.stderr
