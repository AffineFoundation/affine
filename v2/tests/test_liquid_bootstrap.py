"""CPU bootstrap planning tests; nvidia-smi and Popen are always fake."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from sn120_v2.liquid.bootstrap import bootstrap, parse_gpu_count, runner_plan


def test_pure_plan_has_one_work_log_and_visible_device_per_gpu(tmp_path):
    plan = runner_plan(3, tmp_path / "work", tmp_path / "logs", lease_loop=tmp_path / "lease-loop")
    assert len(plan) == 3
    assert [item.gpu for item in plan] == [0, 1, 2]
    assert [item.cuda_visible_devices for item in plan] == ["0", "1", "2"]
    assert [item.work for item in plan] == [tmp_path / "work" / f"gpu-{i}" for i in range(3)]
    assert [item.log for item in plan] == [tmp_path / "logs" / f"gpu-{i}.log" for i in range(3)]
    assert all(item.argv == (str(tmp_path / "lease-loop"), str(item.work), str(item.log)) for item in plan)
    assert not (tmp_path / "work").exists()
    default = runner_plan(1, tmp_path / "work", tmp_path / "logs", python="python-test")[0]
    assert default.argv == ("python-test", "-m", "sn120_v2.liquid.worker", "--root",
                            str(tmp_path / "work" / "gpu-0"), "--poll-s", "30")
    assert "bootstrap.sh" not in default.argv


def test_nvidia_smi_rows_exclude_mig_children():
    assert parse_gpu_count("GPU 0: A100\n  MIG 1g.5gb Device 0:\nGPU 1: A100\n") == 2


def test_bootstrap_detects_n_and_spawns_only_injected_processes(tmp_path):
    calls, spawns = [], []

    def command(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="GPU 0: fake\nGPU 1: fake\n")

    def spawn(argv, **kwargs):
        spawns.append((argv, kwargs))
        return SimpleNamespace(pid=len(spawns))

    plan = bootstrap(tmp_path / "work", tmp_path / "logs", command=command, spawn=spawn,
                     lease_loop=tmp_path / "lease-loop")
    assert calls == [["nvidia-smi", "-L"]]
    assert len(spawns) == len(plan) == 2
    for index, (argv, kwargs) in enumerate(spawns):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == str(index)
        assert argv == [str(tmp_path / "lease-loop"), str(tmp_path / "work" / f"gpu-{index}"),
                        str(tmp_path / "logs" / f"gpu-{index}.log")]
        assert kwargs["start_new_session"] is True
        assert kwargs["close_fds"] is True
        assert kwargs["stdout"].name == str(tmp_path / "logs" / f"gpu-{index}.log")
