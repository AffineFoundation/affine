"""One isolated dry run. The controller has no writer or signing dependencies."""

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import duel, rating, report
from .timing import end, phase, start

ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
POD = "/root/ts"


class Remote:
    def __init__(self, a):
        host, port = a.pod.rsplit(":", 1)
        if not re.fullmatch(r"root@[\w.-]+", host) or not 0 < int(port) < 65536:
            raise ValueError("expected root@HOST:PORT")
        self.host = host
        self.ssh = [
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=15",
            "-oServerAliveInterval=10",
            "-oServerAliveCountMax=3",
            "-p",
            port,
            *shlex.split(a.ssh_opts),
        ]
        pod_root = getattr(a, "pod_root", POD).rstrip("/")
        self.path = pod_root + "/runs/" + secrets.token_hex(12)
        self.out = a.out
        self.offset = {}
        out = self.call(
            f"umask 077; mkdir -p {shlex.quote(self.path + '/code/v2')} {shlex.quote(self.path + '/code/tsarena')}; "
            "command -v rsync >/dev/null 2>&1 && echo 1 || echo 0"
        )
        self.use_rsync = bool(shutil.which("rsync")) and out.strip().endswith(b"1")

    def call(self, cmd):
        for attempt in range(60):
            r = subprocess.run([*self.ssh, self.host, cmd], stdout=subprocess.PIPE, check=False)
            if r.returncode != 255:
                r.check_returncode()
                return r.stdout
            time.sleep(5)
        raise ConnectionError("pod unreachable")

    def _sync_tar(self, local, remote, *, pull=False, tar_paths=()):
        local = Path(local)
        dst = f"{self.path}/{remote}".rstrip("/")
        if pull:
            if not remote.endswith("/") and not tar_paths:
                data = self.call(f"cat {shlex.quote(dst)}")
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(data)
                return
            local.mkdir(parents=True, exist_ok=True)
            if tar_paths:
                # Glob patterns are expanded on the pod with bash nullglob.
                patterns = " ".join(tar_paths)
                inner = f"cd {shlex.quote(dst)} && shopt -s nullglob; files=({patterns}); test ${{#files[@]}} -gt 0 && tar -czf - \"${{files[@]}}\""
                remote_cmd = f"bash -c {shlex.quote(inner)}"
            else:
                remote_cmd = f"tar -czf - --exclude=__pycache__ --exclude='*.pyc' -C {shlex.quote(dst)} ."
            for attempt in range(6):
                src = subprocess.Popen([*self.ssh, self.host, remote_cmd], stdout=subprocess.PIPE)
                sink = subprocess.Popen(["tar", "-xzf", "-", "-C", str(local)], stdin=src.stdout)
                assert src.stdout is not None
                src.stdout.close()
                sink_rc = sink.wait()
                src_rc = src.wait()
                if src_rc == 0 and sink_rc == 0:
                    return
                time.sleep(5)
            raise RuntimeError(f"tar pull failed for {remote} (ssh={src_rc}, tar={sink_rc})")
        if local.is_file():
            parent = str(Path(dst).parent)
            remote_cmd = (
                f"umask 077; mkdir -p {shlex.quote(parent)} && "
                f"cat > {shlex.quote(dst + '.tmp')} && mv {shlex.quote(dst + '.tmp')} {shlex.quote(dst)}"
            )
            data = local.read_bytes()
            for attempt in range(6):
                r = subprocess.run([*self.ssh, self.host, remote_cmd], input=data, check=False)
                if r.returncode == 0:
                    return
                time.sleep(5)
            r.check_returncode()
        if remote.endswith("/"):
            tar_cmd = ["tar", "-czf", "-", "--exclude=__pycache__", "--exclude=*.pyc", "-C", str(local.parent), local.name]
        else:
            tar_cmd = ["tar", "-czf", "-", "--exclude=__pycache__", "--exclude=*.pyc", "-C", str(local), "."]
        remote_cmd = f"umask 077; mkdir -p {shlex.quote(dst)} && tar -xzf - -C {shlex.quote(dst)}"
        for attempt in range(6):
            src = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
            sink = subprocess.Popen([*self.ssh, self.host, remote_cmd], stdin=src.stdout)
            assert src.stdout is not None
            src.stdout.close()
            sink_rc = sink.wait()
            src_rc = src.wait()
            if src_rc == 0 and sink_rc == 0:
                return
            time.sleep(5)
        raise RuntimeError(f"tar push failed for {remote} (tar={src_rc}, ssh={sink_rc})")

    def sync(self, local, remote, *, pull=False, filters=(), tar_paths=()):
        if not getattr(self, "use_rsync", True):
            return self._sync_tar(local, remote, pull=pull, tar_paths=tar_paths)
        local_path = Path(local)
        if not pull and local_path.is_dir() and not remote.endswith("/"):
            src_str = str(local_path) + "/"
            dst_str = f"{self.host}:{self.path}/{remote}/"
        else:
            src_str = str(local_path)
            dst_str = f"{self.host}:{self.path}/{remote}"
        paths = [dst_str, src_str] if pull else [src_str, dst_str]
        for attempt in range(6):
            r = subprocess.run(
                [
                    "rsync",
                    "-az",
                    "--partial",
                    "--exclude=__pycache__",
                    "-e",
                    shlex.join(self.ssh),
                    *filters,
                    *paths,
                ],
                check=False,
            )
            if not r.returncode:
                return
            if r.returncode == 127:
                self.use_rsync = False
                return self._sync_tar(local, remote, pull=pull, tar_paths=tar_paths)
            time.sleep(5)
        r.check_returncode()

    def launch(self, name, argv):
        # mkdir is a one-shot guard if the transport dies just after launch.
        job = f"umask 077; {shlex.join(argv)}; echo $? > {name}.tmp; mv {name}.tmp {name}.done"
        cmd = f"cd {self.path} || exit 1; if mkdir {name}.started 2>/dev/null; then nohup setsid bash -c {shlex.quote(job)} >{name}.log 2>&1 </dev/null & fi"
        self.call(cmd)
        self.offset[name] = 0

    def wait(self, name, early=None):
        until = time.monotonic() + 12 * 3600
        while time.monotonic() < until:
            check = f"elif {early}; then echo ready;" if early else ""
            data = self.call(
                f"cd {self.path} || exit 1; if test -f {name}.done; then cat {name}.done; {check} else echo running; fi; tail -c +{self.offset[name] + 1} {name}.log"
            )
            status, log = data.split(b"\n", 1)
            self.offset[name] += len(log)
            with (self.out / "pod.log").open("ab") as f:
                f.write(log)
            if status in (b"0", b"ready"):
                return
            if status != b"running":
                raise RuntimeError(f"{name} failed, see pod.log")
            time.sleep(2)
        raise TimeoutError(name)


def run(a):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(a.v2_dir))
    from .hparams import contract
    from .select import select
    from .tasks import DEFAULT_GEN_ACCEPTED_DIR, draw, mark_used

    pod_root = getattr(a, "pod_root", POD).rstrip("/")
    pod_venv = (getattr(a, "pod_venv", None) or f"{pod_root}/venv").rstrip("/")
    pod_base = getattr(a, "pod_base", None)
    pod_master = getattr(a, "pod_master", None)
    swe_refs = getattr(a, "swe_refs", None)
    reserve_dir = getattr(a, "reserve_dir", None)
    if reserve_dir is None and os.environ.get("SN120_RESERVE_DIR"):
        reserve_dir = Path(os.environ["SN120_RESERVE_DIR"])
    if reserve_dir is not None:
        os.environ["SN120_RESERVE_DIR"] = str(reserve_dir)

    out = a.out
    out.mkdir(mode=0o700, parents=True)
    phases = {}
    start(phases, "epoch")
    with phase(phases, "select"):
        shutil.copyfile(a.contract, out / "mining.json")
        params = contract(out / "mining.json")
        seats = select(
            a.seats_dir,
            a.n,
            params,
            out,
            train_cap_min=getattr(a, "train_cap_min", None),
            est_score_tok_s=getattr(a, "est_score_tok_s", 13600.0),
            est_train_tok_s=getattr(a, "est_train_tok_s", 6400.0),
            overhead_s=getattr(a, "train_overhead_s", 70.0),
        )
        if len(seats) != a.n:
            raise ValueError("too few eligible seats, see selection.json")
    burn_on_draw = getattr(a, "sampler", "full") == "full"
    with phase(phases, "draw"):
        excluded = draw(
            out,
            a.k,
            source=getattr(a, "task_source", "generator"),
            used_ledger=getattr(a, "used_ledger", None),
            gen_accepted_dir=getattr(a, "gen_accepted_dir", DEFAULT_GEN_ACCEPTED_DIR),
            reserve_dir=reserve_dir,
            burn_on_draw=burn_on_draw,
        )
    with phase(phases, "stage"):
        pod = Remote(a)
        (out / "remote.txt").write_text(pod.path)
        for name in ("batches", "tasks.json", "mining.json"):
            pod.sync(out / name, name)
        if reserve_dir is not None:
            pod.sync(reserve_dir, "reserve")
        pod.sync(a.v2_dir / "sn120_v2", "code/v2/")
        pod.sync(PKG_DIR, "code/tsarena/")
        code = pod.path + "/code"
        scripts = code + "/tsarena/tsarena/pod"
        if not a.skip_boot:
            pod.sync(a.freeze_file, "freeze.txt")
    with phase(phases, "download"):
        if not a.skip_boot:
            start(phases, "boot")
            pod.launch("boot", ["bash", scripts + "/boot.sh", "freeze.txt"])
            early = "test -f base.ready && test -f venv.ready" if a.overlap == "full" else None
            pod.wait("boot", early)
            if not early:
                end(phases, "boot")
            ids = json.loads(pod.call(f"cat {shlex.quote(pod_root + '/models.json')}"))
            base_dir = f"{pod_root}/models/{ids['base']}"
            master_dir = f"{pod_root}/models/{ids['master']}"
        elif pod_base and pod_master:
            base_dir = pod_base.rstrip("/")
            master_dir = pod_master.rstrip("/")
            checks = [
                f"test -x {shlex.quote(pod_venv + '/bin/python')}",
                f"test -d {shlex.quote(base_dir)}",
                f"test -d {shlex.quote(master_dir)}",
            ]
            if swe_refs:
                checks.append(f"test -f {shlex.quote(swe_refs)}")
            pod.call(" && ".join(checks))
            ids = {"base": Path(base_dir).name, "master": Path(master_dir).name}
        else:
            pod.call(f"test -f {shlex.quote(pod_root + '/boot.ok')}")
            ids = json.loads(pod.call(f"cat {shlex.quote(pod_root + '/models.json')}"))
            base_dir = f"{pod_root}/models/{ids['base']}"
            master_dir = f"{pod_root}/models/{ids['master']}"
        head = json.loads((out / "mining.json").read_bytes()).get("head", {}).get("head", {})
        if head.get("loras"):
            raise ValueError("stacked head requires a folded base")
        for name, key in (("base", "base_hash"), ("master", "base_fp32_master_digest")):
            if head.get(key, ids[name]) != ids[name]:
                raise ValueError("model set differs from contract")
        (out / "models.json").write_text(json.dumps(ids))
    prefix = [f"{pod_venv}/bin/python", "-u", scripts + "/run_pod.py"]
    common = [
        "--code",
        code,
        "--base",
        base_dir,
        "--master",
        master_dir,
    ]
    work = pod.path + "/result"
    with phase(phases, "pod"):
        cmd = [
            *prefix,
            *common,
            "--out",
            work,
            "--tasks",
            "tasks.json",
            "--contract",
            "mining.json",
            "--batches",
            "batches",
            "--overlap",
            a.overlap,
            "--train-cap-min",
            str(getattr(a, "train_cap_min", 20.0)),
            "--mem-frac",
            str(a.mem_frac),
        ]
        if getattr(a, "train_cap_s", None) is not None:
            cmd.extend(["--train-cap-s", str(a.train_cap_s)])
        if getattr(a, "est_score_tok_s", 13600.0) != 13600.0:
            cmd.extend(["--est-score-tok-s", str(a.est_score_tok_s)])
        if getattr(a, "est_train_tok_s", 6400.0) != 6400.0:
            cmd.extend(["--est-train-tok-s", str(a.est_train_tok_s)])
        if getattr(a, "train_overhead_s", 70.0) != 70.0:
            cmd.extend(["--train-overhead-s", str(a.train_overhead_s)])
        if a.train_frac is not None:
            cmd.extend(["--train-frac", str(a.train_frac)])
        if reserve_dir is not None:
            cmd.extend(["--reserve-dir", pod.path + "/reserve"])
        if swe_refs:
            cmd.extend(["--swe-refs", swe_refs])
        if getattr(a, "max_tokens", None) is not None:
            cmd.extend(["--max-tokens", str(a.max_tokens)])
        if getattr(a, "samples_per_task", 1) != 1:
            cmd.extend(["--samples-per-task", str(a.samples_per_task)])
        if getattr(a, "temperature", None) is not None:
            cmd.extend(["--temperature", str(a.temperature)])
        if getattr(a, "top_p", None) is not None:
            cmd.extend(["--top-p", str(a.top_p)])
        if getattr(a, "train_gpus", None):
            cmd.extend(["--train-gpus", str(a.train_gpus)])
        if getattr(a, "eval_gpus", None):
            cmd.extend(["--eval-gpus", str(a.eval_gpus)])
        train_schedule = getattr(a, "train_schedule", "hybrid")
        if train_schedule != "hybrid":
            cmd.extend(["--train-schedule", train_schedule])
        dp_slack = getattr(a, "dp_slack", 1.20)
        if dp_slack != 1.20:
            cmd.extend(["--dp-slack", str(dp_slack)])
        dp_eff = getattr(a, "dp_eff", 0.85)
        if dp_eff != 0.85:
            cmd.extend(["--dp-eff", str(dp_eff)])
        if getattr(a, "force_pack", False):
            cmd.append("--force-pack")
        if getattr(a, "persistent_trainers", False):
            cmd.append("--persistent-trainers")
        fast_bucket = getattr(a, "fast_bucket", "off")
        if fast_bucket and fast_bucket != "off":
            cmd.extend(["--fast-bucket", str(fast_bucket)])
            fast_bucket_mask = getattr(a, "fast_bucket_mask", "causal")
            if fast_bucket_mask and fast_bucket_mask != "causal":
                cmd.extend(["--fast-bucket-mask", str(fast_bucket_mask)])
        if getattr(a, "fast_shared_cache", False):
            cmd.append("--fast-shared-cache")
            if getattr(a, "fast_cache_dir", None):
                cmd.extend(["--fast-cache-dir", str(a.fast_cache_dir)])
        fast_fusion = getattr(a, "fast_fusion", "off")
        if fast_fusion and fast_fusion != "off":
            cmd.extend(["--fast-fusion", str(fast_fusion)])
        fast_attn = getattr(a, "fast_attn", "off")
        if fast_attn and fast_attn != "off":
            cmd.extend(["--fast-attn", str(fast_attn)])
        if getattr(a, "reuse_train", None) is not None:
            cmd.extend(["--reuse-train", str(a.reuse_train)])
        if getattr(a, "lora_dirs", None):
            cmd.extend(["--lora-dirs", str(a.lora_dirs)])
        if getattr(a, "players", None):
            cmd.extend(["--players", str(a.players)])
        if getattr(a, "king_model", None):
            cmd.extend(["--king-model", str(a.king_model)])
        moe_targets = getattr(a, "moe_lora_targets", "attn+experts")
        if moe_targets != "attn+experts":
            cmd.extend(["--moe-lora-targets", str(moe_targets)])
        num_boxes = int(getattr(a, "num_boxes", 1) or 1)
        box_index = int(getattr(a, "box_index", 0) or 0)
        if num_boxes > 1:
            cmd.extend(["--box-index", str(box_index), "--num-boxes", str(num_boxes)])
        if getattr(a, "epoch_plan", None) is not None:
            pod.sync(a.epoch_plan, "epoch_plan.json")
            cmd.extend(["--epoch-plan", "epoch_plan.json"])
        if getattr(a, "outcome_stream_dir", None):
            cmd.extend(["--outcome-stream-dir", str(a.outcome_stream_dir)])
        if getattr(a, "outcome_stream_interval_s", 30.0) != 30.0:
            cmd.extend(["--outcome-stream-interval-s", str(a.outcome_stream_interval_s)])
        serve_layout = getattr(a, "serve_layout", "multi")
        if serve_layout != "multi":
            cmd.extend(["--serve-layout", serve_layout])
            cmd.extend(["--single-mode", getattr(a, "single_mode", "merged")])
        sampler = getattr(a, "sampler", "full")
        if sampler != "full":
            cmd.extend(["--sampler", sampler])
        priority = getattr(a, "priority", "none")
        if priority != "none":
            cmd.extend(["--priority", priority])
        if getattr(a, "eval_time_limit_s", None) is not None:
            cmd.extend(["--eval-time-limit-s", str(a.eval_time_limit_s)])
        if getattr(a, "vllm_extra", ""):
            cmd.extend(["--vllm-extra", a.vllm_extra])
        if getattr(a, "max_num_seqs", None) is not None:
            cmd.extend(["--max-num-seqs", str(a.max_num_seqs)])
        if getattr(a, "max_num_batched_tokens", None) is not None:
            cmd.extend(["--max-num-batched-tokens", str(a.max_num_batched_tokens)])
        if getattr(a, "enable_prefix_caching", True) is False:
            cmd.append("--no-enable-prefix-caching")
        if getattr(a, "enable_chunked_prefill", True) is False:
            cmd.append("--no-enable-chunked-prefill")
        if getattr(a, "kv_cache_dtype", None):
            cmd.extend(["--kv-cache-dtype", str(a.kv_cache_dtype)])
        if getattr(a, "enforce_eager", False):
            cmd.append("--enforce-eager")
        if getattr(a, "spec_config", None):
            cmd.extend(["--spec-config", str(a.spec_config)])
        if getattr(a, "spec_batch_schedule", None):
            cmd.extend(["--spec-batch-schedule", str(a.spec_batch_schedule)])
        if getattr(a, "spec_rejection_method", None):
            cmd.extend(["--spec-rejection-method", str(a.spec_rejection_method)])
        if getattr(a, "eval_inflight_per_gpu", None) is not None:
            cmd.extend(["--eval-inflight-per-gpu", str(a.eval_inflight_per_gpu)])
        eval_inflight_mult = getattr(a, "eval_inflight_mult", 2.0)
        if eval_inflight_mult != 2.0:
            cmd.extend(["--eval-inflight-mult", str(eval_inflight_mult)])
        util_sample_s = getattr(a, "util_sample_s", 2.0)
        if util_sample_s != 2.0:
            cmd.extend(["--util-sample-s", str(util_sample_s)])
        if getattr(a, "max_loras", None) is not None:
            cmd.extend(["--max-loras", str(a.max_loras)])
        if getattr(a, "max_lora_rank", None) is not None:
            cmd.extend(["--max-lora-rank", str(a.max_lora_rank)])
        if getattr(a, "vllm_cache_dir", None) is not None:
            cmd.extend(["--vllm-cache-dir", str(a.vllm_cache_dir)])
        heartbeat_s = getattr(a, "heartbeat_s", 30.0)
        if heartbeat_s != 30.0:
            cmd.extend(["--heartbeat-s", str(heartbeat_s)])
        gpu_wait_s = getattr(a, "gpu_wait_s", 600.0)
        if gpu_wait_s != 600.0:
            cmd.extend(["--gpu-wait-s", str(gpu_wait_s)])
        pod.launch("arena", cmd)
        pod.wait("arena")
    with phase(phases, "fetch"):
        pod.sync(
            out,
            "result/",
            pull=True,
            filters=[
                "--include=/outcomes.jsonl",
                "--include=/timings.json",
                "--include=/heartbeat.json",
                "--include=/eval_util.jsonl",
                "--include=/crown.json",
                "--include=/train/",
                "--include=/train/*/",
                "--include=/train/*/report.json",
                "--exclude=*",
            ],
            tar_paths=("outcomes.jsonl", "timings.json", "heartbeat.json", "eval_util.jsonl", "crown.json", "train/*/report.json"),
        )
        timings = json.loads((out / "timings.json").read_bytes())
        rows = [json.loads(line) for line in (out / "outcomes.jsonl").read_bytes().splitlines()]
        positions = {s["seat"]: s["position"] for s in seats if s["seat"] not in timings["failed"]}
        players = ["base", *positions]
        expected = {r["task_id"] for r in json.loads((out / "tasks.json").read_bytes())["tasks"]}
        samples_per_task = getattr(a, "samples_per_task", 1)
        if getattr(a, "sampler", "full") == "full" and getattr(a, "eval_time_limit_s", None) is None:
            if len(rows) != len(players) * a.k * samples_per_task or {r["task_id"] for r in rows} != expected:
                raise ValueError("incomplete pod outcomes")
        elif not rows or not {r["task_id"] for r in rows} <= expected:
            raise ValueError("incomplete pod outcomes")
        if not burn_on_draw:
            issued_ids = list(dict.fromkeys(r["task_id"] for r in rows))
            mark_used(issued_ids, getattr(a, "used_ledger", None), out_dir=out, run_id=out.name)
    with phase(phases, "rate"):
        result = rating.rate(rows, players)
        winner, duel_scores = duel.paired_advantage_winner(rows, players, positions=positions)
        result["duel"] = duel_scores
        result["winner"] = winner
        (out / "rating.json").write_text(json.dumps(result, indent=2))
    if not a.skip_boot:
        if a.overlap == "full":
            with phase(phases, "master_wait"):
                pod.wait("boot")
            phases.pop("boot")
        for name in ("base", "master"):
            phases["download/" + name] = json.loads(pod.call(f"cat {pod.path}/{name}.time"))
    start(phases, "merge")
    pod.launch(
        "merge",
        [
            *prefix,
            "merge",
            *common,
            "--lora",
            work + f"/train/{winner}/lora",
            "--out",
            work + "/next-base",
        ],
    )

    def finish_merge():
        pod.wait("merge")
        pod.sync(out / "merge.json", "result/merge.json", pull=True)
        end(phases, "merge")

    with ThreadPoolExecutor(1) as executor:
        future = executor.submit(finish_merge)
        if a.overlap == "none":
            future.result()
        with phase(phases, "stability"):
            result["stability"] = rating.stability(rows, players, workers=a.workers)
        future.result()
    end(phases, "epoch")
    timings["phases"].update(phases)
    (out / "timings.json").write_text(json.dumps(timings, indent=2))
    report.build(
        out,
        result,
        timings,
        seats,
        excluded,
        a.usd_per_hour,
        json.loads((out / "merge.json").read_bytes())["base_hash"],
    )


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    if "--dry-run" not in sys.argv[1:]:
        parser.error("live mode not implemented")
    parser.add_argument("--dry-run", action="store_true")
    for name in ("seats-dir", "contract", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--n", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument("--tasks-limit", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--samples-per-task", type=int, default=1)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pod", required=True)
    parser.add_argument("--v2-dir", type=Path, default=ROOT / "v2")
    parser.add_argument("--reserve-dir", type=Path)
    parser.add_argument("--used-ledger", type=Path)
    parser.add_argument(
        "--gen-accepted-dir",
        type=Path,
        default=Path("/home/const/sn120-liquid/gen/pull/stage"),
    )
    parser.add_argument("--task-source", choices=["generator", "all"], default="generator")
    parser.add_argument("--pod-root", default=POD)
    parser.add_argument("--pod-venv")
    parser.add_argument("--pod-base")
    parser.add_argument("--pod-master")
    parser.add_argument("--swe-refs")
    parser.add_argument("--heartbeat-s", type=float, default=30.0)
    parser.add_argument("--gpu-wait-s", type=float, default=600.0)
    parser.add_argument("--ssh-opts", default="")
    parser.add_argument("--overlap", choices=["none", "full"], default="none")
    parser.add_argument("--serve-layout", choices=["multi", "single"], default="multi")
    parser.add_argument("--single-mode", choices=["merged", "lora"], default="merged")
    parser.add_argument("--sampler", choices=["full", "duel"], default="full")
    parser.add_argument("--priority", choices=["none", "task", "submit"], default="none")
    parser.add_argument("--eval-time-limit-s", type=float)
    parser.add_argument("--vllm-extra", default="")
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--spec-config")
    parser.add_argument("--spec-batch-schedule")
    parser.add_argument("--spec-rejection-method")
    parser.add_argument("--eval-inflight-per-gpu", type=int)
    parser.add_argument("--eval-inflight-mult", type=float, default=2.0)
    parser.add_argument("--util-sample-s", type=float, default=2.0)
    parser.add_argument("--max-loras", type=int)
    parser.add_argument("--max-lora-rank", type=int)
    parser.add_argument("--vllm-cache-dir")
    parser.add_argument("--train-cap-min", type=float, default=20.0)
    parser.add_argument("--train-cap-s", type=float)
    parser.add_argument("--est-score-tok-s", type=float, default=13600.0)
    parser.add_argument("--est-train-tok-s", type=float, default=6400.0)
    parser.add_argument("--train-overhead-s", type=float, default=70.0)
    parser.add_argument("--train-gpus")
    parser.add_argument("--eval-gpus")
    parser.add_argument("--train-schedule", choices=["parallel-lpt", "serial-dp8", "hybrid"], default="hybrid")
    parser.add_argument("--dp-slack", type=float, default=1.20)
    parser.add_argument("--dp-eff", type=float, default=0.85)
    parser.add_argument("--force-pack", action="store_true")
    parser.add_argument("--persistent-trainers", action="store_true")
    parser.add_argument("--fast-bucket", default="off")
    parser.add_argument("--fast-bucket-mask", choices=["causal", "explicit"], default="causal")
    parser.add_argument("--fast-shared-cache", action="store_true")
    parser.add_argument("--fast-cache-dir")
    parser.add_argument("--fast-fusion", choices=["off", "auto", "liger", "compile-blocks", "compile-all"], default="off")
    parser.add_argument("--fast-attn", default="off")
    parser.add_argument("--reuse-train")
    parser.add_argument("--lora-dirs")
    parser.add_argument("--players")
    parser.add_argument("--king-model", help="King model key (default: auto-detected, 9B fallback).")
    parser.add_argument("--moe-lora-targets", choices=["attn", "attn+experts"], default="attn+experts")
    parser.add_argument("--box-index", type=int, default=0, help="0-based box index m in multi-box 1/M LoRA sharding.")
    parser.add_argument("--num-boxes", type=int, default=1, help="Total boxes M (default 1 = single-box unchanged).")
    parser.add_argument("--epoch-plan", type=Path, help="Optional coordinator EpochPlan JSON path.")
    parser.add_argument("--outcome-stream-dir", help="Optional store dir/prefix for 30s outcome streaming.")
    parser.add_argument("--outcome-stream-interval-s", type=float, default=30.0)
    parser.add_argument("--mem-frac", type=float, default=0.40)
    parser.add_argument("--train-frac", type=float)
    parser.add_argument("--usd-per-hour", type=float, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-boot", action="store_true")
    parser.add_argument(
        "--freeze-file", type=Path, default=Path(os.getenv("TSARENA_FREEZE_FILE", "freeze.txt"))
    )
    a = parser.parse_args()
    if not a.dry_run:
        parser.error("live mode not implemented")
    if a.n is None:
        a.n = 2 if a.smoke else 8
    if a.k is None:
        a.k = 16 if a.smoke else 1024
    if a.tasks_limit is not None:
        a.k = a.tasks_limit
    if a.max_tokens is None and a.smoke:
        a.max_tokens = 2048
    if bool(a.pod_base) != bool(a.pod_master):
        parser.error("supply both --pod-base and --pod-master together")
    if a.pod_base and not a.skip_boot:
        parser.error("--pod-base and --pod-master require --skip-boot")
    if not a.skip_boot and not a.freeze_file.is_file():
        parser.error("supply --freeze-file or --skip-boot")
    if a.n < 1 or a.k < 2 or a.workers < 1 or a.train_cap_min <= 0 or a.heartbeat_s <= 0:
        parser.error("invalid count or cap")
    if a.num_boxes < 1 or not (0 <= a.box_index < a.num_boxes):
        parser.error("require --num-boxes >= 1 and 0 <= --box-index < --num-boxes")
    if a.train_cap_s is not None and a.train_cap_s <= 0:
        parser.error("invalid --train-cap-s")
    if a.max_tokens is not None and a.max_tokens < 1:
        parser.error("invalid --max-tokens")
    os.umask(0o077)
    run(a)


if __name__ == "__main__":
    main()
