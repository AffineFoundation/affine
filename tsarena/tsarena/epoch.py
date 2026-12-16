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

from . import rating, report
from .timing import end, phase, start

ROOT = Path(__file__).resolve().parents[2]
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
        self.path = POD + "/runs/" + secrets.token_hex(12)
        self.out = a.out
        self.offset = {}
        self.call(f"umask 077; mkdir -p {self.path}/code/v2 {self.path}/code/tsarena")

    def call(self, cmd):
        for attempt in range(60):
            r = subprocess.run([*self.ssh, self.host, cmd], stdout=subprocess.PIPE, check=False)
            if r.returncode != 255:
                r.check_returncode()
                return r.stdout
            time.sleep(5)
        raise ConnectionError("pod unreachable")

    def sync(self, local, remote, *, pull=False, filters=()):
        paths = [str(local), f"{self.host}:{self.path}/{remote}"]
        if pull:
            paths.reverse()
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
    from .tasks import draw

    out = a.out
    out.mkdir(mode=0o700, parents=True)
    phases = {}
    start(phases, "epoch")
    with phase(phases, "select"):
        shutil.copyfile(a.contract, out / "mining.json")
        params = contract(out / "mining.json")
        seats = select(a.seats_dir, a.n, params, out)
        if len(seats) != a.n:
            raise ValueError("too few eligible seats, see selection.json")
    with phase(phases, "draw"):
        excluded = draw(out, a.k)
    with phase(phases, "stage"):
        pod = Remote(a)
        (out / "remote.txt").write_text(pod.path)
        for name in ("batches", "tasks.json", "mining.json"):
            pod.sync(out / name, name)
        pod.sync(a.v2_dir / "sn120_v2", "code/v2/")
        pod.sync(ROOT / "tsarena" / "tsarena", "code/tsarena/")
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
        else:
            pod.call(f"test -f {POD}/boot.ok")
        ids = json.loads(pod.call(f"cat {POD}/models.json"))
        head = json.loads((out / "mining.json").read_bytes()).get("head", {}).get("head", {})
        if head.get("loras"):
            raise ValueError("stacked head requires a folded base")
        for name, key in (("base", "base_hash"), ("master", "base_fp32_master_digest")):
            if head.get(key, ids[name]) != ids[name]:
                raise ValueError("model set differs from contract")
        (out / "models.json").write_text(json.dumps(ids))
    prefix = [POD + "/venv/bin/python", "-u", scripts + "/run_pod.py"]
    common = [
        "--code",
        code,
        "--base",
        POD + "/models/" + ids["base"],
        "--master",
        POD + "/models/" + ids["master"],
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
            "--train-cap-s",
            str(a.train_cap_s),
            "--mem-frac",
            str(a.mem_frac),
        ]
        if a.train_frac is not None:
            cmd.extend(["--train-frac", str(a.train_frac)])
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
                "--include=/train/",
                "--include=/train/*/",
                "--include=/train/*/report.json",
                "--exclude=*",
            ],
        )
        timings = json.loads((out / "timings.json").read_bytes())
        rows = [json.loads(line) for line in (out / "outcomes.jsonl").read_bytes().splitlines()]
        positions = {s["seat"]: s["position"] for s in seats if s["seat"] not in timings["failed"]}
        players = ["base", *positions]
        expected = {r["task_id"] for r in json.loads((out / "tasks.json").read_bytes())["tasks"]}
        if len(rows) != len(players) * a.k or {r["task_id"] for r in rows} != expected:
            raise ValueError("incomplete pod outcomes")
    with phase(phases, "rate"):
        result = rating.rate(rows, players)
        winner = rating.crown(result["players"], positions)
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
    parser.add_argument("--n", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--pod", required=True)
    parser.add_argument("--v2-dir", type=Path, default=ROOT / "v2")
    parser.add_argument("--ssh-opts", default="")
    parser.add_argument("--overlap", choices=["none", "full"], default="none")
    parser.add_argument("--train-cap-s", type=float, default=900)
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
    if not a.skip_boot and not a.freeze_file.is_file():
        parser.error("supply --freeze-file or --skip-boot")
    if a.k < 2 or a.workers < 1 or a.train_cap_s <= 0:
        parser.error("invalid count or cap")
    os.umask(0o077)
    run(a)


if __name__ == "__main__":
    main()
