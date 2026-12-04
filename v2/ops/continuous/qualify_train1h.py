#!/usr/bin/env python3
"""GPU qualification for the continuous one-hour training rule.

Ready to run on a free GPU box as root. Does not start the continuous
scheduler and does not talk to production or the shadow pod.

Covers:
  1. jail smoke (as root): no network, no leaked env, no host-file read
  2. a toy miner bundle for each outcome: clean exit, timeout-scored, crash, OOM
  3. the recipe trainer under a short clock (CUDA when a GPU is present)

This script never runs unless you pass --i-have-a-free-gpu. It also refuses
to start if nvidia-smi shows a GPU already at high utilisation (so it will
not disturb a live shadow or prod box). Pass --allow-busy only on a box
you have confirmed is free.

Run from the v2/ checkout, as root, on a free GPU box — not from this
coding environment, and not until a GPU is actually free:

  sudo PYTHONPATH=. python3 ops/continuous/qualify_train1h.py \\
      --i-have-a-free-gpu --work /tmp/aff91-qualify
  sudo PYTHONPATH=. python3 ops/continuous/qualify_train1h.py \\
      --i-have-a-free-gpu --work /tmp/aff91-qualify --model-dir /path/to/cached-head
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace


HOTKEY = "5QualifyHotkey"
ROWS = b'{"prompt": "What is 2+2?", "output": "4"}\n'


def _refuse(msg: str, code: int = 2) -> None:
    print(f"qualify_train1h: {msg}", file=sys.stderr)
    raise SystemExit(code)


def gpus_busy(threshold_pct: int = 50, mem_mib: int = 1024) -> list[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=15,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        _refuse(f"nvidia-smi failed ({type(exc).__name__}); no GPU qualification without a readable GPU")
    busy = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx, util, mem = parts[0], float(parts[1]), float(parts[2])
        if util >= threshold_pct or mem >= mem_mib:
            busy.append(f"GPU{idx} util={util}% mem={mem}MiB")
    return busy


def _make_tar(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _toy_script() -> str:
    return r"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file

kind = sys.argv[1]
shapes = json.loads(sys.argv[2])
modules = json.loads(sys.argv[3])
out = Path(os.environ["AFFINE_OUT"])
assert (Path(os.environ["AFFINE_MODEL"]) / "model.safetensors").exists() or list(Path(os.environ["AFFINE_MODEL"]).glob("*.safetensors"))
tmp = out / "ckpt" / ".tmp-1"
tmp.mkdir(parents=True)
tensors = {}
for path, (o, i) in shapes.items():
    name = path.rsplit(".", 1)[-1]
    if name in modules:
        tensors[f"base_model.model.{path}.lora_A.weight"] = np.full((8, i), 0.01, dtype=np.float32)
        tensors[f"base_model.model.{path}.lora_B.weight"] = np.full((o, 8), 0.01, dtype=np.float32)
save_file(tensors, str(tmp / "adapter_model.safetensors"))
(tmp / "adapter_config.json").write_text(json.dumps({
    "peft_type": "LORA", "r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "target_modules": modules,
}))
(tmp / "COMPLETE").write_bytes(b"")
os.rename(tmp, out / "ckpt" / "1")
(out / "READY").write_text("1")
if kind == "timeout":
    time.sleep(10_000)
if kind == "crash":
    sys.exit(1)
if kind == "oom":
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.00 GiB", flush=True)
    sys.exit(1)
"""


def _write_tiny_model(path: Path) -> Path:
    import numpy as np
    from safetensors.numpy import save_file
    path.mkdir(parents=True, exist_ok=True)
    shapes = {
        "model.layers.0.self_attn.q_proj": (16, 8),
        "model.layers.0.self_attn.v_proj": (16, 8),
        "model.layers.1.self_attn.q_proj": (16, 8),
        "model.layers.1.self_attn.v_proj": (16, 8),
    }
    tensors = {f"{name}.weight": np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
    tensors["model.layers.0.mlp.gate_proj.weight"] = np.zeros((32, 8), dtype=np.float32)
    tensors["model.norm.weight"] = np.zeros((8,), dtype=np.float32)
    save_file(tensors, str(path / "model.safetensors"))
    return path


def _write_tiny_recipe_head(path: Path) -> Path:
    """A tiny Qwen3.5 head so the recipe trainer can run without a cached production model."""
    import string
    import torch
    import transformers
    sys.modules.setdefault("fla", None)
    path.mkdir(parents=True, exist_ok=True)
    text = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                num_key_value_heads=2, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=256, eos_token_id=2,
                dtype="bfloat16")
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    config = transformers.Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=60,
                                        video_token_id=61, vision_start_token_id=62, vision_end_token_id=63)
    torch.manual_seed(0)
    transformers.Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(path)
    words = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "Ġ", "Ċ", *string.ascii_lowercase]
    special = [dict(id=i, content=words[i], single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
               for i in range(3)]
    model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="", end_of_word_suffix="",
                 fuse_unk=False, byte_fallback=False, vocab={w: i for i, w in enumerate(words)}, merges=[])
    byte_level = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True)
    (path / "tokenizer.json").write_text(json.dumps(dict(
        version="1.0", truncation=None, padding=None, added_tokens=special, normalizer=None,
        pre_tokenizer=byte_level, post_processor=None, decoder=byte_level, model=model)))
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>"}))
    (path / "chat_template.jinja").write_text(
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--i-have-a-free-gpu", action="store_true",
                        help="required confirmation that this box is free for qualification")
    parser.add_argument("--work", type=Path, default=Path("/tmp/aff91-qualify"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--train-wall-s", type=int, default=30, help="short clock for qualification, not the live 3600")
    parser.add_argument("--load-cap-s", type=int, default=15)
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="optional cached head for the recipe trainer; a tiny head is synthesized if omitted")
    parser.add_argument("--allow-busy", action="store_true", help="do not refuse on busy GPUs (dangerous)")
    parser.add_argument("--skip-recipe", action="store_true", help="run only jail smoke and the toy miner cases")
    args = parser.parse_args(argv)
    if not args.i_have_a_free_gpu:
        _refuse("refusing to start: pass --i-have-a-free-gpu after confirming the box is free and is not prod or the shadow run")
    if os.geteuid() != 0:
        _refuse("the jail smoke must run as root")
    if not args.allow_busy:
        busy = gpus_busy()
        if busy:
            _refuse("GPUs look busy; not starting: " + "; ".join(busy))

    # Imports after the guards so a casual invoke cannot touch GPUs.
    v2 = Path(__file__).resolve().parents[2]
    if str(v2) not in sys.path:
        sys.path.insert(0, str(v2))
    from sn120_v2.continuous.adapter import base_linear_shapes
    from sn120_v2.continuous.bundle import BUNDLE_FORMAT, check_bundle
    from sn120_v2.continuous.config import ContinuousConfig
    from sn120_v2.continuous.sandbox import IN, LogSink, Spec, launch, plan
    from sn120_v2.continuous.train1h import MinerCodeTrainer, SandboxedRecipeTrainer, TimedTrainer, TrainFailed
    from sn120_v2.gpu.plan import BoxConfig
    from sn120_v2.params import Recipe
    from sn120_v2.store import LocalStore
    from sn120_v2.continuous import train1h as train1h_mod
    from sn120_v2.gpu import plan as gpu_plan

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    report = {"gpu": args.gpu, "started": time.time(), "cases": []}

    def record(name, ok, detail=""):
        report["cases"].append({"name": name, "ok": bool(ok), "detail": str(detail)[:500]})
        print(("PASS" if ok else "FAIL"), name, detail, flush=True)

    # ------------------------------------------------------------------ 1. jail smoke
    smoke = work / "smoke"
    smoke_in, smoke_out, smoke_run = smoke / "in", smoke / "out", smoke / "run"
    for path in (smoke_in, smoke_out, smoke_run, smoke / "root", smoke / "tmp", smoke / "lib"):
        path.mkdir(parents=True, exist_ok=True)
    (smoke_in / "probe.py").write_text(
        "import os, socket, json, sys\n"
        "open('/out/env.txt','w').write('\\n'.join(sorted(os.environ)))\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "    net = 'open'\n"
        "except Exception as exc:\n"
        "    net = type(exc).__name__\n"
        "host = 'readable' if os.path.exists('/etc/shadow') and os.access('/etc/shadow', os.R_OK) else 'blocked'\n"
        "open('/out/READY','w').write('x')\n"
        "open('/out/smoke.json','w').write(json.dumps({'net': net, 'host': host, 'uid': os.getuid()}))\n"
        "sys.exit(0)\n"
    )
    os.environ["R2_SECRET_ACCESS_KEY"] = "dummy-should-not-leak"
    try:
        python = sys.executable
        sp = Spec(
            backend="jail", name="affine-qualify-smoke", gpu=args.gpu, seed=1,
            argv=(f"{IN}/probe.py",), cwd=IN, model_dir=str(smoke_in), in_dir=str(smoke_in),
            out_dir=str(smoke_out), run_dir=str(smoke_run), tmp_dir=str(smoke / "tmp"),
            root_dir=str(smoke / "root"), lib_dir=str(smoke / "lib"), python=python,
            python_roots=(sys.prefix, sys.base_prefix, str(Path(python).resolve().parent.parent)),
            cpus=2, mem_bytes=2 << 30, disk_bytes=1 << 30, pids=256,
            cgroup_parent=f"/sys/fs/cgroup/affine-qualify-{os.getpid()}",
        )
        handle = launch(plan(sp), LogSink(smoke / "job.log", 1 << 20))
        code = handle.wait(60)
        handle.finish()
        payload = json.loads((smoke_out / "smoke.json").read_text()) if (smoke_out / "smoke.json").exists() else {}
        env_txt = (smoke_out / "env.txt").read_text() if (smoke_out / "env.txt").exists() else ""
        ok = (code == 0 and payload.get("net") != "open" and payload.get("host") == "blocked"
              and payload.get("uid") == 65534 and "R2_SECRET_ACCESS_KEY" not in env_txt
              and (smoke_out / "READY").exists())
        record("jail_smoke", ok, f"exit={code} smoke={payload}")
    except Exception as exc:
        record("jail_smoke", False, f"{type(exc).__name__}: {exc}")
    finally:
        os.environ.pop("R2_SECRET_ACCESS_KEY", None)

    # ------------------------------------------------------------------ 2. toy miner outcomes
    gpu_plan.check_pins = lambda image, params: None
    train1h_mod.resident_head = lambda resident, head: None  # set per case

    def cont(**changes):
        base = dict(
            sandbox_backend="jail", allow_unsandboxed_for_tests=False,
            train_wall_s=args.train_wall_s, load_cap_s=args.load_cap_s,
            kill_grace_s=2.0, train_log_max_bytes=1 << 20, sandbox_cpus=2,
            sandbox_mem_bytes=4 << 30, sandbox_disk_bytes=2 << 30, sandbox_pids=256,
            pinned_install_digest="",
        )
        return ContinuousConfig(**(base | changes))

    def make_timed(root: Path, **changes):
        return TimedTrainer(
            cont(**changes), root, emit=lambda k, d: None,
            probe=lambda gpu: (True, {"gpu_class": "QUAL"}),
            pins=lambda gpu: {"backend": "jail"},
            poll_s=0.2, python=sys.executable,
            cgroup_parent=f"/sys/fs/cgroup/affine-qualify-{os.getpid()}",
        )

    def request(recipe, seed=7, sha="a" * 64):
        batch = SimpleNamespace(train={}, batch_sha256=sha, hotkey=HOTKEY, uri="unused", format="affine-batch-v1")
        return SimpleNamespace(params=SimpleNamespace(recipe=recipe), entry=SimpleNamespace(batch=batch, queue_pos=0),
                               seed=seed, gpu_ids=[args.gpu], round_id="qual", out_prefix="local/loras/qual",
                               head=SimpleNamespace(base_hash="h" * 64, version_id="head-qual"))

    toy_model = args.model_dir.resolve() if args.model_dir else _write_tiny_model(work / "toy-model")
    if not toy_model.is_dir():
        record("toy_model", False, f"model dir does not exist: {toy_model}")
    else:
        shapes = {k: list(v) for k, v in base_linear_shapes(toy_model).items()}
        modules = ["q_proj", "v_proj"]
        if not any(k.rsplit(".", 1)[-1] in modules for k in shapes):
            modules = sorted({k.rsplit(".", 1)[-1] for k in shapes})[:2]
        train1h_mod.resident_head = lambda resident, head, path=toy_model: path
        expected = {
            "clean": "ok",
            "timeout": "timeout_scored",
            "crash": "crash",
            "oom": "crash",
        }
        for kind in ("clean", "timeout", "crash", "oom"):
            case_root = work / f"toy-{kind}"
            case_root.mkdir(parents=True, exist_ok=True)
            wall = 8 if kind == "timeout" else max(args.train_wall_s, 20)
            load = 8 if kind == "timeout" else args.load_cap_s
            raw = _make_tar({
                "train.json": json.dumps({
                    "version": BUNDLE_FORMAT, "hotkey": HOTKEY,
                    "entrypoint": ["train.py", kind, json.dumps(shapes), json.dumps(modules)],
                    "data": ["data/rows.jsonl"],
                }).encode(),
                "train.py": _toy_script().encode(),
                "data/rows.jsonl": ROWS,
            })
            sha = check_bundle(raw, HOTKEY, 32 << 20).sha256
            timed = make_timed(case_root / "timed", train_wall_s=wall, load_cap_s=load)
            trainer = MinerCodeTrainer(LocalStore(case_root / "store"), BoxConfig(case_root / "work", "sha256:" + "0" * 64),
                                       cont(train_wall_s=wall, load_cap_s=load), timed)
            req = request(Recipe(), seed=11, sha=sha)
            try:
                if kind in ("clean", "timeout"):
                    artifact = trainer.train(req, raw)
                    run = trainer.last_run
                    ok = run is not None and run.outcome == expected[kind]
                    detail = f"outcome={run.outcome if run else None} ckpt={getattr(run, 'ckpt', None)}"
                    if kind == "clean":
                        ok = ok and artifact.report.steps >= 1
                else:
                    try:
                        trainer.train(req, raw)
                        run = trainer.last_run
                        ok = False
                        detail = f"expected TrainFailed, got outcome={getattr(run, 'outcome', None)}"
                    except TrainFailed as exc:
                        run = trainer.last_run
                        ok = exc.outcome == "crash"
                        if kind == "oom":
                            ok = ok and exc.detail == "oom"
                        detail = f"outcome={exc.outcome} detail={exc.detail}"
                record(f"toy_{kind}", ok, detail)
            except Exception as exc:
                record(f"toy_{kind}", False, f"{type(exc).__name__}: {exc}")
            finally:
                try:
                    trainer.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------ 3. recipe trainer under the clock
    if args.skip_recipe:
        record("recipe_under_clock", True, "skipped")
    else:
        try:
            if args.model_dir:
                head = args.model_dir.resolve()
            else:
                head = _write_tiny_recipe_head(work / "recipe-head")
            job_dir = work / "recipe" / "job"
            (job_dir / "lora").mkdir(parents=True, exist_ok=True)
            recipe = Recipe(steps=2, lora_lr=1e-4)
            rows = [{"prompt": "ab c", "output": "abc", "reward": 1.0, "advantage": 0.5},
                    {"prompt": "ab c", "output": "ba", "reward": 0.0, "advantage": -0.5},
                    {"prompt": "x", "output": "ccdd", "reward": 1.0, "advantage": 1.0}]
            (job_dir / "job.json").write_text(json.dumps({
                "base_dir": str(head), "base_hash": "b" * 64, "dtype": "float32",
                "recipe": recipe.to_dict(), "seed": 7, "rows": rows,
            }))
            devices = f"cuda:{args.gpu}"
            wall = max(args.train_wall_s, 90 if args.model_dir else 60)
            timed = make_timed(work / "recipe" / "timed", train_wall_s=wall, load_cap_s=max(args.load_cap_s, 30),
                               recipe_ckpt_min_interval_s=0)
            trainer = SandboxedRecipeTrainer(
                LocalStore(work / "recipe" / "store"),
                BoxConfig(work / "recipe" / "work", "sha256:" + "0" * 64),
                lambda *a: None, timed, entry_args=("--devices", devices),
            )
            try:
                report_out = trainer._run(job_dir, request(recipe))
                run = trainer.last_run
                # Scored under the clock (clean finish or a timeout checkpoint) is a pass.
                # A load-cap / timeout with no adapter is still a useful observation, but a fail.
                ok = run is not None and run.outcome in ("ok", "timeout_scored")
                detail = (f"outcome={getattr(run, 'outcome', None)} clock_start={run.report.get('clock_start') if run else None} "
                          f"ckpt={getattr(run, 'ckpt', None)} status={report_out.get('status') if isinstance(report_out, dict) else None}")
                record("recipe_under_clock", ok, detail)
            except TrainFailed as exc:
                record("recipe_under_clock", False, f"{exc.outcome}: {exc.detail}")
            finally:
                try:
                    trainer.close()
                except Exception:
                    pass
        except Exception as exc:
            record("recipe_under_clock", False, f"{type(exc).__name__}: {exc}")

    report["ended"] = time.time()
    out = work / "report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True))
    print("wrote", out, flush=True)
    failed = [c for c in report["cases"] if not c["ok"]]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
