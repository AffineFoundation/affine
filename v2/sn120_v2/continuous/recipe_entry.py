"""The default (recipe) trainer as a sandboxed entrypoint: production ``train_job`` unchanged, plus the miner contract.

Run inside the sandbox as ``python -s -m sn120_v2.continuous.recipe_entry``.
It reads ``$AFFINE_IN/job.json`` (the production job, written by
``SandboxedRecipeTrainer``) and ``$AFFINE_IN/entry.json`` (checkpoint
interval), and writes to ``$AFFINE_OUT``:

- ``READY`` once the head and the rows are loaded (production calls
  ``check_names`` right after both, in every path, before the first update);
- ``ckpt/<n>/`` after optimizer updates (at most every ``ckpt_min_interval_s``,
  the last two kept) and after the final save: the PEFT pair, written to
  ``ckpt/.tmp-<n>`` and renamed, ``COMPLETE`` last. A checkpoint copy
  applies ``recipe.global_norm_cap`` to its own copy of B, as ``save`` does;
- ``result.json``: the production report (``status`` ok / rejected / infra).

Exit 0 = trained, 3 = the batch was rejected by production rules,
4 = production raised ``InfraError``. Any other end is a crash.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

REJECTED, INFRA = 3, 4


class Checkpoints:
    def __init__(self, out: Path, min_interval_s: float, keep: int = 2, clock=time.monotonic):
        self.root = Path(out) / "ckpt"
        self.root.mkdir(parents=True, exist_ok=True)
        self.min_interval_s, self.keep, self.clock = float(min_interval_s), keep, clock
        self.layers, self.recipe, self.base_hash = None, None, ""
        self.updates, self.last, self.written = 0, None, []

    def capture(self, layers, recipe) -> None:
        if self.layers is None:  # the first replica: the one the optimizer updates
            self.layers, self.recipe = layers, recipe

    def after_step(self, *_args, **_kwargs) -> None:
        self.updates += 1
        now = self.clock()
        if self.layers is None or (self.last is not None and now - self.last < self.min_interval_s):
            return
        self.last = now
        self.write_layers(self.updates)

    def _commit(self, n: int, write) -> None:
        tmp = self.root / f".tmp-{n}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        write(tmp)
        (tmp / "COMPLETE").write_bytes(b"")
        os.rename(tmp, self.root / str(n))
        self.written.append(n)
        for old in self.written[: -self.keep]:
            shutil.rmtree(self.root / str(old), ignore_errors=True)
        self.written = self.written[-self.keep:]

    def write_layers(self, n: int) -> None:
        import torch
        from safetensors.torch import save_file
        from ..canonical import canonical_json
        recipe = self.recipe
        with torch.no_grad():
            scale = recipe.alpha / recipe.rank
            squares = [((layer.lora_B.T @ layer.lora_B) * (layer.lora_A @ layer.lora_A.T)).sum().double() for layer in self.layers.values()]
            norm = scale * math.sqrt(max(0.0, float(torch.stack(squares).sum())))
            factor = recipe.global_norm_cap / norm if recipe.global_norm_cap is not None and norm > recipe.global_norm_cap else 1.0
            tensors = {}
            for path, layer in self.layers.items():
                tensors[f"base_model.model.{path}.lora_A.weight"] = layer.lora_A.detach().to("cpu", torch.float32).clone().contiguous()
                tensors[f"base_model.model.{path}.lora_B.weight"] = (layer.lora_B.detach().to("cpu", torch.float32) * factor).contiguous()
        if not all(bool(torch.isfinite(t).all()) for t in tensors.values()):
            return  # a non-finite update is never offered; production rejects it at the end
        config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": self.base_hash,
                  "r": recipe.rank, "lora_alpha": recipe.alpha, "lora_dropout": 0.0, "bias": "none",
                  "target_modules": list(recipe.target_modules), "inference_mode": True}

        def write(tmp: Path) -> None:
            save_file(tensors, str(tmp / "adapter_model.safetensors"))
            (tmp / "adapter_config.json").write_bytes(canonical_json(config))
        self._commit(n, write)

    def write_final(self, lora_dir: Path) -> int:
        n = self.updates + 1

        def write(tmp: Path) -> None:
            for name in ("adapter_config.json", "adapter_model.safetensors", "train_report.json"):
                shutil.copyfile(lora_dir / name, tmp / name)
        self._commit(n, write)
        return n


def _ready(out: Path) -> None:
    path = out / "READY"
    if not path.exists():
        path.write_text(str(time.time()))


def run(in_dir: Path, out: Path, devices=None) -> int:
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from ..errors import BatchRejected, InfraError
    from ..gpu import staged, train_job

    job = json.loads((in_dir / "job.json").read_text(encoding="utf-8"))
    entry = json.loads((in_dir / "entry.json").read_text(encoding="utf-8")) if (in_dir / "entry.json").exists() else {}
    job["base_dir"] = os.environ.get("AFFINE_MODEL", job["base_dir"])
    ckpts = Checkpoints(out, entry.get("ckpt_min_interval_s", 60.0))
    ckpts.base_hash = job["base_hash"]

    original_check, original_add = train_job.check_names, train_job.add_lora

    def check_names(base_dir, layers):
        original_check(base_dir, layers)
        _ready(out)  # head and rows are loaded: the one-hour clock may start

    def add_lora(model, recipe, seed):
        layers = original_add(model, recipe, seed)
        ckpts.capture(layers, recipe)
        return layers

    train_job.check_names = staged.check_names = check_names
    train_job.add_lora = add_lora
    hook = register_optimizer_step_post_hook(ckpts.after_step)
    final = Path(os.environ.get("TMPDIR", "/tmp")) / "affine-final-lora"
    shutil.rmtree(final, ignore_errors=True)
    code = 0
    try:
        report = train_job.train(job, final, devices, release_text=True)
        try:
            from ..gpu.metrics import resource_metrics
            report.update(resource_metrics())
        except Exception:
            pass
        report["final_ckpt"] = ckpts.write_final(final)
        report["updates_seen"] = ckpts.updates
    except BatchRejected as exc:
        report, code = {"status": "rejected", "reason": str(exc)}, REJECTED
    except InfraError as exc:
        report, code = {"status": "infra", "reason": str(exc)}, INFRA
    finally:
        hook.remove()
    tmp = out / ".result.json.tmp"
    tmp.write_text(json.dumps(report), encoding="utf-8")
    os.rename(tmp, out / "result.json")
    return code


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    devices = None
    if "--devices" in argv:  # tests: train on the CPU
        devices = argv[argv.index("--devices") + 1].split(",")
    return run(Path(os.environ["AFFINE_IN"]), Path(os.environ["AFFINE_OUT"]), devices)


if __name__ == "__main__":
    sys.exit(main())
