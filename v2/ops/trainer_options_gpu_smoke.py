"""GPU smoke of the trainer options: the same synthetic job with pack 0, then pack 1.

No network: the head and its tokenizer come from a local directory. The job is
a seeded staged job of short and long GRPO rows and SFT rows. Both runs set
the schedule and length options (warmup, cosine decay to a floor, a length
penalty); only ``pack`` differs. One JSON line per run, then one for the
difference of the two LoRAs:

  python ops/trainer_options_gpu_smoke.py /path/to/head /tmp/smoke-out --rows 16 --steps 2 --max-len 512

The two LoRAs are equal within bf16 rounding of batched kernels; packing is a
speed option only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from sn120_v2.gpu import train_job  # noqa: E402
from sn120_v2.gpu.batch import training_rows  # noqa: E402
from sn120_v2.params import Recipe  # noqa: E402

WORDS = ("the", "sum", "of", "two", "numbers", "is", "seven", "so", "each", "term", "gives", "one", "more", "step", "then", "x", "equals", "three")


def text(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(words))


def synthetic_stages(rows: int, max_len: int, seed: int) -> list[list[dict]]:
    """Stage 0: GRPO groups of four, half short and half long outputs, then SFT rows; stage 1: GRPO only."""
    rng = random.Random(seed)
    long_words, short_words = max(8, max_len // 2), max(2, max_len // 16)

    def groups(n: int, tag: str) -> list[dict]:
        out = []
        for g in range(max(1, n // 4)):
            prompt = f"problem {tag} " + text(rng, 12)
            rollouts = [(text(rng, long_words if i % 2 else short_words), float(rng.random() < 0.5 if i else 1.0)) for i in range(4)]
            if len({reward for _, reward in rollouts}) == 1:
                rollouts[1] = (rollouts[1][0], 1.0 - rollouts[1][1])
            out.append((prompt, rollouts))
        rows_ = training_rows(out)
        for row in rows_:
            row["kind"] = "grpo"
        return rows_

    sft = [{"prompt": "problem s " + text(rng, 12), "output": text(rng, long_words if i % 2 else short_words), "reward": 1.0, "advantage": 0.0, "kind": "sft"}
           for i in range(max(1, rows // 4))]
    return [groups(rows, "a") + sft, groups(max(4, rows // 2), "b")]


def job(base_dir: str, stages: list[list[dict]], recipe: Recipe, seed: int, dtype: str) -> dict:
    return {"base_dir": base_dir, "base_hash": "0" * 64, "dtype": dtype, "recipe": recipe.to_dict(), "seed": seed,
            "stages": [{"recipe": recipe.to_dict(), "rows": json.loads(json.dumps(rows))} for rows in stages]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_dir", help="local head directory (weights, tokenizer, chat template)")
    parser.add_argument("out_dir", help="where the two LoRAs are written")
    parser.add_argument("--rows", type=int, default=8, help="GRPO rows of stage 0 (groups of four); SFT rows are a quarter of this")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=256, help="about the longest output, in words")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--devices", default="", help="comma-separated, default every visible GPU")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    devices = [d for d in args.devices.split(",") if d] or [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if not devices:
        raise SystemExit("no GPU is visible")
    gpus = [device for device in devices if device != "cpu"]  # the cpu runs only check this script
    if gpus:
        torch.cuda.init()  # an explicit --devices skips device_count(); the peak-memory reset needs a CUDA context
    stages = synthetic_stages(args.rows, args.max_len, args.seed)
    options = dict(steps=args.steps, warmup_steps=1, lr_decay="cosine", min_lr_ratio=0.1, length_penalty=0.5, target_len=max(1, args.max_len // 2))
    out = Path(args.out_dir)
    loras = {}
    for pack in (0, 1):
        for device in gpus:
            torch.cuda.reset_peak_memory_stats(device)
        where = out / f"pack{pack}"
        result = train_job.train(job(args.base_dir, stages, Recipe(**options, pack=pack), args.seed, args.dtype), where, devices)
        lora = (where / "adapter_model.safetensors").read_bytes()
        loras[pack] = where / "adapter_model.safetensors"
        print(json.dumps({
            "pack": pack, "step_s": result["step_s"], "forward_tokens": result["forward_tokens"],
            "forward_tokens_per_s": result["forward_tokens"] / result["step_s"],
            "peak_memory_gib": max((torch.cuda.max_memory_allocated(device) for device in gpus), default=0) / 2**30,
            "micro_batches": result.get("micro_batches"), "padding_tokens": result.get("padding_tokens"),
            "lora_sha256": hashlib.sha256(lora).hexdigest(),
        }), flush=True)
    from safetensors.torch import load_file
    a, b = load_file(loras[0]), load_file(loras[1])
    print(json.dumps({"max_abs_lora_diff": max(float((a[k].float() - b[k].float()).abs().max()) for k in a),
                      "max_abs_lora": max(float(a[k].float().abs().max()) for k in a)}), flush=True)


if __name__ == "__main__":
    main()
