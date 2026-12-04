"""A tiny float32 head of the launch architecture and fixed default training jobs.

Shared by tests/test_trainer_options.py. The golden hashes of those tests were
computed with this module on the base commit of the trainer options (before
any trainer change), so a default job must still give the same LoRA bytes.
"""

from __future__ import annotations

import json
import string
from pathlib import Path

import torch
import transformers

from sn120_v2.gpu import train_job
from sn120_v2.gpu.resident import hash_tree
from sn120_v2.params import Recipe

TEMPLATE = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"

# Rows of different lengths: two prompts with two rollouts each and one longer prompt with three.
GRPO_ROWS = [
    {"prompt": "p a", "output": "abc", "reward": 1.0, "advantage": 0.5},
    {"prompt": "p a", "output": "bab ab", "reward": 0.0, "advantage": -0.5},
    {"prompt": "x yz", "output": "ccdd eeff gg hh", "reward": 1.0, "advantage": 2 / 3},
    {"prompt": "x yz", "output": "c", "reward": 0.0, "advantage": -1 / 3},
    {"prompt": "x yz", "output": "dd ee", "reward": 0.0, "advantage": -1 / 3},
    {"prompt": "q", "output": "abcdefghijklmnopqrst", "reward": 0.0, "advantage": -0.5},
    {"prompt": "q", "output": "zz", "reward": 1.0, "advantage": 0.5},
]
SFT_ROWS = [
    {"prompt": "s b", "output": "ccdd", "reward": 1.0, "advantage": 0.0, "kind": "sft"},
    {"prompt": "s c long prompt", "output": "abc abc abc abc", "reward": 1.0, "advantage": 0.0, "kind": "sft"},
]


def make_head(path: Path) -> Path:
    text = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2, head_dim=16)
    text.update(linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=256, eos_token_id=2, dtype="float32")
    vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32)
    config = transformers.Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63)
    torch.manual_seed(0)
    transformers.Qwen3_5ForConditionalGeneration(config).save_pretrained(path)
    words = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "Ġ", "Ċ", *string.ascii_lowercase]
    special = [dict(id=i, content=words[i], single_word=False, lstrip=False, rstrip=False, normalized=False, special=True) for i in range(3)]
    model = dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="", end_of_word_suffix="", fuse_unk=False, byte_fallback=False, vocab={w: i for i, w in enumerate(words)}, merges=[])
    byte = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True)
    (path / "tokenizer.json").write_text(json.dumps(dict(version="1.0", truncation=None, padding=None, added_tokens=special, normalizer=None, pre_tokenizer=byte, post_processor=None, decoder=byte, model=model)))
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>"}))
    (path / "chat_template.jinja").write_text(TEMPLATE)
    return path


def base_recipe(**changes) -> Recipe:
    return Recipe(**({"rank": 4, "alpha": 8.0, "steps": 2, "lora_lr": 1e-3} | changes))


def legacy_job(head: Path, rows=GRPO_ROWS, seed: int = 7, **changes) -> dict:
    return {"base_dir": str(head), "base_hash": "b" * 64, "dtype": "float32", "recipe": base_recipe(**changes).to_dict(), "seed": seed, "rows": json.loads(json.dumps(rows))}


def staged_job(head: Path, seed: int = 7, top=None, stage_changes=({}, {})) -> dict:
    """Stage 0: GRPO and SFT mixed; stage 1: GRPO only. ``top`` and each stage's changes are recipe values."""
    top = dict(top or {})
    rows = [[{**row, "kind": "grpo"} for row in GRPO_ROWS] + SFT_ROWS, [{**row, "kind": "grpo"} for row in GRPO_ROWS[:5]]]
    stages = [{"recipe": base_recipe(**(top | dict(changes))).to_dict(), "rows": json.loads(json.dumps(stage_rows))}
              for changes, stage_rows in zip(stage_changes, rows)]
    return {"base_dir": str(head), "base_hash": "b" * 64, "dtype": "float32", "recipe": base_recipe(**top).to_dict(), "seed": seed, "stages": stages}


def default_jobs(head: Path) -> dict[str, dict]:
    """The fixed default jobs: legacy one update per step, legacy minibatches, and staged v4 with SFT."""
    return {
        "legacy": legacy_job(head),
        "minibatches": legacy_job(head, minibatches=3),
        "staged": staged_job(head, stage_changes=({"minibatches": 2, "sft_weight": 0.5}, {})),
    }


def run_hashes(head: Path, out: Path, jobs: dict[str, dict]) -> dict[str, dict]:
    hashes = {}
    for name, job in jobs.items():
        train_job.train(job, out / name, ["cpu"])
        hashes[name] = hash_tree(out / name)
    return hashes


if __name__ == "__main__":  # print the golden hashes of the default jobs: run on the base commit
    import sys
    import tempfile
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        head = make_head(Path(tmp) / "head")
        print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__,
                          "hashes": run_hashes(head, Path(tmp) / "out", default_jobs(head))}, sort_keys=True))
    sys.exit(0)
