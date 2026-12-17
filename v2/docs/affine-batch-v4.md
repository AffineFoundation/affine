# `affine-batch-v4`

`affine-batch-v4` trains one LoRA through ordered GRPO and/or supervised fine-tuning (SFT) stages.

## File shape

The top-level keys are `version`, `hotkey`, `stages`, and optional `train`.

- `version` is `affine-batch-v4`; `hotkey` is the submitting hotkey.
- `stages` contains 1–5 stages. Each stage has optional `train`, plus `groups` and/or `sft`.
- `groups` has the same GRPO shape as earlier formats. SFT rows have exactly `prompt` and `output`.
- Optional top-level `train` supplies defaults. A stage's `train` overrides the supported values for that stage.

`steps` means epochs (full passes) over that stage, not optimizer-update counts. The allowed range is 1–64. Minibatches are accepted up to the live published high (2000 on the contract at 2026-11-29 UTC); reread `https://affine.io/mining.json` before choosing a value. `sft_weight` may be set from 0 to 1 when its miner bound is published.

The file cost is:

```text
sum over stages of steps * (grpo_tokens + sft_tokens) + grpo_tokens
```

The final GRPO-token term is the `q_old` rescoring pass. SFT tokens have no `q_old` pass.

Every SFT prompt must be known to the official grader, and its output must have official reward exactly 1.

## Examples

- [Multi-step GRPO](../examples/affine-batch-v4-multistep-grpo.json): one GRPO stage with `train.steps = 8` and mixed-reward groups.
- [SFT followed by GRPO](../examples/affine-batch-v4-sft-grpo.json): an official-verification SFT stage, then a GRPO stage.
- [Two-stage example](../examples/affine-batch-v4.json): top-level steps with stage overrides.

The placeholders describe the required shape; replace them with your own valid data. The format allows multi-step GRPO and SFT+GRPO. Recent crowns have often used a single GRPO step, which is also valid.

## Check a file

From the repository root:

```bash
python v2/miner/affine_miner.py check --mining-json https://affine.io/mining.json --hotkey <ss58> --tokenizer <cache> --grade batch.json
```

The check uses the live admission parser and official grader. It does not train your file or measure its KL gate.

## Live GPU code pin

The validator's published GPU code digest is `cac896e4b4c825522e57cdaa15406052f35de4074f068c6eb240f16a8db12e0b`.

After the operator tags the merge commit on `v2`, check out that exact code with:

```bash
git fetch origin tag v2-live-cac896e4
git switch --detach v2-live-cac896e4
```

Alternatively, `git switch v2` after this change merges gives the same GPU tree on the miner branch.

The live [llms.txt](https://affine.io/llms.txt) and [mining.json](https://affine.io/mining.json) are authoritative if this document disagrees with them.
