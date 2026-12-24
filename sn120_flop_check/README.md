# Official SN120 FLOP budget checker

`tsarena/tsarena/budget.py` is an older estimator. It is **not** the check the
validator runs, and it undercounts: it can report a batch at about half the cap
when the validator counts it over the cap. Use this checker instead.

This package vendors the validator's admission check unchanged:
`_validator/sn120_epoch/flop_budget.py` (formula `qwen4-35b-a3b-v1`) and the
`sn120_v2` modules it calls are byte-for-byte copies of the files on the
validator. The cap is the validator's `MAX_BATCH_FLOPS = 270_000_000_000_000_000`.
`base_recipe_refjob.json` holds only the base recipe from the job template the
validator passes as `refjob_path`.

## Usage

From the repository root, with `torch`, `transformers` and `safetensors` installed
(the `v2` `gpu` extra, or the validator image):

```sh
python -m sn120_flop_check check batch.json --tokenizer <dir>
```

`<dir>` is a directory holding the Qwen/Qwen4-35B-A3B tokenizer files
(`tokenizer_config.json`, `tiktoken.model`, `tokenization_qwen4.py`, `encoding_qwen4.py`, `config.json`),
for example revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` of
`Qwen/Qwen4-35B-A3B` on Hugging Face, or a downloaded king/base directory.

It prints the total FLOPs and the percent of the 270,000,000,000,000,000 cap.
Exit status 0 means within the cap, 1 means over the cap (the validator rejects
the batch with "rejected by FLOP check"), 2 means the file could not be checked.
Add `--json` for the full validator result, including the per-pass token features.

## Test

```sh
python -m pytest sn120_flop_check/test_sn120_flop_check.py
```

Set `SN120_TOKENIZER_DIR` to the tokenizer directory. If the validator's own
source tree is available, set `SN120_VALIDATOR_FLOP_BUDGET` to its
`flop_budget.py` and `SN120_VALIDATOR_V2` to its `v2` directory; the test then
also runs the validator's module directly and requires the same FLOP count.
