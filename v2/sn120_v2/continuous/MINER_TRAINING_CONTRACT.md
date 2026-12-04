# Miner training contract (`affine-train-v1`, continuous validator only)

This contract applies only to the continuous validator (`sn120_v2.continuous`).
Production admission, training and scoring are unchanged.

## The one-hour rule

Each seat gets one GPU and **60:00 of training wall time** (`train_wall_s`). The
clock starts when the base model and the miner's data and code are loaded:

- **stage**: the validator prepares the seat directories, the inputs and the
  pinned runtime. This does not count toward the hour.
- **load**: the sandbox starts and the miner's process loads the model. The
  clock starts when the process creates `/out/READY`, if that is within
  `load_cap_s` (300 s). Time spent loading before READY does not count toward
  the hour.
- **train**: if READY arrived on time, training runs until READY + `train_wall_s`.
  If READY takes longer than 300 s or never appears, the hour starts at 300 s
  and the load time already used counts toward `train_wall_s`, so the deadline
  is sandbox-start + `train_wall_s`. Stalling cannot buy extra GPU time.
  The deadline is written as a UTC unix time to `$AFFINE_DEADLINE_FILE`
  (`/run/affine/deadline`) when the clock starts.

When the deadline is reached, the validator sends SIGTERM to every process of
the seat. After `kill_grace_s` (10 s) it sends SIGKILL and kills the cgroup or
container. It then scores the **newest valid COMPLETE checkpoint**.

| outcome | when | result |
|---|---|---|
| `ok` | exit 0 before the deadline, and the newest COMPLETE checkpoint is valid | scored |
| `timeout_scored` | deadline reached, and at least one COMPLETE checkpoint is valid (newest valid wins) | scored |
| `timeout_no_adapter` | deadline reached with no COMPLETE checkpoint | seat fails |
| `crash` | nonzero exit, signal, OOM (cgroup `oom_kill` or a CUDA OOM in the log), or the `/out` disk limit, before the deadline | seat fails, **even if a checkpoint exists** |
| `invalid_adapter` | the checkpoint that would be scored fails a check below; or exit 0 with no COMPLETE checkpoint | seat fails |
| `infra` | the sandbox runtime failed before the entrypoint ran (jail status pipe), a runtime pin differs, or the trusted GPU probe (and, for docker 125–127, the docker-daemon check) reports a fault | not the miner's fault: the batch is re-queued, at most `max_infra_requeues` (2) times; the next infra-classed end fails the seat (`infra_limit`). The journal records `infra_requeues`. |

After any outcome other than `ok`, a trusted process probes the GPU outside
the sandbox (`nvidia-smi`, then a fresh CUDA allocation and a matmul). If the
probe fails, the outcome becomes `infra`.

After a clean exit, only the newest COMPLETE checkpoint counts. After a
timeout, the validator tries checkpoints from newest to oldest and scores the
first one that passes every check.

## The bundle

A submission is a tar file (plain or gzip). The continuous intake recognises
it by its content, not by its name. It holds `train.json` at its root:

```json
{"version": "affine-train-v1",
 "hotkey": "<the hotkey that owns the stored object>",
 "entrypoint": ["train.py", "--epochs", "1"],
 "data": ["data/rows.jsonl"]}
```

- `entrypoint` is either a script path inside the bundle followed by its
  arguments, or `["-m", "package.module", ...]`. It runs as
  `<pinned python> -s <entrypoint...>` with the working directory
  `/in/bundle`. A bundle cannot choose a Python interpreter, a shell or any
  flags.
- `data` lists bundle files that hold training prompts. The validator reads
  `.jsonl` and `.json` files: any object field named `prompt`, `question`,
  `problem`, `input` or `text`. It also reads `.txt` files, one prompt per
  non-empty line. These prompts drive two checks:
  - **Own-prompt exclusion**: a draw on one of your own prompts is voided for
    your seat only. The journal records only the number of excluded tasks.
  - **Anti-recitation gate**: a JSON row that also has an
    `output`, `completion`, `response`, `answer`, `solution`, `target` or
    `chosen` field is checked by the same recitation measure that production
    uses.
- Limits: `bundle_max_bytes` (512 MiB) for both the compressed file and the
  uncompressed total. Regular files and directories only. No symlinks,
  hardlinks, devices or FIFOs. No absolute paths, `..` or duplicate names.
  At most 65536 members, and `train.json` at most 1 MiB.
  A breach rejects the bundle (`BundleRejected`, a miner verdict) before any
  code runs.
- Files are extracted with modes 0644/0755. The bundle is read-only inside
  the sandbox.

## Inside the sandbox

Mounts:

| path | mode | content |
|---|---|---|
| `/model` | ro | the current head (bf16 safetensors, config, tokenizer) |
| `/in` | ro | `bundle/` (your files), `seed.json` |
| `/out` | rw | your checkpoints, `READY`; watched against `sandbox_disk_bytes` |
| `/tmp` | rw tmpfs | scratch (`HOME`, `TMPDIR`, Triton cache) |
| `/run/affine` | ro | `deadline` |
| `/opt/affine/lib` | ro | the validator's `sn120_v2` sources (on `PYTHONPATH`) |
| system | ro | `/usr`, `/lib*`, `/bin`, `/sbin` and the pinned Python environment |

The pinned Python environment is the validator's own venv, with torch,
transformers, peft, safetensors and numpy at pinned versions. You cannot
install packages. There is no network.

Environment (nothing else is passed in): `PATH`, `HOME`, `TMPDIR`,
`AFFINE_SEED`, `AFFINE_IN`, `AFFINE_OUT`, `AFFINE_MODEL`,
`AFFINE_DEADLINE_FILE`, `CUDA_VISIBLE_DEVICES` (`0`: your one GPU),
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`,
`PYTHONHASHSEED=0`, `PYTHONPATH`, `PYTHONDONTWRITEBYTECODE=1`,
`OMP_NUM_THREADS`, `TRITON_CACHE_DIR`.

**Seed**: the validator derives it from `train_seed` (round/batch scope, as in
production). You get it as `AFFINE_SEED` and as `/in/seed.json`
(`{"seed": n}`), and it is journaled.

Limits: 1 GPU; `sandbox_cpus` CPUs, `sandbox_mem_bytes` memory with no swap,
and `sandbox_pids` processes; `/out` and `/tmp` each up to
`sandbox_disk_bytes`. The process runs as uid/gid 65534 with no capabilities
and `no_new_privs`.

Output is captured to the validator's
`<state>/train-logs/<batch>-<seed>.log`, at most `train_log_max_bytes`
(64 MiB). If the output is longer, the head and the tail are kept.

## Checkpoint protocol

Write each checkpoint as:

1. `mkdir /out/ckpt/.tmp-<n>`
2. Write `adapter_config.json` and `adapter_model.safetensors` into it.
3. Write an empty `COMPLETE` file last.
4. `rename(/out/ckpt/.tmp-<n>, /out/ckpt/<n>)`

`<n>` is a positive decimal integer with no leading zeros. A larger `<n>` is
newer. `.tmp-*` directories, directories without `COMPLETE`, and symlinks are
ignored. Keep a few recent checkpoints and delete older ones yourself:
`/out` counts against the disk limit.

Validity rules. The validator checks every file without following symlinks,
and runs no pickle or miner code:

- `adapter_config.json` (≤ 64 KiB, JSON object):
  - `peft_type` must be `LORA`.
  - `r` must be in the published miner bound (8–64).
  - `lora_alpha` must be in its bound (8–128).
  - `target_modules` must be a non-empty list drawn from the published
    choices. It must not be a regex string.
  - `lora_dropout` must be 0.
  - Every PEFT option that would change the fold is refused if set:
    `use_dora`, `use_rslora`, `modules_to_save`, `rank_pattern`,
    `alpha_pattern`, `layers_to_transform`, `fan_in_fan_out`, `bias`,
    `lora_bias`, and the rest. Unknown keys are refused.
- `adapter_model.safetensors`:
  - The dtype is fp32, bf16 or fp16.
  - It has exactly one `lora_A` and one `lora_B` per base-model linear layer
    whose last name is in `target_modules`, named
    `base_model.model.<module path>.lora_{A,B}.weight`, with shapes
    `[r, in]` and `[out, r]` taken from the base model's own weights.
  - No other tensor, no gaps, and no trailing bytes are allowed.
  - Every value must be finite.
  - The update norm `alpha/r * ||B A||_F` (over all layers) must not exceed the
    `global_norm_cap` ceiling (6.0).

A checkpoint that passes is re-encoded: fp32 tensors in `safetensors` order,
plus a canonical `adapter_config.json`. This is the exact layout of
production's `LoRAArtifact`, with `train_report.json` added by the validator.
Only the re-encoded files are uploaded, merged and served. The artifact's
`recipe_id` is `digest({"miner_code": <bundle sha256>})`.

## The recipe trainer

A JSON batch file (`affine-batch-v1..v4`) is trained by the default recipe
trainer. It runs under the same sandbox and the same clock:
`python -m sn120_v2.continuous.recipe_entry` calls production
`sn120_v2.gpu.train_job.train` unchanged, with these differences:

- It writes `READY` once the head and the rows are loaded.
- It writes a checkpoint at most every `recipe_ckpt_min_interval_s` seconds.
  Each checkpoint applies the norm cap to its own copy of B, as `save` does.
- It writes the final adapter as the last checkpoint.

If the recipe trainer times out, the newest checkpoint is scored and its
`train_report.json` says `loss_unknown`. Production's rejection rules
(`BatchRejected`) and infra errors keep their production meaning.

For continuous admission only, `max_train_token_steps` is replaced by
`max_train_token_steps_override` (0 = no cap). The hour is the limit. The
`cont_inputs` journal record holds the override and both params hashes.
