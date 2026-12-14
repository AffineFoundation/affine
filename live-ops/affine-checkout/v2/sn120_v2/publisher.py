"""The publisher: llms.txt and mining.json, written together from one public snapshot.

llms.txt is the only text a miner or a miner's agent needs. mining.json is
its one machine-readable companion. Both are pure functions of the same
snapshot, and both carry the same ``snapshot_digest``, so a reader can tell
that the two files belong together.

Every number in the text comes from the ``Params`` in the snapshot. The
miner-settable bounds come from ``Recipe.miner_bounds`` and the object keys
from ``layout.py``. No cap, bound or key is typed here. The one exception is
``READ_LINKS``: the site pull job owns that file, and no module names it yet.
``REBUILD_COST`` is measured, and it shows only when the box keeps the folded
weight files (``head_chain`` in the snapshot).

``python -m sn120_v2.publisher check`` reads a published pair and fails when
llms.txt is not true to the params of mining.json (``check_pair``; the
operator's steps are in LLMS_CHECK.md).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import difflib
import inspect
import json
import math
import re
import shlex
import sys
import textwrap
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import layout
from .admission import CONTROL_TOKENS, FAULT_HOLD_S, FAULT_TRIES, FORMAT_V4, FORMATS, MIN_ROLLOUTS, NO_SIGNAL, RULES, STAGE_TRAIN_KEYS, TIME_LIMIT, TRAIN_COST, TRANSIENT
from .canonical import digest, sha256_hex, to_jsonable
from .envs.math_pool import ENV_ID, POOL_FILE, POOL_SHA256, POOL_V2_0_SHA256, Task, load_pool
from .errors import ConfigError, ContractError, InfraError, V2Error
from .gpu.batch import END_OF_TURN, MANDATE
from .gpu.evaluator import ServeSettings, chat_body, server_argv
from .gpu.trainer import LORA_FILES
from .headchain import FIXED_ORDER, MATMUL
from .irt import DRAW_RULE, MODEL, MASS_RULES, TASK_COLUMNS, draw_from_snapshot
from .journal import JOURNAL_FILE
from .judging import TIE_TOLERANCE, drop_margin
from .links import upload_entry
from .dedup import (
    STAGE_EXACT,
    STAGE_KING_EXACT,
    STAGE_KING_ROLLOUT,
    STAGE_LORA,
    STAGE_ROLLOUT,
)
from .pool_runtime import verify_public_pool_snapshot
from .params import (
    GENESIS_BASE_HASH,
    GENESIS_MODEL_REPO,
    GENESIS_MODEL_REVISION,
    OPTIONAL_TARGET_MODULES,
    TARGET_MODULE_NEEDS,
    TRAINER_OPTION_KEYS,
    MinerBound,
    Params,
    Recipe,
)
from .sprt import MISS_MAX as SPRT_MISS_MAX
from .sprt import after_rounds
from .sprt import screen_target as sprt_screen_target
from .state import REARM_MAX
from .public import CUT_ADDRESS, CUT_LOGIN, CUT_QUERY, CUT_SECRET, HISTORY_PREVIEW, NOT_JUDGED, NOT_VALID, QUEUE_PREVIEW, TEXT_LIMIT, VALID, WINNER_STATS_SCHEMA, enrich_winner_stats, validate_confirmation_stats, validate_winner_stats, winner_stats_from_snapshot
from .queue import SECONDS_PER_DAY
from .sampling import SEED_BITS
from .seams import ObjectStore
from .state import ABANDONED, load
from .types import CAP, DUPLICATE, ERROR, FAIL, NO_DECISION, NOT_RUN, NOT_SCORED, NOT_TRAINED, NULL_MODEL, NULL_UPDATE, PASS, SKIP, TIMED_OUT, HeadManifest, HeadVersion
from .worker import AT_THE_LEASE_S, LocalRunner

REPO = "https://github.com/AffineFoundation/affine"
# The site pull job (``v2/site/pull.py``, ``LINKS``) writes this file on the web host, under the public address. It
# is not a store key, and the publisher never writes it: it holds signed download links for the weight files of
# the current head. The pull is a command outside this package, so the path is typed here; a test compares the two.
READ_LINKS = "public/read_links.json"
# The local train-and-score tool. The publisher names it and does not import it: the module needs the GPU install.
REPLICATE_MODULE, REPLICATE_BACKEND, REPLICATE_DOC = "sn120_v2.replicate", "backend", "v2/REPLICATE.md"
# Sections of REPLICATE.md that llms.txt cites, by heading and GitHub anchor (tests/test_replicate_refs.py checks both).
REPLICATE_URL = f"{REPO}/blob/v2/{REPLICATE_DOC}"
REPLICATE_DRAW = f'REPLICATE.md section "7. Reconstruct the official gate draw" ({REPLICATE_URL}#7-reconstruct-the-official-gate-draw)'
REPLICATE_Z = (f'REPLICATE.md section "8. Why a local z overstates the official result" '
               f'({REPLICATE_URL}#8-why-a-local-z-overstates-the-official-result)')
# The rebuild tool needs the GPU install too, so the publisher names it and does not import it. A test compares the names.
REBUILD_MODULE, FOLD_IMPLEMENTATION_ENV = "sn120_v2.headfold", "SN120_FOLD_IMPLEMENTATION"
# What a rebuild of the launch model costs a reader. These numbers are measured on that model, not derived from the params.
REBUILD_COST = (
    "the first run downloads 37.6 GB, and a fold needs about 115 GB of free disk and about 2 GB of memory. One fold of a "
    "rank 64 LoRA with the kernel `fixed-order-v1` takes about 21 minutes on 4 CPU cores (calculated from the measured "
    "time of one weight shape). `--device cuda:0` runs the product on a GPU; that time is not measured."
)
LORA_TABLE = "<batches of the round>"  # what llms.txt prints for --max-loras
HOUR_S = 60 * 60  # a unit, not a limit: the limit is always params.train_time_budget_s
EXAMPLE_STEPS = 16  # the steps of the worked train-cost example


def train_time_rule(params: Params) -> str:
    """The training-time rule in one sentence, from ``params`` alone (worker.LocalRunner._train)."""
    budget = params.train_time_budget_s
    inside = "the hour" if budget == HOUR_S else f"those {show(budget / 60)} minutes"
    return (
        f"Your batch must finish training on a single B300 within {show(budget / 60)} minutes (counted from the start of the "
        f"lease) or it fails: the entry is charged, cannot win and is not paid (status `{TIMED_OUT}`). Everything inside "
        f"{inside} is up to you (data, steps, learning rate, batching, optimizer settings), within the stated format limits."
    )


def train_cost_example(params: Params) -> str:
    """Worked arithmetic for the train-cost rule, from the cap in ``params``; empty when there is no cap."""
    cap = params.max_train_token_steps
    if cap <= 0:
        return ""
    return (
        f"Worked example of the cap {cap:,}: with steps={EXAMPLE_STEPS} the token budget is {cap // EXAMPLE_STEPS:,} (integer floor). "
        "Official check --tokenizer rejects a large/long mixed-reward batch whose steps × kept trained tokens exceeds "
        "that cap, even if the same file would pass at default steps=1. Do not add long rollouts for KL margin without "
        "rechecking train_cost with your chosen steps."
    )


LOCAL_INSTALL = (
    "In a clean Python 3.12 venv, `python -m pip install -e './v2[gpu,envs,r2]'`. "
    "If an old torch pin conflicts, use a clean venv: `vllm==0.32.0` requires torch 2.13."
)
LOCAL_KL_DEFAULTS = "the first scored sample of each task (default `kl_rollouts` 128 and, with `kl_max_tokens=0`, the full completion)"
LOCAL_OPTIONS = ("--host", "--port")  # options of the vLLM server that llms.txt does not print: the local address of the box
# Two texts of modules that the publisher may not import: the training job needs torch and the grader needs sympy,
# and the publisher runs with the standard library alone. Each is typed here; a test compares it with its source.
OPTIMIZER = "adam, fresh per LoRA, betas 0.9/0.999, eps from recipe (default 1e-8), weight decay 0"  # gpu/train_job.py
GRADER_VERSION = "math-verify-0.9.0+lenient-v3"  # envs/math_grader.py
RETIRED_KING_Z_BAR = 1.5
# A measured planning example, not a guarantee of a miner's sample.
SAMPLING_GUIDANCE = ("With 2 rollouts per prompt, one official-head sample of 960 prompts produced 97 mixed-reward groups, a yield of about 10%; "
                     "plan on about 5–8 times as many prompts as the mixed-reward groups you need, and the file needs 80 mixed groups.")
# Measured on 2026-11-25 from the 103 scored entries in the 20 closed rounds
# of public mining.json history (every row had n_tasks=2000).
LOCAL_DELTA_SE = "A 100-task local delta has a standard error of about 5.3 percentage points, estimated from the public 2000-task SE scaled by √(n/100)."
SFT_SIZING_GUIDANCE = (
    "Start small: SFT is strong. Prefer a lower `sft_weight`, for example 0.1–0.3, and few SFT traces relative to "
    "GRPO rollouts. Measure `kl_tok` locally with `python -m sn120_v2.replicate run` and the arguments in section 10 before submission. "
    "One anonymized, unattributed public observation: 120 SFT traces + 80x2 GRPO at `sft_weight=1.0` produced "
    "`kl_tok=0.088` and −7 percentage points, versus GRPO-only +1.7 percentage points. This is only a caution "
    "that a large SFT term at weight 1.0 can move the policy too far, not a predicted result."
)
MERGED_EXPLANATION = (
    "Each candidate is tested as the merged model round_bf16(fp32 king master + your LoRA update), "
    "built with the same arithmetic as the install fold; the model that is tested is bit-for-bit the model that is installed. "
    "Before this change the LoRA was applied at serving time on top of the rounded bf16 king, which rounded most of a small update away."
)
# How often the box tries a training or a chunk of the scoring that fails for a reason of its own.
# The fixed cost of one update of a training (the Adam step, the sum of the gradients of the model copies, the copy of
# the weights back to them), in seconds. An estimate for a LoRA of rank 64. No run has measured it.
UPDATE_COST_S = 0.1
BOX_TRIES = inspect.signature(LocalRunner.__init__).parameters["attempts"].default
TRAIN_FORMATS = FORMATS[1:]  # the first format may not carry "train"
# Batch content and non-public store zones. A snapshot that holds one of these is refused.
# ``stages`` is also the name of public, constant v4 contract documentation below. Only state can carry a private
# stage plan; that documentation is added after the state has passed this fail-closed filter.
PRIVATE_KEYS = frozenset({"groups", "rollouts", "sft", "stages", "stage_count", "sft_count", "n_stages", "n_sft", "put_url", "put_headers"})
PRIVATE_ZONES = ("private/", "pending/")
OWN_KEYS = ("snapshot_digest", "contract")
# A presigned upload link signs these headers (``Presigner.presign_put``). An upload without them is refused.
UPLOAD_HEADERS = {"Content-Type": "application/octet-stream"}
ENTRY_COLUMNS = ("queue_pos", "uid", "hotkey", "batch_sha256", "status", "delta", "se", "z", "cap_rate")
# The order of ``public.snapshot``. mining.json is written with sorted keys, and llms.txt must be the same text from
# the snapshot and from the mining.json that was read back (``check_pair``). A key that is not named here comes
# after these, in sorted order.
ROUND_FIELDS = ("round_id", "head_version_id", "params_hash", "recipe_id", "round_seed", "irt_snapshot_id", "n_tasks", "opened_at", "closed_at")
ROUND_FIELDS += ("outcome", "seats", "skipped", "winner_uid", "reason", "null_pass_rate", "null_cap_rate")
QUEUE_COLUMNS = ("position", "uid", "hotkey", "registration_block", "file_valid", "file_verdict", "batch_sha256", "checked_at",
                 "front", "demoted", "held", "valid_ahead", "eta_rounds")
KING_COLUMNS = ("uid", "hotkey", "round_id", "head_version_id", "applied_at", "z")
DUPLICATE_MEMBER_COLUMNS = ("queue_pos", "uid", "hotkey", "batch_sha256", "stage", "similarity", "first_seen_unix")
DUPLICATE_STAGES = {
    STAGE_EXACT: "same batch sha256 as the keeper in this round",
    STAGE_ROLLOUT: "normalized rollout overlap with a keeper in this round",
    STAGE_KING_EXACT: "same batch sha256 as a past king in the payout window",
    STAGE_KING_ROLLOUT: "normalized rollout overlap with a past king in the payout window",
    STAGE_LORA: "LoRA update cosine with a keeper in this round",
}
PARAMS_HEADING = "Every parameter"  # the section whose table states each parameter; ``stated_params`` reads it back
RULE_CHANGELOG = (
    "## Rule changelog",
    "",
    "Date (UTC) / field / old → new. Dates identify shipped commits; the parameter table is the current contract.",
    "- 2026-11-24 / `min_kl_seq` + `min_kl_tok` / `min_kl_seq=10` → `min_kl_seq=0`, `min_kl_tok=0.0014` nats per token.",
    "- 2026-11-24 / `z_bar` + paired next-round confirmation / no z bar → crown and paid confirmation both require strict `z > 1`.",
    "- 2026-11-24 / squat trim / queue-rate-stretched wait → flat 6h cap (`squat_min_wait_s=10800`, `squat_age_factor=2`), retaining the zero-turn guard.",
    "- 2026-11-24 / confirming-round king + old-parent samples / inherited `1` → matched `2` per task (`null_samples_per_task=2`).",
    "- 2026-11-25 / `service` / phase alone → phase plus coarse public service state, reason and next-open estimate.",
    "- 2026-11-25 / local-delta measurement guidance / undocumented → a 100-task local delta has an SE of about 5.3 percentage points.",
    "- 2026-11-25 / per-round seating / the one-entry-per-round rule is hotkey-only; there is no coldkey seat limit.",
    "- 2026-11-25 / `z_bar` / `z_bar=1` → `z_bar=0.5`: crown needs strict `z > 0.5`, pending the paired next-round confirmation (fresh paired `z > 0.5`) before any payout.",
    "- 2026-11-25 / miner pool guidance / local `math_pool_v2_1.jsonl` presented as the pool → sample from the live official-active pool (`public/pool/summary.json` → `public/pool/active/<sha>.json`); reference generator defaults to it; `check` warns when most prompts are outside it.",
    "- 2026-11-25 / winner stats / canonical-only → byte-identical root `winner-stats.json` alias and optional per-crown fields derived only from crowned winners' public batches.",
    "- 2026-11-25 / miner walkthrough / scattered stale guidance → live-pool, reserve, checking, upload, confirmation and payout walkthrough in llms.txt and the miner quickstarts.",
    "- 2026-11-25 / miner-visible v4 edges / `check --grade` now uses the full verified live catalog including `gen:`; public params visibly show `max_stages` and the `sft_weight` default without changing hashes; older checkers name the upgrade command and `from_public_dict` tolerates future bounds; mining.json publication lag is shortened on the producer and at the end of site pull.",
    "- 2026-11-27 / `rotation_rule` / `info` → `info-guard` (`affine-pool-rotation-v3`): a candidate enters the active pool only with a recorded pool-quality guard PASS in the sealed public guard ledger; earlier rounds replay under their own rule versions.",
    "- 2026-12-04 / trainer options / none → optional `length_penalty`, `target_len`, `warmup_steps`, `lr_decay`, `min_lr_ratio` and `pack` in top-level or v4 stage `train`, each usable only while its MinerBound is published; at their defaults training is unchanged, and the validator-owned `pack_max_tokens` budget is not miner-settable.",
    "- 2026-12-05 / squat trim + back seats / a seat moved back stayed at the back after a valid file arrived, and one not-valid check could move it → at each round open a seat at the back with a valid file returns to its normal place by registration block; squat-trim moves an aged seat back only when its file is missing or stays not valid, never for a not-valid check of a file once judged valid under the same params.",
)

V4_RULE_CHANGELOG = (
    "- 2026-11-25 / `affine-batch-v4` / flat GRPO batches only → 1–`max_stages` ordered GRPO/SFT stages, official SFT verification and summed per-stage training cost.",
)
RULE_CHANGELOG += V4_RULE_CHANGELOG

Z_CROWN_RULE_CHANGELOG = (
    "- 2026-11-27 / `z_crown` / crown and confirmation shared `z_bar` (strict `z > 0.5`) → the crown uses `z_crown` (strict `z > 1.5` in the approved params); confirmation keeps `z_bar` (fresh paired `z > 0.5` and recorded crown-round `z > 0.5`); `confirm_next_round` stays on; existing params hashes are unchanged.",
)
RULE_CHANGELOG += Z_CROWN_RULE_CHANGELOG

GENERATOR_SIDELINED_URL = "https://affine.io/generator/sidelined.jsonl"
GENERATOR_GUIDE_URL = "https://affine.io/generator/generator-guide.md"
# The judge categories that make a Generator task broken (the pool quality guard's reject verdicts, lowercased).
GENERATOR_BROKEN_CATEGORIES = ("bad_key", "ambiguous", "ill_posed", "multi_answer", "format_mismatch",
                               "truncated", "needs_figure", "proof")
# mining.json `contract.generator_task_check`. Contract text only: it reads no params and changes no hash.
GENERATOR_TASK_CHECK = {
    "rule": "every scored Generator task gets deterministic checks; every task that passes the 2-6/8 king rule gets an LLM judge; if any task a miner submitted in an epoch is judged broken (wrong answer/logical error, or ambiguous/underspecified with no single answer, missing figure, multi-answer, ill-posed, format mismatch, proof, truncated), that miner's Generator score for that epoch is 0 and none of its tasks enter the pool",
    "broken_categories": list(GENERATOR_BROKEN_CATEGORIES),
    "published": "verdict category only, never reasoning or answers",
    "sidelined_ledger": GENERATOR_SIDELINED_URL,
    "guide": GENERATOR_GUIDE_URL,
}
# The llms.txt paragraph that states the same rule, in the `gen:` / Generator area.
GENERATOR_TASK_CHECK_LINES = (
    "- **Generator task check (mechanism 1):** every scored Generator task gets deterministic checks, and every task that",
    "  passes the 2-6/8 king rule also gets an LLM judge. If any task a miner submitted in an epoch is judged broken (wrong",
    "  answer or logical error; ambiguous or underspecified with no single answer; missing figure; multi-answer; ill-posed;",
    "  format mismatch; proof; truncated), that miner's Generator score for that epoch is 0 and none of its tasks enter the",
    f"  pool. Only the verdict category is published, never reasoning or answers: `{GENERATOR_SIDELINED_URL}`.",
    f"  Categories in `contract.generator_task_check.broken_categories`. Guide: `{GENERATOR_GUIDE_URL}`.",
)

GENERATOR_TASK_CHECK_CHANGELOG = (
    "- 2026-11-27 / Generator task check / unpublished → every scored Generator task gets deterministic checks and every task passing the 2-6/8 king rule gets an LLM judge; any task judged broken sets that miner's Generator score for the epoch to 0 and keeps all its tasks out of the pool; only the verdict category is published (`contract.generator_task_check`); params and params hashes are unchanged.",
)
RULE_CHANGELOG += GENERATOR_TASK_CHECK_CHANGELOG

RECITE_RULE = (
    "Anti-recitation: a batch whose training targets reproduce pool task text or reference answers (more than "
    "recite_max_share of target 10-grams found in active-pool task text, excluding the row's own prompt) cannot crown, "
    "and a pending crown whose batch fails this at confirmation fails confirmation unpaid."
)
MAX_KL_RULE = (
    "Behaviour KL ceiling: an entry whose measured KL vs head exceeds max_kl_tok nats/token cannot crown; "
    "a pending crown above it fails confirmation unpaid."
)
HEAD_REVERT_NOTE = (
    "Head reverts: the operator can make an earlier folded head the head again. `head_version_id` is then that "
    "head's own id; `reverts` in the head chain names each revert with its `reason` and the reverted-away heads. "
    "Paid kings are unchanged."
)
ANTI_RECITE_CHANGELOG = (
    "- 2026-11-27 / `recite_max_share` + `max_kl_tok` / no recitation check, no KL ceiling → " + RECITE_RULE + " "
    + MAX_KL_RULE + " Both are 0 (off) by default, so existing params hashes are unchanged. " + HEAD_REVERT_NOTE,
)
RULE_CHANGELOG += ANTI_RECITE_CHANGELOG


def crown_check_rules(params: Params) -> list[str]:
    """The one miner rule line for the anti-recitation check and the KL ceiling, with the configured values."""
    if params.recite_max_share <= 0 and params.max_kl_tok <= 0:
        return []
    value = lambda number: show(number) if number > 0 else "0, off"
    return [
        "Training targets must not reproduce other pool tasks' text or reference answers: more than recite_max_share "
        f"({value(params.recite_max_share)}) of target 10-grams matching active-pool task text (own prompt excluded) "
        f"blocks a crown. Per-token KL vs the head is capped at max_kl_tok ({value(params.max_kl_tok)}) nats/token."
    ]


ANCHOR_RULE_CHANGELOG = (
    "- 2026-11-27 / `anchor_n` easy-task anchors / none → with `anchor_n > 0` each round also scores a public, seeded sample of retired tasks the head solved (`anchor_*` params); an otherwise-eligible entry whose one-sided anchor z is below `-anchor_z_veto` cannot take the crown; anchors never count toward delta; `anchor_n=0` (the default) leaves rounds and params hashes unchanged.",
)
RULE_CHANGELOG += ANCHOR_RULE_CHANGELOG

MERGE_AFTER_CONFIRM_CHANGELOG = (
    "- 2026-11-28 / `merge_after_confirm` / A crown (z > z_crown) is not merged into the head until its LoRA passes a fresh paired re-test in the next round (z > z_bar). Until then miners train on and are judged against the unchanged head. A crown that fails confirmation is discarded and never touches the head; a legacy unconfirmed fold that fails is reverted. Only confirmed crowns are merged and paid.",
)
MERGE_AFTER_CONFIRM_EXPLANATION = (
    "A crown (z > z_crown) is not merged into the head until its LoRA passes a fresh paired re-test in the next round. "
    "Until then miners train on and are judged against the unchanged head. A crown that fails confirmation is discarded "
    "and never touches the head; a legacy unconfirmed fold that fails is reverted. Only confirmed crowns are merged and paid."
)


SPRT_CHANGELOG = (
    "- 2026-12-05: SPRT running score. Each entry keeps a running score over the rounds it plays (trained again on the king and scored on fresh tasks each round). It crowns when the score reaches the upper bound after at least 2 rounds, is dropped when it reaches the lower bound, and otherwise carries to the next round, taking one of up to 4 carried seats. On a crown the other carried entries restart against the new king. The crown pays immediately; there is no separate confirm round.",
)


IS_BETTER_CHANGELOG = (
    "- 2026-12-07: Is-better test. The running score now asks whether an entry is better than the king at all, instead of testing for a fixed 1-point gain. Evidence is the weighted average of the entry's paired deltas over the rounds it plays; it crowns when the evidence for better reaches the crown bound after at least 2 rounds and is dropped when the evidence for worse reaches the drop bound. Each entry gets at most 4 rounds of evidence, and an entry whose weighted edge is still below the early-drop cutoff after 2 rounds is dropped early. Entries carried at the switch keep their evidence. Carry seats, gates, restarts on a crown and immediate pay are unchanged; the false-crown rate is tuned to match the previous rule.",
)


QUEUE_DROP_CHANGELOG = (
    "- 2026-12-07: Queue drop at turn. Seats run in registration order; when a seat's turn comes and its batch file is missing or not valid, the seat is dropped and the next seat runs. At the switch, every waiting seat without a valid file was removed once. Seats are no longer moved to the back.",
)


EARLY_DROP_ROUND_1_CHANGELOG = (
    "- 2026-12-07: Early drop after round 1. An entry whose weighted edge is still below the early-drop cutoff after its first round is dropped then, instead of after 2 rounds. A crown still needs at least 2 rounds, each entry still gets at most 4 rounds, and the crown bound is retuned so the false-crown rate still matches the previous rule.",
)


SPRT_GO_LIVE = "2026-12-05T22:21:51Z"  # the first params with ``sprt_alpha`` took effect then; earlier crowns kept the old rule


# mining.json ``contract.crown_confirmation`` in SPRT mode: the key and ``enabled: false`` stay for existing readers; the
# current rule is ``contract.sprt``.
CROWN_CONFIRMATION_RETIRED = {
    "enabled": False,
    "retired": True,
    "retired_at": SPRT_GO_LIVE,
    "replaced_by": "contract.sprt",
    "note": f"the next-round confirmation rule applied only to crowns before {SPRT_GO_LIVE}; crowns are now paid at the crown (contract.sprt)",
}
CONFIRMATIONS_NOTE = f"history: crowns before {SPRT_GO_LIVE}, next-round confirmation rule; not the current rule"


def sprt_params_note(params: Params) -> str:
    """mining.json ``sprt.params_note``: which ``sprt_*`` defaults are left out of ``params`` and listed in ``sprt``."""
    keys = sprt_table_keys(params)
    names = [name for name in keys if getattr(params, name) == Params.__dataclass_fields__[name].default]
    return (f"the sprt_* parameters at their default ({', '.join(names)}) are omitted from mining.json params, so that params_hash "
            f"stays the same; their values are listed here ({', '.join(keys[name] for name in names)})")


def mixture_contract() -> dict[str, Any]:
    """mining.json ``contract.sprt`` under the is-better test (``sprt_test`` = mixture). The numbers are in the top-level
    ``sprt`` object."""
    return {
        "enabled": True,
        "since": SPRT_GO_LIVE,
        "rule": "sprt",
        "test": "mixture",
        "numbers": "the top-level sprt object of mining.json (test, alpha, beta, tau, shared_sd, crown_bound, drop_bound, max_rounds, futility_rounds, futility_edge, min_rounds, carry_cap, clip_z)",
        "payout": "immediate apply-and-pay of the crowned entry's LoRA of its crown round; no confirm round",
        "step": "w = 1 / (se**2 + sprt_shared_sd**2); I += w; Y += w * clip(d / se, -sprt_clip_z, sprt_clip_z) * se",
        "evidence": "a = 1 + sprt_tau**2 * I; M_plus = ln 2 - ln(a) / 2 + sprt_tau**2 * Y**2 / (2 * a) + ln Phi(sprt_tau * Y / sqrt(a)); M_minus = the same with -Y",
        "bounds": "crown_bound = ln(1 / sprt_alpha); drop_bound = ln(1 / sprt_beta); sprt_delta1 is not used",
        "crown_rule": "k >= sprt_min_rounds AND M_plus >= crown_bound; at most one per round: highest M_plus; ties: higher pooled delta, earlier first round, lower queue_pos",
        "drop_rule": "M_minus >= drop_bound; or k >= sprt_futility_rounds AND Y / I < sprt_futility_edge when sprt_futility_rounds is set; then k >= sprt_max_rounds when that is set",
        "order": "crown first; then the drop bound or the early drop; then the round limit; then the carry cap by M_plus",
        "carry_rule": "not crowned and not dropped: carried with I, Y and k, highest M_plus first, at most sprt_carry_cap; over the cap dropped",
        "restart_rule": "on a crown every other carried entry restarts at I = Y = 0, k = 0",
        "no_decision_max": SPRT_MISS_MAX,
        "public_carried_fields": ["uid", "first_round_id", "rounds", "score", "pooled_delta"],
        "score": "M_plus",
    }


def sprt_contract(params: Params | None = None) -> dict[str, Any]:
    """mining.json ``contract.sprt``: the live crown rule (SPRT running score, paid at the crown). The numbers are in the
    top-level ``sprt`` object."""
    if params is not None and params.sprt_mixture:
        return mixture_contract()
    return {
        "enabled": True,
        "since": SPRT_GO_LIVE,
        "rule": "sprt",
        "numbers": "the top-level sprt object of mining.json (alpha, beta, delta1, shared_sd, min_rounds, carry_cap, clip_z, A, B)",
        "payout": "immediate apply-and-pay of the crowned entry's LoRA of its crown round; no confirm round",
        "step": "S += (sprt_delta1 / (se**2 + sprt_shared_sd**2)) * (clip(d / se, -sprt_clip_z, sprt_clip_z) * se - sprt_delta1 / 2)",
        "bounds": "A = ln((1 - sprt_beta) / sprt_alpha) crowns; B = ln(sprt_beta / (1 - sprt_alpha)) drops",
        "crown_rule": "k >= sprt_min_rounds AND S >= A; at most one per round: highest S; ties: higher pooled delta, earlier first round, lower queue_pos",
        "carry_rule": "B < S and not crowned: carried with S and k, highest S first, at most sprt_carry_cap; over the cap dropped",
        "restart_rule": "on a crown every other carried entry restarts at S = 0, k = 0",
        "no_decision_max": SPRT_MISS_MAX,
        "public_carried_fields": ["uid", "first_round_id", "rounds", "score", "pooled_delta"],
    }


def rule_changelog(params: Params) -> tuple[str, ...]:
    """The rule changelog; the merge-after-confirmation and SPRT entries are listed only while that rule is on."""
    return (RULE_CHANGELOG + (MERGE_AFTER_CONFIRM_CHANGELOG if params.merge_after_confirm else ())
            + (SPRT_CHANGELOG if params.sprt else ()) + (IS_BETTER_CHANGELOG if params.sprt_mixture else ())
            + (QUEUE_DROP_CHANGELOG if params.queue_drop_at_turn else ())
            + (EARLY_DROP_ROUND_1_CHANGELOG if params.sprt_mixture and params.sprt_futility_rounds == 1 else ()))


def bound_name(params: Params) -> str:
    """The bound a crown must reach, in words: the Wald upper bound, or the crown bound of the is-better test."""
    return "the crown bound" if params.sprt_mixture else "the upper bound"


def mixture_rule_lines(params: Params) -> list[str]:
    """The is-better win rule (llms.txt section 6, ``sprt_test`` = mixture)."""
    cfg = params.sprt_config()
    limit = ("There is no limit on the rounds an entry may carry." if cfg.max_rounds is None else
             f"Each entry gets at most `sprt_max_rounds` = {cfg.max_rounds} round{'s' if cfg.max_rounds != 1 else ''} of evidence (rounds since its last restart); an "
             "entry that reaches that limit without a crown is dropped, unpaid.")
    early = [] if cfg.futility_rounds is None else [
        f"- Early drop: an entry whose weighted running edge Y / I is still below `sprt_futility_edge` = {show(cfg.futility_edge)}",
        f"  ({show(round(cfg.futility_edge * 100, 6))} pt) after `sprt_futility_rounds` = {cfg.futility_rounds} round{'s' if cfg.futility_rounds != 1 else ''} since its last restart is dropped early, unpaid.",
        f"  A crown still needs at least {cfg.min_rounds} round{'s' if cfg.min_rounds != 1 else ''}. Each round the crown is checked first; then the drop bound and",
        "  the early drop; then the round limit; then the carry cap.",
    ]
    return [
        "- Win rule, is-better test (`sprt_alpha` set, `sprt_test` = mixture): duplicates are removed first (the existing",
        "  dedup), and the round has one round-wide training seed. The cap-hit (`cap_hit_floor`/`cap_hit_margin`), cover,",
        "  full-draw and `min_scored_tasks` checks, the KL bounds, the anchor veto and the recite check apply in every round an",
        "  entry plays; an entry that fails one is dropped, unpaid, with a public reason. There is no z bar in this mode;",
        "  `z_bar`, `z_crown` and `z_field_bar` are not used.",
        "- The test asks whether an entry is better than the king at all. Every round the entry is trained again from its",
        "  frozen batch on the current king with that round's seed, and scored on that round's fresh draw. With its paired",
        f"  delta d and se against the king: z = clip(d / se, -{show(cfg.clip_z)}, +{show(cfg.clip_z)}) (`sprt_clip_z`), the clipped delta",
        f"  is z * se, and its weight is 1 / v with v = se^2 + `sprt_shared_sd`^2 = se^2 + {show(cfg.shared_sd)}^2 (a shared sd of",
        f"  {show(cfg.shared_sd * 100)} pt). The entry keeps I, the sum of the weights, and Y, the weighted sum of its clipped deltas, over",
        "  the rounds it plays; Y / I is the weighted average of its paired deltas. k counts the rounds it was scored in. An",
        "  entry needs se > 0.",
        f"- Evidence, with `sprt_tau` = {show(cfg.tau)} ({show(cfg.tau * 100)} pt) and a = 1 + tau^2 * I: the evidence for better is",
        "  M+ = ln 2 - ln(a) / 2 + tau^2 * Y^2 / (2a) + ln Phi(tau * Y / sqrt(a)), where Phi is the standard normal distribution",
        "  function; the evidence for worse M- is the same with -Y. M+ is the log of a likelihood ratio for \"better than the",
        "  king\" against \"not better\", averaged over gains of the size tau; it stays valid at every round, so looking each",
        "  round is allowed.",
        f"- Two bounds, from `sprt_alpha` = {show(cfg.alpha)} and `sprt_beta` = {show(cfg.beta)}: the crown bound ln(1 / alpha) =",
        f"  {cfg.crown_bound:.3f} and the drop bound ln(1 / beta) = {cfg.drop_bound:.3f}. `sprt_delta1` is not used by this test. In",
        "  simulation about 1.5 percent of entries with no gain crown, the same as under the previous rule.",
        f"- Crown: an entry with M+ at or above the crown bound after at least `sprt_min_rounds` = {cfg.min_rounds} round{'s' if cfg.min_rounds != 1 else ''} crowns. At",
        "  most one crown per round: the highest M+; ties go to the higher pooled delta, then the earlier first round, then the",
        "  earlier queue position. The crowned entry's LoRA of that round is applied and paid at once, with the existing",
        "  apply-and-pay path; there is no separate confirm round. Its LoRA and batch file are published then, never before.",
        "- Drop: an entry with M- at or above the drop bound is dropped, unpaid, and does not play again.",
        *early,
        f"- Carry: any other entry carries to the next round with I, Y and k kept. Carried entries take the first seats,",
        f"  highest M+ first, up to `sprt_carry_cap` = {cfg.carry_cap}; an entry over that cap is dropped, unpaid. New queue seats",
        "  fill the rest of `batch_cap`. A carried hotkey takes no queue seat and is not charged again. " + limit,
        "- Restart on a crown: when an entry crowns, every other entry that would carry restarts at I = Y = 0, k = 0 against",
        "  the new king.",
        "- A carried entry with no decision in a round for an infrastructure reason keeps I, Y and k; after 2 such rounds in a",
        "  row it is dropped, unpaid. A carried entry whose private pinned copy of its batch is missing or does not match its",
        "  sha256 is dropped, unpaid, with a public reason.",
        "- Entries carried when this test took over keep their evidence: I and Y are computed from their own rounds since their",
        "  last restart.",
        "- Public: `sprt` in mining.json has the numbers above and the carried entries (uid, first round, rounds, score = M+,",
        "  pooled delta); a round's `sprt` block has each entry's status and reason. A carried entry's batch file and LoRA",
        "  stay private. `contract.sprt` in mining.json states this rule (step, evidence, bounds, crown, drop, carry, restart,",
        "  payout) in machine-readable form; `contract.crown_confirmation` is a retired marker (`retired: true`) of the",
        f"  next-round confirmation rule, which applied only to crowns made before {SPRT_GO_LIVE}.",
    ]


def sprt_rule_lines(params: Params) -> list[str]:
    """The SPRT running-score win rule (llms.txt section 6)."""
    cfg = params.sprt_config()
    return [
        "- Win rule, SPRT running score (`sprt_alpha` set): duplicates are removed first (the existing dedup), and the round has",
        "  one round-wide training seed. The cap-hit (`cap_hit_floor`/`cap_hit_margin`), cover, full-draw and `min_scored_tasks`",
        "  checks, the KL bounds, the anchor veto and the recite check apply in every round an entry plays; an entry that fails",
        "  one is dropped, unpaid, with a public reason. There is no z bar in this mode; `z_bar`, `z_crown` and `z_field_bar` are",
        "  not used.",
        "- Each entry keeps a running score S over the rounds it plays. Every round it is trained again from its frozen batch on",
        "  the current king with that round's seed, and scored on that round's fresh draw. With its paired delta d and se against",
        f"  the king: z = clip(d / se, -{show(cfg.clip_z)}, +{show(cfg.clip_z)}) (`sprt_clip_z`), v = se^2 + `sprt_shared_sd`^2 =",
        f"  se^2 + {show(cfg.shared_sd)}^2, and S increases by (`sprt_delta1` / v) * (z * se - `sprt_delta1` / 2), with",
        f"  `sprt_delta1` = {show(cfg.delta1)}. k counts the rounds it was scored in. An entry needs se > 0.",
        f"- Two bounds, from `sprt_alpha` = {show(cfg.alpha)} and `sprt_beta` = {show(cfg.beta)}: the upper bound",
        f"  A = ln((1 - beta) / alpha) = {cfg.upper:.4f} and the lower bound B = ln(beta / (1 - alpha)) = {cfg.lower:.4f}.",
        f"- Crown: an entry with S >= A after at least `sprt_min_rounds` = {cfg.min_rounds} round{'s' if cfg.min_rounds != 1 else ''} crowns. At most one crown per",
        "  round: the highest S; ties go to the higher pooled delta, then the earlier first round, then the earlier queue",
        "  position. The crowned entry's LoRA of that round is applied and paid at once, with the existing apply-and-pay path;",
        "  there is no separate confirm round. Its LoRA and batch file are published then, never before.",
        "- Drop: an entry with S <= B is dropped, unpaid, and does not play again.",
        f"- Carry: any other entry (B < S, including S >= A with fewer than {cfg.min_rounds} round{'s' if cfg.min_rounds != 1 else ''}) carries to the next round with S",
        f"  and k kept. Carried entries take the first seats, highest S first, up to `sprt_carry_cap` = {cfg.carry_cap}; an entry",
        "  over that cap is dropped, unpaid. New queue seats fill the rest of `batch_cap`. A carried hotkey takes no queue seat",
        "  and is not charged again. " + ("There is no limit on the rounds an entry may carry." if cfg.max_rounds is None else
                                         f"An entry that reaches `sprt_max_rounds` = {cfg.max_rounds} round{'s' if cfg.max_rounds != 1 else ''} without a crown is dropped, unpaid."),
        "- Restart on a crown: when an entry crowns, every other entry that would carry restarts at S = 0, k = 0 against the new",
        "  king.",
        "- A carried entry with no decision in a round for an infrastructure reason keeps S and k; after 2 such rounds in a row it",
        "  is dropped, unpaid. A carried entry whose private pinned copy of its batch is missing or does not match its sha256 is",
        "  dropped, unpaid, with a public reason.",
        "- Public: `sprt` in mining.json has the numbers above and the carried entries (uid, first round, rounds, score, pooled",
        "  delta); a round's `sprt` block has each entry's status and reason. A carried entry's batch file and LoRA stay private.",
        "  `contract.sprt` in mining.json states this rule (step, bounds, crown, carry, restart, payout) in machine-readable",
        "  form; `contract.crown_confirmation` is a retired marker (`retired: true`) of the next-round confirmation rule, which",
        f"  applied only to crowns made before {SPRT_GO_LIVE}.",
    ]

RECIPE_NOTES = {
    "method": "GRPO on the LoRA weights only; the base weights are frozen",
    "steps": "epochs (full passes) over the batch or each v4 stage; each pass makes `minibatches` updates",
    "minibatches": "updates in each pass; 1 = one update from all rows of your batch or v4 stage",
    "sft_weight": "multiplier of each v4 supervised trace's token-mean cross-entropy",
    "length_penalty": "length shaping of GRPO rewards in training only (formula below); off at the default",
    "target_len": "output tokens a GRPO rollout may have before `length_penalty` shapes its reward",
    "warmup_steps": "optimizer updates of linear warmup at the start of each optimizer (each v4 stage has its own); none at the default",
    "lr_decay": "learning-rate decay after warmup, per optimizer: constant, cosine or linear",
    "min_lr_ratio": "decay floor as a share of `lora_lr`, reached at the last update of an optimizer",
    "pack": "on: run rows in length-sorted right-padded micro-batches; speed only, the same math within float tolerance",
    "pack_max_tokens": "validator-owned token budget of one packed micro-batch, padding counted; unset = `train_max_context_tokens`",
    "lora_lr": "learning rate of each update",
    "adam_eps": "epsilon of each Adam update; larger values damp small-gradient weights",
    "max_grad_norm": "gradient clip of each update; it does not cap the size of an update (the training procedure, below)",
    "global_norm_cap": "cap on the norm of the whole adapter update, for a file that sets none; none = no cap",
    "group_size": "rollouts per GRPO group; 0 = the groups of your file",
    "sample_temperature": "temperature your rollouts were sampled at",
    "rank": "LoRA rank",
    "alpha": "LoRA scale",
    "dropout": "LoRA dropout",
    "target_modules": "layers that get an adapter",
    "ppo_clip": "the probability ratio (trained policy / head) of a token is clipped to 1 +- this value",
    "dual_clip": "a rollout with a negative advantage: its loss per token is at most this many times its advantage",
    "kl": "KL term; 0 = off",
    "support_top_k": "the policy-gradient term uses only tokens the head could sample (top-k, then top-p)",
    "support_top_p": "top-p of that support",
    "derail_window": "a rollout that hit the cap, with a negative advantage: window of the derail test, in tokens",
    "derail_threshold": "the derail point is the first token where the mean log-probability of the window is below this",
    "derail_tail": "tokens later than this many after the derail point do not train",
    "train_max_output_tokens": "training reads at most this many output tokens of a rollout; it is not the scoring cap",
    "train_max_context_tokens": "training reads at most this many prompt + output tokens of a rollout",
    "code_digest": "sha256 of the training code",
    "image_digests": "worker images that may train and score",
}


# SPRT mode: the parameter table states every ``sprt_*`` value (the defaults are left out of mining.json ``params``,
# so the ``params_hash`` stays; the ``sprt`` object of mining.json has all of them), and marks the parameters of the
# rule before SPRT as not used. ``check_pair`` reads the same rows back.
SPRT_TABLE_KEYS = {"sprt_alpha": "alpha", "sprt_beta": "beta", "sprt_delta1": "delta1", "sprt_shared_sd": "shared_sd",
                   "sprt_min_rounds": "min_rounds", "sprt_carry_cap": "carry_cap", "sprt_clip_z": "clip_z"}
MIXTURE_TABLE_KEYS = {**SPRT_TABLE_KEYS, "sprt_test": "test", "sprt_tau": "tau", "sprt_max_rounds": "max_rounds",
                      "sprt_futility_rounds": "futility_rounds", "sprt_futility_edge": "futility_edge"}
NOT_USED_UNDER_MIXTURE = "(not used by the is-better test)"
SPRT_NOT_USED = ("z_bar", "z_field_bar", "z_crown", "confirm_next_round", "merge_after_confirm")
NOT_USED_UNDER_SPRT = "(not used under SPRT)"


def sprt_table_keys(params: Params) -> dict[str, str]:
    """The ``sprt_*`` rows of the parameter table and their key in the ``sprt`` object of mining.json."""
    return MIXTURE_TABLE_KEYS if params.sprt_mixture else SPRT_TABLE_KEYS


def table_params(params: Params, sprt_block: Any = None) -> list[tuple[str, Any]]:
    """The rows of the table "Every parameter": (name, value) in field order.

    With SPRT off this is the params of mining.json minus the fields left out at their default. In SPRT mode every
    ``sprt_*`` field is a row with its effective value (from ``sprt_block``, the ``sprt`` object of mining.json, when
    it has the value), and each parameter of ``SPRT_NOT_USED`` that is a row says so after its value."""
    rows, keys = [], sprt_table_keys(params)
    for f in dataclasses.fields(params):
        name, value = f.name, getattr(params, f.name)
        if name.startswith("_") or name == "recipe" or (name.startswith("anchor_") and params.anchor_n == 0):
            continue
        left_out = name in Params.LEFT_OUT_AT_DEFAULT and (name == "null_samples_per_task" or name == "min_kl_tok" or name.startswith("rotation_") or name == "confirm_next_round" or name == "merge_after_confirm" or name == "z_crown" or name.startswith("sprt_") or name in ("recite_max_share", "max_kl_tok")) and value == f.default
        if params.sprt and name in keys:
            if isinstance(sprt_block, Mapping) and keys[name] in sprt_block:
                value = sprt_block[keys[name]]
        elif left_out:
            continue
        if params.sprt and name in SPRT_NOT_USED:
            value = f"{show(value)} {NOT_USED_UNDER_SPRT}"
        if params.sprt_mixture and name == "sprt_delta1":
            value = f"{show(value)} {NOT_USED_UNDER_MIXTURE}"
        rows.append((name, value))
    return rows


def crown_name(params: Params) -> str:
    """The name of the bar a crown must clear: ``z_crown`` when set, else the shared ``z_bar``."""
    return "`z_crown`" if params.z_crown is not None else "`z_bar`"


def show(value: Any) -> str:
    """One value as text for a miner."""
    if value is None or value == "" or value == [] or value == ():
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(show(item) for item in value)
    return str(value)


def duration(seconds: float) -> str:
    """A time for a miner: in days when it is a whole number of days, in seconds when it is not."""
    days, rest = divmod(seconds, SECONDS_PER_DAY)
    if days >= 1 and rest == 0:
        return f"{int(days)} day" if days == 1 else f"{int(days)} days"
    return f"{int(seconds) if seconds == int(seconds) else seconds} s"


def utc(seconds: Any) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(seconds)) if isinstance(seconds, int) and seconds > 0 else "unknown"


def table(columns: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    return lines + ["| " + " | ".join(show(cell) for cell in row) + " |" for row in rows]


def in_order(keys: Iterable[str], first: Sequence[str]) -> list[str]:
    """The keys of a row in the order of ``first``, then every other key in sorted order."""
    found = set(keys)
    return [key for key in first if key in found] + sorted(found - set(first))


def rows_table(rows: Sequence[Mapping[str, Any]], first: Sequence[str]) -> list[str]:
    columns = in_order(rows[0], first)
    return table(columns, ([row.get(column) for column in columns] for row in rows))


def reflow(lines: Iterable[str], width: int = 112) -> list[str]:
    """Join each paragraph and each list item, then wrap it. Headings, tables and code blocks stay as they are."""
    out: list[str] = []
    block: list[str] = []
    fenced = False
    for line in [*lines, ""]:
        fixed = fenced or not line or line.startswith(("|", "#", "```"))
        fenced ^= line.startswith("```")
        if block and (fixed or line.startswith("- ")):
            indent = "  " if block[0].startswith("- ") else ""
            # A lone operator stays on the line of the word before it: a line that starts with "- " reads as a new item.
            text = re.sub(r" (?=[-+*/=<>x] )", "\xa0", " ".join(part.strip() for part in block))
            wrapped = textwrap.wrap(text, width, subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)
            out += [part.replace("\xa0", " ") for part in wrapped]
            block = []
        (out if fixed else block).append(line)
    return out[:-1]


def bound_text(bound: MinerBound) -> str:
    """The allowed values of one miner-settable field, in words."""
    if bound.choices and bound.scalar:
        return "one of: " + ", ".join(bound.choices)
    if bound.choices:
        needs = [f"; a list with {name} must hold {needed} too" for name, needed in TARGET_MODULE_NEEDS if name in bound.choices]
        return "a list: a non-empty subset of " + ", ".join(bound.choices) + "".join(needs)
    kind = "a whole number" if bound.integer else "a number"
    return f"{kind} from {bound.low:g} to {bound.high:g}, both ends included"


def miner_settable(recipe: Recipe) -> list[dict[str, Any]]:
    """One row per field a miner may set under ``train``. ``Recipe.miner_bounds`` is the only source."""
    return [
        bound.to_dict() | {"default": to_jsonable(getattr(recipe, bound.key)), "allowed": bound_text(bound)}
        for bound in recipe.miner_bounds
    ]


def object_keys() -> dict[str, str]:
    """Where each public object is. UPPER-CASE parts are ids to fill in."""
    return {
        "llms_txt": layout.LLMS_TXT,
        "mining_json": layout.MINING_JSON,
        "winner_stats": layout.WINNER_STATS,
        "confirmation_stats": layout.CONFIRMATION_STATS,
        "current_head": layout.CURRENT,
        "head_manifest": layout.head_manifest("VERSION_ID"),
        "base_file": layout.public_base_prefix("BASE_HASH") + "/FILE",
        "master_file": layout.public_master_prefix("MASTER_DIGEST") + "/FILE",
        "lora_file": layout.public_lora_prefix("LORA_HASH") + "/FILE",
        "round_file": layout.round_file("ROUND_ID"),
        "winner_batch": layout.winner_batch("ROUND_ID"),
        "irt_snapshot": layout.irt_snapshot("SNAPSHOT_ID"),
    }


def kl_rule(params: Params) -> str:
    if not params.kl_floor_on:
        return "measured KL gate off"
    rules = []
    if params.min_kl_seq > 0:
        cap = f" at the first {params.kl_max_tokens} completion tokens" if params.kl_max_tokens else ""
        rules.append(
            f"Your LoRA must change the model: the mean KL(new||head){cap} over {params.kl_rollouts} of its own eval rollouts "
            f"must be at least {show(params.min_kl_seq)} nats per sequence, else the entry is a charged null_update."
        )
    if params.min_kl_tok > 0:
        scope = f"the first {params.kl_max_tokens} completion tokens" if params.kl_max_tokens else "the full completion"
        rules.append(
            f"KL(new||head) summed over {scope} of each of the kl_k sampled rollouts, divided by the total number of those tokens "
            f"(the published kl_tok), must be at least {show(params.min_kl_tok)} nats per token, else the entry is a charged null_update."
        )
    if not rules:
        rules.append("KL(new||head) per token (the published kl_tok) is measured for the max_kl_tok ceiling.")
    return " ".join(rules) + " The public round output publishes every entry's kl_seq, kl_seq_se, kl_tok, kl_k and kl_tokens."


TRAINER_OPTION_RULES = {
    "where": "top-level train or a v4 stage train; each stage has a fresh Adam, so the schedule and the length shaping are per stage",
    "usable": "a key is usable only while its MinerBound is published in miner_settable",
    "length_shaping": (
        "shaped = reward - length_penalty * max(0, L - target_len) / target_len, applied to GRPO rewards before group "
        "advantages, in training only; L = output tokens as tokenized for training, before any training cut; the scorer "
        "is unchanged; admission's signal and trainable-row checks use the official rewards; SFT rows are not shaped"
    ),
    "lr_schedule": (
        "per optimizer, total updates = steps * min(minibatches, active rows); warmup update u < warmup_steps uses "
        "lora_lr * (u + 1) / warmup_steps; the remaining D updates decay to floor = lora_lr * min_lr_ratio at the last, "
        "with p = k / (D - 1): linear lora_lr - (lora_lr - floor) * p, cosine floor + (lora_lr - floor) * (1 + cos(pi p)) / 2, "
        "constant lora_lr; one remaining update uses lora_lr"
    ),
    "pack": (
        "speed only: the same math within float tolerance, and 0 reproduces the unpacked path exactly; 1 runs "
        "length-sorted right-padded micro-batches, exact by causality, of at most pack_max_tokens tokens each, padding counted"
    ),
    "pack_max_tokens_rule": "validator-owned, not miner-settable; 0 = train_max_context_tokens",
    "sft": "the SFT mix is unchanged",
}


def trainer_options_contract(params: Params) -> dict[str, Any]:
    """The trainer options in machine-readable form: the rules, the recipe defaults and which keys are published."""
    recipe = params.recipe
    return {
        "keys": list(TRAINER_OPTION_KEYS),
        "published": [key for key in TRAINER_OPTION_KEYS if recipe.bound(key) is not None],
        "defaults": {key: to_jsonable(getattr(recipe, key)) for key in TRAINER_OPTION_KEYS},
        "pack_max_tokens": recipe.pack_budget,
        **TRAINER_OPTION_RULES,
    }


def _trainer_option_lines(params: Params) -> list[str]:
    """What the trainer does with each published trainer option. A key with no published bound gets no bound text."""
    recipe = params.recipe
    published = [key for key in TRAINER_OPTION_KEYS if recipe.bound(key) is not None]
    if not published:
        return [
            "- Trainer options (" + ", ".join(f"`{key}`" for key in TRAINER_OPTION_KEYS) + ") are in the stage allowlist,",
            "  but this recipe publishes no MinerBound for them, so a file may not set them at either level.",
        ]

    def bound_of(key: str) -> str:
        return f"Allowed: {bound_text(recipe.bound(key))}. Default: {show(getattr(recipe, key))}."

    lines = [
        "- Trainer options. The keys " + ", ".join(f"`{key}`" for key in published) + " may go in top-level `train` or",
        "  in a v4 stage `train`. Each stage has a fresh Adam, so the schedule and the length shaping are per stage.",
        "  At their defaults the trainer runs exactly as without them. The SFT mix is unchanged.",
    ]
    if "length_penalty" in published or "target_len" in published:
        lines += [
            "- Length shaping (`length_penalty`, `target_len`): shaped = reward - `length_penalty` * max(0, L - `target_len`)",
            "  / `target_len`. L is the count of output tokens as tokenized for training, before any training cut. It is",
            "  applied to GRPO rewards before the group advantages, in training only. The scorer is unchanged, and",
            "  admission's signal and trainable-row checks use the official rewards. SFT rows are not shaped.",
        ]
        lines += [f"  `{key}`: {bound_of(key)}" for key in ("length_penalty", "target_len") if key in published]
    schedule = [key for key in ("warmup_steps", "lr_decay", "min_lr_ratio") if key in published]
    if schedule:
        lines += [
            "- Learning-rate schedule (`warmup_steps`, `lr_decay`, `min_lr_ratio`), for each optimizer: total updates =",
            "  `steps` * min(`minibatches`, active rows). Warmup: update u (from 0) below `warmup_steps` uses",
            "  `lora_lr` * (u + 1) / `warmup_steps`. Decay runs over the remaining D updates of that stage's optimizer and",
            "  reaches the floor `lora_lr` * `min_lr_ratio` at the last update, with p = k / (D - 1) for the k-th of them",
            "  (from 0). Linear: `lora_lr` - (`lora_lr` - floor) * p. Cosine: floor + (`lora_lr` - floor) * (1 + cos(pi p)) / 2.",
            "  Constant keeps `lora_lr`. One remaining update uses `lora_lr`.",
        ]
        lines += [f"  `{key}`: {bound_of(key)}" for key in schedule]
    if "pack" in published:
        lines += [
            "- `pack` changes speed only: the same math within float tolerance, and the default 0 reproduces the unpacked",
            "  path exactly. With 1 the trainer runs length-sorted right-padded micro-batches, exact by causality. The",
            f"  budget of one micro-batch is the validator-owned `pack_max_tokens` ({recipe.pack_budget} tokens, padding",
            "  counted; 0 means `train_max_context_tokens`). A miner may not set it.",
            f"  `pack`: {bound_of('pack')}",
        ]
    return lines


def contract(params: Params, public_url: str, links_url: str = "") -> dict[str, Any]:
    """The fixed rules in machine-readable form. Everything is derived from ``params`` and the two public addresses."""
    recipe = params.recipe
    doc = {
        "params_hash": params.params_hash,
        "recipe_id": params.recipe_id,
        "miner_settable": miner_settable(recipe),
        "batch_file": {
            "versions": list(FORMATS),
            "train_allowed_in": list(TRAIN_FORMATS),
            "v4": {
                "format": FORMAT_V4,
                "max_stages": params.max_stages,
                "top_level_keys": ["version", "hotkey", "stages", "train"],
                "stage_keys": ["train", "groups", "sft"],
                "stage_train_keys": sorted(STAGE_TRAIN_KEYS),
                "steps": "epochs (full passes) over the stage",
                "cost": "sum over stages of steps * (grpo_tokens + sft_tokens) + grpo_tokens",
                "sft": "official verification requires a known prompt with official reward exactly 1",
            },
            "forbidden_text": list(CONTROL_TOKENS),
            "private_object": layout.miner_object("HOTKEY"),
            "upload_headers": UPLOAD_HEADERS,
            "public_files": "crowned winners only; waiting and losing files, stage plans and counts stay private",
        },
        "training": {
            "steps": "epochs (full passes) over the batch or v4 stage, not gradient-update counts",
            "per_stage_cost": "sum over stages of steps * (grpo_tokens + sft_tokens) + grpo_tokens; each stage's resolved steps applies to its GRPO and SFT trained tokens, plus one GRPO q_old rescoring pass",
            "sft_weight": "token-mean cross-entropy multiplier; stage train may set it only when its opt-in MinerBound is published",
            "sft_official_verification": "each SFT prompt must be known to the official grader and its output must have official reward exactly 1",
            "stage_train_keys": sorted(STAGE_TRAIN_KEYS),
            "trainer_options": trainer_options_contract(params),
            "train_time_budget_s": params.train_time_budget_s,
            "train_time_counted_from": "the start of the lease",
            "train_timeout_status": TIMED_OUT,
            "train_time_rule": train_time_rule(params),
        },
        "training_time_floor": (
            None if params.train_tokens_per_s_floor <= 0 or params.max_train_token_steps <= 0 else {
                "enabled": True,
                "train_tokens_per_s_floor": params.train_tokens_per_s_floor,
                "minimum_seconds": math.ceil(params.max_train_token_steps / params.train_tokens_per_s_floor),
                "post_training_reserve_s": 600,
                "train_time_budget_s": params.train_time_budget_s,
            }
        ),
        "duplicate_policy": {
            "enabled": params.dedup_enabled,
            "stage_a": {
                "exact_batch_sha256": True,
                "rollout_overlap_min": params.dedup_rollout_overlap,
                "comparison": "intersection / min(size of each distinct normalized (prompt, output) set)",
                "normalize": "strip and collapse whitespace; ignore rewards",
                "past_kings": "current payout window",
            },
            "stage_b": {
                "metric": "cosine of scaled LoRA delta-W, computed from A and B without materializing delta-W",
                "shared_verified_train_seed_min": params.dedup_cos_shared_seed,
                "own_or_mixed_train_seed_min": params.dedup_cos_own_seed,
            },
            "priority": ["first_seen_unix", "queue_pos"],
            "dropped_status": DUPLICATE,
            "null_update_status": NULL_UPDATE,
            "min_signal_rollouts": "min_signal_rollouts; no implicit effective recipe.minibatches floor",
            "min_step_norm": params.min_step_norm,
            "min_kl_seq": params.min_kl_seq,
            "min_kl_tok": params.min_kl_tok,
            "kl_rollouts": params.kl_rollouts,
            "kl_max_tokens": params.kl_max_tokens,
            "kl_time_limit_s": params.kl_time_limit_s,
            "min_kl_seq_rule": kl_rule(params),
            "max_kl_tok": params.max_kl_tok,
            "max_kl_tok_rule": MAX_KL_RULE if params.max_kl_tok > 0 else "behaviour KL ceiling off",
            "recite_max_share": params.recite_max_share,
            "recite_rule": RECITE_RULE if params.recite_max_share > 0 else "anti-recitation check off",
            "kl_public_round_entry_fields": ["kl_seq", "kl_seq_se", "kl_tok", "kl_k", "kl_tokens"],
            "min_step_norm_rule": (
                "static global_norm_cap and stored step_norm must be at least min_step_norm"
                if params.min_step_norm > 0 else "no minimum norm; only a non-finite stored step_norm is null_update"
            ),
            "public_cluster_member_fields": list(DUPLICATE_MEMBER_COLUMNS),
            "stages": DUPLICATE_STAGES,
        },
        "outcome_codes": {"pass": PASS, "fail": FAIL, "token_cap": CAP, "infra_error": ERROR, "not_run": NOT_RUN},
        "crown_confirmation": {
            "enabled": params.confirm_next_round,
            "fresh_round": "crown round + 1",
            "comparison": "weighted mean of per-task differences (new-head sample mean - old-parent sample mean), with matched sample seeds; SE from paired differences of sample means",
            "tie_tolerance": TIE_TOLERANCE,
            "z_bar": params.z_bar if params.crown_gate == "argmax_symmetric" else 0.0,
            "confirm_rule": "delta > tie_tolerance" + (
                f" AND fresh paired z > z_bar ({show(params.z_bar)}) AND recorded crown-round z > z_bar ({show(params.z_bar)})"
                if params.crown_gate == "argmax_symmetric" and params.z_bar > 0 else
                "; exact ties and losses fail; SE and z are diagnostics only"
            ),
            "new_samples": params.null_samples,
            "parent_samples": params.null_samples,
            "new_head_null_samples": params.null_samples,
            "prior_winner_outcomes_used": False,
            "deferred_payout": True,
            "no_decision_unpaid": True,
            "training_prompt_exclusion": "map the pending crown's winner-batch prompts through task.batch_prompt(); skip unmapped prompts; exclude mapped task ids before the shared draw",
            "public_round_fields": ["parent_outcomes", "parent_error", "confirmation"],
            "confirmation_fields": ["parent_version_id", "pending_round_id", "pending_uid", "new_version_id", "delta", "se", "z", "new_pass_rate", "old_pass_rate", "new_head_pass_rate", "old_head_pass_rate", "n_tasks", "excluded_training_prompts", "confirmed", "paid", "payout_status", "reason"]
                + (["merged"] if params.merge_after_confirm else []),
            **({"merge_rule": "after_confirmation", "merge_explanation": MERGE_AFTER_CONFIRM_EXPLANATION,
                "no_decision_retest_max": REARM_MAX} if params.merge_after_confirm else {}),
        } if params.confirm_next_round else dict(CROWN_CONFIRMATION_RETIRED) if params.sprt else {
            "enabled": False, "payout": "historical immediate apply-and-pay; no parent slot or training-prompt exclusion"},
        **({"sprt": sprt_contract(params)} if params.sprt and not params.confirm_next_round else {}),
        "null_model": NULL_MODEL,
        "generator_task_check": copy.deepcopy(GENERATOR_TASK_CHECK),
        "public_url": public_url,
        "links_url": links_url,
        "upload": upload_entry(links_url) if links_url else None,
        "objects": object_keys() | ({"active_pool": layout.active_pool("ACTIVE_SHA"), "pool_rotation": layout.pool_rotation("ROUND_ID"),
            "retired_pool": layout.RETIRED_POOL, "reserve_manifest": layout.RESERVE_MANIFEST} if params.rotation_enabled else {}) | ({"pool_ranking": layout.pool_ranking("ROUND_ID"), "pool_summary": layout.POOL_SUMMARY} if params.rotation_rule in ("info", "info-guard") else {})
            | ({"pool_guard": layout.pool_guard("GUARD_SHA")} if params.rotation_rule == "info-guard" else {}),
        "read_links": READ_LINKS,
        "code": REPO + "/tree/v2/v2",
        **({"pool_rotation_doc": REPO + "/blob/v2/v2/POOL_ROTATION.md"} if params.rotation_enabled else {}),
    }
    if params.eval_merged:
        doc["candidate_evaluation"] = {
            "merged": True,
            "model": "round_bf16(fp32 king master + your LoRA update)",
            "tested_equals_installed": True,
            "arithmetic": "the install fold kernel named in the head chain; the final base manifest hash is checked before install",
            "explanation": MERGED_EXPLANATION,
        }
    return doc


def refuse_private(value: Any, where: str = "snapshot") -> None:
    """Fail closed on batch content, upload links and keys outside the public zone."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in PRIVATE_KEYS:
                raise ContractError(f"{where}.{key}: batch content and upload links are never published")
            refuse_private(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for position, item in enumerate(value):
            refuse_private(item, f"{where}[{position}]")
    elif isinstance(value, str) and value.startswith(PRIVATE_ZONES):
        raise ContractError(f"{where}: {value.split('/')[0]}/ objects are never published")


def mining_document(snapshot: Mapping[str, Any], public_url: str = "", links_url: str = "") -> dict[str, Any]:
    """mining.json: the snapshot of ``public.snapshot`` itself, plus its digest and the contract block."""
    clash = [key for key in OWN_KEYS if key in snapshot]
    if clash:
        raise ContractError(f"the snapshot may not use the publisher's keys {clash}")
    refuse_private(snapshot)
    plain = to_jsonable(snapshot)
    params = Params.from_dict(plain.get("params") or {})
    if not plain.get("head"):
        raise ContractError("the snapshot has no head")
    HeadManifest.from_dict(plain["head"])  # a head whose ids do not match its content is refused
    if params.sprt:  # two notes for readers, inside the digested content; SPRT off adds nothing
        plain["confirmations_note"] = CONFIRMATIONS_NOTE
        if isinstance(plain.get("sprt"), dict):
            plain["sprt"] = {**plain["sprt"], "params_note": sprt_params_note(params)}
    return {"snapshot_digest": digest(plain), **plain, "contract": contract(params, public_url, links_url)}


def head_now_document(manifest: HeadManifest, chain: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The small public head document. Only journal-derived head facts belong here."""
    head = manifest.head
    doc = {
        "schema": "sn120-head-now-v1",
        "round_id": head.round_id,
        "version_id": head.version_id,
        "parent_version_id": head.parent_version_id,
        "applied_at": head.applied_at,
        "folded": head.folded,
        "head": manifest.to_dict(),
    }
    if chain is not None:
        doc["head_chain"] = to_jsonable(chain)
    refuse_private(doc, "head-now")
    return doc


def head_now_preview(mining: Mapping[str, Any], manifest: HeadManifest) -> list[dict[str, Any]]:
    """Move the current head to the end of the existing bounded preview, without exposing round state."""
    head = manifest.head
    row = {"version_id": head.version_id, "round_id": head.round_id, "applied_at": head.applied_at, "folded": head.folded}
    rows = [dict(item) for item in mining.get("heads") or []]
    ids = [item.get("version_id") for item in rows]
    # A head already in the preview is a revert target (or the same head again): the rows after it left the head.
    previous = rows[:ids.index(head.version_id)] if head.version_id in ids else rows
    return [*previous, row][-HISTORY_PREVIEW:]


def _v4_recipe_lines(params: Params) -> list[str]:
    """The v4 stage recipe, distinct from the unchanged flat-batch rules."""
    if FORMAT_V4 not in FORMATS:
        return []
    settable = {row["key"] for row in miner_settable(params.recipe)}
    stage_keys = [f"`{key}`" for key in sorted(STAGE_TRAIN_KEYS)]
    usable = [f"`{key}`" for key in sorted(STAGE_TRAIN_KEYS & settable)]
    sft_bound = params.recipe.bound("sft_weight")
    sft_setting = (
        f"`sft_weight` is opt-in here: its published MinerBound allows {bound_text(sft_bound)}, with default {show(params.recipe.sft_weight)}. "
        "Set it in top-level `train`, or override it in a stage's `train`; 0 disables the SFT loss contribution."
        if sft_bound is not None else
        f"The recipe default is `sft_weight={show(params.recipe.sft_weight)}`. This recipe publishes no `sft_weight` MinerBound, "
        "so a miner may not set that key at either level until the bound is explicitly enabled."
    )
    return [
        "",
        f"### Ordered GRPO and SFT stages (`{FORMAT_V4}`)",
        "",
        f"- A v4 file has `stages`: an ordered list of 1 to {params.max_stages} stages (`max_stages`). Each stage has",
        "  optional `train`, plus `groups` and/or `sft` (at least one, non-empty when present). Stages train one LoRA",
        "  in order. Each stage resolves top-level `train`, then its own `train`, gets a fresh Adam state, and measures",
        "  GRPO's old policy and support again after all earlier stage updates. Every stage needs a trainable row:",
        "  nonzero-advantage GRPO or SFT with a positive `sft_weight`.",
        "- A stage's `train` allowlist is " + ", ".join(stage_keys) + ". Keys outside this list, including",
        "  `rank`, `alpha`, `target_modules`, `global_norm_cap` and `dropout`, belong at top level where their bounds",
        "  permit them, never in a stage. Every stage value must also have a published MinerBound; in this recipe the",
        "  usable stage keys are " + ", ".join(usable) + ". The trainer options (`length_penalty`, `target_len`,",
        "  `warmup_steps`, `lr_decay`, `min_lr_ratio`, `pack`) resolve per stage: each stage's fresh Adam starts its own",
        "  warmup and decay, and its own length shaping.",
        "- `steps` means epochs: full passes over that stage's trainable rows, not gradient-update counts. Each pass",
        "  has `minibatches` updates (fewer when fewer active rows train). Per-stage cost is",
        "  `steps * (grpo_tokens + sft_tokens) + grpo_tokens`; the added GRPO tokens are its q_old rescoring pass.",
        "  File cost is the sum of this value over all stages. The top-level `steps` supplies the default for a stage,",
        "  and the stage's `steps` replaces it for that stage only. SFT trained tokens count in the training passes,",
        "  but have no q_old pass.",
        "- SFT rows have exactly `prompt` and `output`, with no reward or rollouts. They train token-mean",
        "  cross-entropy, not GRPO advantage. Official verification requires a prompt known to the official grader",
        "  and an output whose official reward is exactly 1. A grader failure or time limit leaves the trace",
        "  unverified; an SFT output at the scoring cap or one that training token caps would cut is invalid.",
        f"- {sft_setting}",
        f"- {SFT_SIZING_GUIDANCE}",
        "- Only a crowned winner's batch file, including its stages and SFT rows, becomes public. Waiting and losing",
        "  seats reveal no batch content, stage counts, SFT counts, stage train values or SFT verification details.",
    ]


def _v4_example(params: Params) -> dict[str, Any]:
    recipe = params.recipe
    stage_train: dict[str, Any] = {"steps": recipe.steps}
    if recipe.bound("sft_weight") is not None:
        stage_train["sft_weight"] = recipe.sft_weight
    return {
        "version": FORMAT_V4,
        "hotkey": "<your hotkey ss58 address>",
        "stages": [{
            "train": stage_train,
            "groups": [{
                "prompt": "<official instruction of section 6>\n\n<problem text>",
                "rollouts": [
                    {"output": "<reasoning> \\boxed{<right answer>}", "reward": 1.0},
                    {"output": "<reasoning> \\boxed{<wrong answer>}", "reward": 0.0},
                ],
            }],
            "sft": [{"prompt": "<a known pool prompt>", "output": "<reasoning> \\boxed{<officially correct answer>}"}],
        }],
    }


def _v4_file_lines(params: Params) -> list[str]:
    if FORMAT_V4 not in FORMATS:
        return []
    return [
        "",
        f"### The `{FORMAT_V4}` file",
        "",
        "The same prompt/output token and control-text rules apply across all stages. Whole groups and SFT traces",
        "share the file-wide prompt and rollout caps in stage order; each SFT trace counts as one prompt and one",
        "rollout for those caps and for the public counts of a crowned winner. A v4 example:",
        "",
        "```json",
        json.dumps(_v4_example(params), indent=1),
        "```",
        "",
        "GRPO `groups` have the same shape as the flat example above. `sft` traces have exactly `prompt` and",
        "`output`. There is no miner-supplied SFT reward: the official grader must verify reward exactly 1 for a",
        "known prompt. Run the same `check --tokenizer ... --grade` command below; it checks every stage and trace.",
        "Only the crowned winner's exact batch file is published; waiting and losing seats expose no stage or SFT",
        "counts, content or train values.",
    ]


def _training_time_floor_lines(params: Params) -> list[str]:
    # With no cost cap there is nothing to reserve time for: the floor would be 0 seconds, so it is not shown.
    if params.train_tokens_per_s_floor <= 0 or params.max_train_token_steps <= 0:
        return []
    minimum = math.ceil(params.max_train_token_steps / params.train_tokens_per_s_floor)
    return [
        f"- Training-time floor enabled: `train_tokens_per_s_floor={params.train_tokens_per_s_floor}` reserves at least",
        f"  ceil(max_train_token_steps / train_tokens_per_s_floor) = {minimum} seconds plus 600 seconds of post-training",
        f"  reserve. The configured training budget is {params.train_time_budget_s} seconds. This is a validator",
        "  scheduling/reservation floor, not a throughput requirement for miners and not a different token-step cap.",
    ]


def _recipe_lines(params: Params) -> list[str]:
    recipe, recipe_id = params.recipe, params.recipe_id
    cap, cap_bound = recipe.global_norm_cap, recipe.bound("global_norm_cap")
    cap_now = "This recipe has none: there is no cap." if cap is None else f"It is {show(cap)} now."
    cap_yours = (
        f"`train.global_norm_cap` sets the cap of your LoRA, from {show(cap_bound.low)} to {show(cap_bound.high)}."
        if cap_bound is not None
        else "A file may not set a cap of its own now."
    )
    if cap_bound is not None:
        if params.min_step_norm > 0:
            cap_yours += (
                f" Values below {show(params.min_step_norm)} are invalid (`{NULL_UPDATE}`, section 5) even when the generic lower"
                " bound is smaller."
            )
        else:
            cap_yours += " There is no minimum norm, so every valid nonnegative cap passes this static floor check."
    fields = [f.name for f in dataclasses.fields(recipe) if f.name != "miner_bounds"]
    rows = [(f"`{name}`", getattr(recipe, name), RECIPE_NOTES.get(name, "see the training code")) for name in fields]
    settable = [(f"`train.{row['key']}`", row["default"], row["allowed"]) for row in miner_settable(recipe)]
    targets = recipe.bound("target_modules")
    offered = [name for name in OPTIONAL_TARGET_MODULES if targets is not None and name in targets.choices]
    optional_targets = [
        f"- `target_modules`: the default is {show(recipe.target_modules)}. You may also name {show([f'`{name}`' for name in offered])}:",
        "  projections of the linear-attention layers of the head. The trainer handles each of them as it handles the",
        "  other names: every linear layer with that name gets an adapter (the training procedure, below). `in_proj_a`",
        "  and `in_proj_b` are not choices.",
    ]
    for name, needed in TARGET_MODULE_NEEDS:
        if name in offered:
            optional_targets += [
                f"- A list with `{name}` must hold `{needed}` too. The server that scores your LoRA holds these two layers as",
                f"  one layer, and it does not load an adapter for `{name}` alone. A list with `{name}` and no `{needed}`",
                f"  makes the whole file invalid. `{needed}` without `{name}` is allowed.",
            ]
    pinned = [
        "- `code_digest` is the id of the file set `sn120_v2/gpu/*.py` (section 9). The box refuses to train or score",
        "  when its own files have another id. `python -m sn120_v2.gpu.plan` prints the `code_digest` of your copy of",
        "  the code.",
    ] if recipe.code_digest else []
    return [
        f"## 2. The training recipe (recipe_id `{recipe_id}`)",
        "",
        "The validator trains one LoRA from head M for each admitted batch. It runs the same code and the same recipe",
        "for every batch. Your batch is the only training data. A batch made against an older head is trained on the",
        "current head. `recipe_id` is the sha256 of the canonical JSON (sorted keys, no spaces) of the recipe object in",
        "mining.json (`params.recipe`). A new recipe gets a new id, and it is shown here before the next round starts.",
        "The canonical hashed/stored object omits `minibatches` while the value is 1, `adam_eps` while it is the",
        "default 1e-8, `sft_weight` while it is the default 1, and the trainer options `length_penalty`, `target_len`,",
        "`warmup_steps`, `lr_decay`, `min_lr_ratio`, `pack` and `pack_max_tokens` while each is at its default. The",
        "public snapshot visibly includes the effective `sft_weight` and `max_stages` defaults and the default of each",
        "published trainer option; decoding it restores the same canonical object and hashes.",
        "",
        *table(("field", "value", "meaning"), rows),
        "",
        f"- Training code: `sn120_v2/gpu/` in {REPO}/tree/v2/v2 (sha256 `{show(recipe.code_digest)}`).",
        *pinned,
        "- Validator training uses exactly the stored `prompt` field of each batch row. Sampling context such as a",
        "  separate system message is not kept unless it was written into that stored `prompt` field. For a pool task",
        "  the recommended stored-prompt template is the official instruction of section 6 (`MANDATE`), a blank line,",
        "  then the problem, both in that one `prompt` field, as recent crowned kings do. Official form:",
        '  `MathPool.task.batch_prompt()` = `MANDATE + "\\n\\n" + problem`. For chat rendering, a leading official',
        "  instruction + blank line is stripped first if present. The trainer renders system = the official instruction,",
        "  user = the problem, then applies the head's chat template with `add_generation_prompt=True` and",
        "  `enable_thinking=True`. It does not apply that template directly to the raw stored `prompt` as one message.",
        "",
        "### What you may set",
        "",
        "You may set only these fields, in the `train` object of your file. Each one replaces the recipe value above",
        "for your LoRA only.",
        "",
        *table(("key", "default", "allowed"), settable),
        "",
        "- The bounds are part of the recipe: a change of a bound gives a new `recipe_id`.",
        *textwrap.wrap("- " + train_time_rule(params), width=118, subsequent_indent="  "),
        "- `decided` means the bound is frozen into `recipe_id`, not that you cannot set the value. You may still set",
        "  `minibatches`, `rank`, `global_norm_cap` and every other field anywhere in its published range above. These",
        "  bounds, not the decided flag alone, are the authority. A bound not yet frozen still leaves the value yours",
        "  to set in range.",
        "- Every key is optional. A key that you do not set keeps its default.",
        "- Values are never clamped. A value outside its bound, a value of the wrong type, or any other key under",
        "  `train` makes the whole file invalid.",
        f"- `train` is allowed in {show(TRAIN_FORMATS)}. It is not allowed in {FORMATS[0]}.",
        "- Your `train` values are published only if your batch wins. For v4, stage `train` uses the restricted key",
        "  set below; top-level `train` supplies defaults to each stage.",
        "- A file with `train` keys that only v1 had (`lr`, `kl`, `step_mult`, the knobs) is invalid. The seat is",
        *(("  dropped at its turn and not charged, as with any definitively invalid file (section 4).",)
          if params.queue_drop_at_turn else
          ("  skipped and not charged, as with any invalid file (section 4), until the miner uploads a valid file.",)),
        "",
        "### What the trainer does with them",
        "",
        "- `group_size`: 0 means one group per prompt, with all rollouts of the prompt as the file has them. A value G",
        "  above 0 cuts the rollouts of each prompt, in file order, into groups of G; a last group with fewer than G",
        "  rollouts stays a group. The advantage of a rollout is its reward minus the mean reward of its group. The",
        f"  default is {recipe.group_size}.",
        *(optional_targets if offered else []),
        "- `sample_temperature` T: you state the temperature at which you sampled your rollouts. The trainer divides the",
        "  logits of the head by T before it scores the tokens of a rollout. Evaluation always samples at temperature",
        f"  {show(params.temperature)}. The default T is {show(recipe.sample_temperature)}.",
        "- `global_norm_cap`: the largest allowed Frobenius norm of the whole adapter update,",
        "  sqrt(sum over all target modules of ||(alpha / rank) * B @ A||_F^2), in the units of the model weights. If the",
        "  trained update is larger, every B matrix is multiplied by cap / norm. The train report states the norm before",
        "  the cap and the norm after it (`step_norm` is the norm after the cap). The recipe value is the cap of a file",
        f"  that sets none. {cap_now} {cap_yours} The cap holds for the whole",
        "  update, however many steps and minibatches made it.",
        "- `adam_eps`: the epsilon of each Adam update. With one Adam step, a larger epsilon damps weights with small",
        "  gradients, so the step concentrates on high-signal weights. Use this instead of the old zero-reward filler",
        "  trick: zero-advantage rows do not train or enter the loss denominator, so adding them has no effect.",
        "- `minibatches`: the count of updates in each pass over your rows. The training procedure, below, has the",
        "  rule. Section 5 has what it costs.",
        f"- Train caps: a rollout above `train_max_output_tokens` ({recipe.train_max_output_tokens}) or",
        f"  `train_max_context_tokens` ({recipe.train_max_context_tokens}, prompt + output) is truncated, not rejected. The",
        "  train report counts the truncated rollouts. A rollout with no output token left is dropped and counted.",
        *_trainer_option_lines(params),
        "",
        *_training_lines(params),
        *_v4_recipe_lines(params),
    ]


def _training_lines(params: Params) -> list[str]:
    """The training of one LoRA, step by step.

    Every word here follows ``gpu/trainer.py`` (the checks around the job), ``gpu/train_job.py`` (the job) and
    ``gpu/batch.py`` (rows, advantages, token caps). When one of them changes, change this function.
    """
    recipe = params.recipe
    seed_input = "<round_seed>|train" if params.train_seed_scope == "round" else "<round_seed>|train|<batch_sha256>"
    seed_repeat = (
        "every LoRA in the round starts from the same A. The shuffle stream has the same seed, but different rows give different minibatch orders"
        if params.train_seed_scope == "round"
        else "the same file with the same round seed gets the same A and the same minibatch orders"
    )
    schedule_text = (
        "The learning rate of each update follows the schedule of `warmup_steps`, `lr_decay` and `min_lr_ratio` (above)."
        if any(recipe.bound(key) is not None or getattr(recipe, key) != getattr(Recipe, key)
               for key in ("warmup_steps", "lr_decay", "min_lr_ratio"))
        else "The learning rate has no schedule."
    )
    shaping_text = []
    if recipe.bound("length_penalty") is not None or recipe.length_penalty:
        shaping_text.append("  With length shaping (`length_penalty` above 0, above) the GRPO rewards are shaped before the group means.")
    if recipe.bound("pack") is not None or recipe.pack:
        shaping_text.append("  The packed micro-batches of `pack` 1 change how rows run on a GPU, not the loss or the updates.")
    return [
        "### The training procedure",
        "",
        "This is everything that the trainer does with a file, in the order in which it does it. The code is in three",
        "files: `sn120_v2/gpu/trainer.py` (the checks around the job), `sn120_v2/gpu/train_job.py` (the job on the GPUs)",
        "and `sn120_v2/gpu/batch.py` (rows, advantages and token caps). Section 10 has the command that runs this code",
        "on your machine.",
        "",
        f"- Model: the base files of head M (`base_hash`, section 1), loaded as `{params.dtype}` in the model class that",
        "  their `config.json` names. The model is in evaluation mode and all its weights are frozen. The box trains",
        "  and scores only a head with no stacked LoRA: it refuses a head whose LoRAs are not folded.",
        "- Recipe: the values of the table above, with your `train` values in their place. The trainer runs only the",
        "  method `grpo-lora`, with no dropout and with the KL term off.",
        f'- Seed (`train_seed_scope` is `{params.train_seed_scope}`): the first {SEED_BITS} bits of sha256("{seed_input}"), as a whole number.',
        "  The train report states it. With `round` scope every batch in the round shares one training seed; legacy `batch` scope adds",
        "  `|<batch_sha256>` after `|train`, so different files have different training seeds.",
        f"- LoRA layers: each linear layer whose name is one of `target_modules` ({show(recipe.target_modules)}) gets two",
        "  matrices: A (rank x inputs) and B (outputs x rank). The layer then gives layer(x) + (alpha / rank) * B(A(x)),",
        f"  with rank {recipe.rank} and alpha {show(recipe.alpha)}. A starts with values drawn uniformly from -1/sqrt(inputs) to",
        "  +1/sqrt(inputs), from a `torch.Generator` on the CPU with the seed above, layer by layer in the order of",
        "  `named_modules()`. B starts at zero, so the model is head M before the first update. A and B are float32,",
        "  and only A and B train.",
        "- Rows: one row for each rollout of the groups that the file check keeps (section 5), in file order. The",
        "  advantage of a row is its reward minus the mean reward of its group (`group_size`, above). The trainer does",
        "  nothing else to it: no division by a standard deviation and no clip.",
        *shaping_text,
        "- Tokens of a row. Start from the stored `prompt` field and strip a leading official instruction + blank line",
        "  if present. Render system = the official instruction (section 6), user = the problem; then apply the head's",
        "  chat template with `add_generation_prompt=True`, `tokenize=False` and `enable_thinking=True`, followed by",
        "  `tokenizer.encode(text, add_special_tokens=False)`. The template is not applied to the raw stored `prompt`",
        "  as a single user message.",
        "  Output: `tokenizer.encode(output, add_special_tokens=False)`. The tokenizer is the one of the base files.",
        "- Room: room = min(`train_max_output_tokens`, `train_max_context_tokens` - prompt tokens). An output shorter",
        f"  than the room gets the end-of-turn token `{END_OF_TURN}` after its last token. An output as long as the room or",
        "  longer is cut to the room and gets no end token: the trainer takes it as a rollout that did not end (a capped",
        "  row). A row with no output token or with no room is dropped.",
        f"- Rows that train: the rows whose advantage is not zero. With no such row the batch is not trained: `{SKIP}`",
        "  (section 4).",
        "- The score of a token. The trainer takes the logits of the model at each output token, as float32. The",
        f"  support at a token: take the {recipe.support_top_k} tokens with the highest logits (`support_top_k`), divide their logits",
        "  by T (`sample_temperature`) and take the softmax over them. From the most likely token down, a token is in",
        f"  the support while the summed probability of the tokens before it is below {show(recipe.support_top_p)} (`support_top_p`). log q",
        "  of the token of your rollout = its logit / T - log(sum of exp(logit / T) over the support).",
        "- First pass, before any update: the trainer stores log q of every output token under head M. This is the old",
        "  policy. The mask of a row holds its tokens that are in the support of head M. A token outside the mask",
        "  never trains. With more than one minibatch this is a pass of its own over all rows that train, before the",
        "  first update, with no loss and no gradient: the old policy of every row is head M, not a model that has",
        "  moved.",
        "- Derail rule, only for a capped row with a negative advantage. Take the plain log-probability of each output",
        "  token under head M (all logits, no temperature). The derail point is the first token at which the mean of",
        f"  the last {recipe.derail_window} such values (`derail_window`), that token included, is below {show(recipe.derail_threshold)} (`derail_threshold`).",
        f"  The derail point and the {recipe.derail_tail} tokens after it (`derail_tail`) stay in the mask. Each later token leaves",
        "  the mask. A row with fewer tokens than the window has no derail point.",
        "- Loss, at each step, for a token of a row with advantage A: ratio = exp(log q now - log q of the first",
        "  pass). \"Now\" is the model with its LoRA at that step, with the support of that model. Token loss =",
        f"  max(-A * ratio, -A * clip(ratio, 1 - `ppo_clip`, 1 + `ppo_clip`)), with `ppo_clip` {show(recipe.ppo_clip)}. With A below 0",
        f"  the token loss is at most -A * `dual_clip`, with `dual_clip` {show(recipe.dual_clip)}. A token counts when it is in the mask of",
        "  its row and in the support of the model now. Row loss = the sum of its token losses / the number of tokens",
        "  in its mask. A row with an empty mask gives no loss. With one minibatch, the loss of an update = the sum of",
        "  the row losses / the number of rows that train. Rows with advantage 0 do not count. With more than one",
        "  minibatch, the loss of an update = the sum of the row losses of its minibatch /",
        "  the number of rows in that minibatch.",
        f"- Steps: {recipe.steps} (`steps`). Minibatches: {recipe.minibatches} (`minibatches`). One step is one pass over all rows that train.",
        "  With one minibatch a pass ends with one update, from all rows. The gradient of the loss of an update, over all A",
        f"  and B together, is clipped to the norm {show(recipe.max_grad_norm)} (`max_grad_norm`). Then comes the update, with the learning",
        f"  rate {show(recipe.lora_lr)} (`lora_lr`) and epsilon {show(recipe.adam_eps)} (`adam_eps`). The optimizer: {OPTIMIZER}. {schedule_text}",
        f"  A gradient that is not finite stops the training: `{SKIP}`.",
        "- The clip does not cap the size of an update. Adam divides each gradient value by its own running size. So",
        "  with the default epsilon the first update moves each weight that has a gradient by about `lora_lr`, whatever",
        "  the norm of the gradient",
        "  is. The size of the whole update grows with `lora_lr`, with the count of updates and with the count of",
        "  weights. The one cap on it is `global_norm_cap`.",
        "- Minibatches, for a value N above 1. Each pass cuts the rows that train into N minibatches and makes one",
        "  update for each minibatch: steps x N updates in all. If fewer than N rows train, each row is a minibatch",
        "  of its own, and a pass makes one update for each row. The order comes from one `random.Random(seed)` of",
        "  Python for the whole training, with the seed above. Each pass takes the rows that train, the longest row",
        "  first and rows of the same length in file order, and calls `shuffle` on a copy of that list. Row k of the",
        "  shuffled list (k from 0) goes to minibatch k modulo N. The minibatches train in the order 0 to N - 1. So each",
        f"  pass has another order, and {seed_repeat}. The optimizer is made one time for your file: its state goes from each",
        "  update to the next, through all passes.",
        "  The LoRA of another file starts with a new optimizer.",
        "- GPUs: the job has the GPUs of its slot (section 3). It puts one copy of the model on each GPU, but not more",
        "  copies than rows that train. The rows that train go to the copies in turn, the longest row first. The",
        "  gradients of the copies are added before the clip. With more than one minibatch, the rows of each minibatch",
        "  go to the copies in turn in the same way. The job never trains on a CPU: with no GPU it stops.",
        "- After the last step: the cap `global_norm_cap` (above), then a check that each weight is finite. If one is",
        f"  not: `{SKIP}`.",
        f"- The LoRA is these files: {show([f'`{name}`' for name in LORA_FILES])}. The weight file holds A and B of each layer as",
        "  float32, with the names `base_model.model.<layer path>.lora_A.weight` and",
        "  `base_model.model.<layer path>.lora_B.weight`. The config file has the PEFT layout; its",
        "  `base_model_name_or_path` is the `base_hash`. The train report holds the optimizer, the seed, the recipe",
        "  values that were used, the loss and the gradient norm of each update, the count of the mask tokens of the",
        "  rows that trained, the count of the rows, of the truncated rows and of the dropped rows, `step_norm` and",
        "  `step_norm_before_cap`. With more than one minibatch the recipe values hold `minibatches` too. `lora_hash` is the",
        "  id of this file set (section 9).",
        f"- A failure of the box in a training (not of the batch) is tried again: at most {BOX_TRIES} tries in all, inside the",
        f"  training time. Then the entry is `{NO_DECISION}` (section 4). A training still running at the end of the",
        f"  training time is not a failure of the box: see `{TIMED_OUT}` (section 3).",
        f"- What a training of your own repeats: with the same round seed, {seed_repeat}. The trained B can differ",
        "  between two machines, and between two runs on one machine; no run has measured by how much. The tests of",
        "  the code run this training on a CPU, on a very small model. The box runs it on GPUs.",
    ]


def _round_time_lines(params: Params) -> list[str]:
    """What the clock does to a round. Every word here follows ``worker.LocalRunner.run``.

    When the rule of the time limit changes, change this function. Three sentences elsewhere depend on it: the
    ``not_trained`` and ``not_scored`` bullets of section 4 and the "time limit" bullet of section 6. They refer to
    this section.
    """
    # The two times of worker.LocalRunner.run, in seconds from the lease.
    stop = min(params.lease_timeout_s, params.round_time_limit_s) - params.promote_reserve_s
    train_end = min(stop, params.train_time_budget_s)
    limit, reserve, first_look = show(params.round_time_limit_s / 60), show(params.promote_reserve_s / 60), params.look_sizes()[0]
    return [
        "### The time of a round",
        "",
        "All times count from the lease: the moment a round takes its entries. A round ends early, as soon as every",
        "LoRA is dropped or decided.",
        "",
        f"- Time limit: {limit} minutes from the lease to the promotion of the winner. The box stops scoring {reserve} minutes",
        f"  before it, at minute {show(stop / 60)} (the stop time). The stop is hard. The {reserve} minutes are for the grading of the last",
        "  chunk, the judging and the promotion.",
        f"- Training time: the first {show(train_end / 60)} minutes. Batches train longest-expected-first, with queue order breaking ties.",
        "  Each batch trains on one GPU, up to one training job per GPU at a time; any remaining batch waits for a free GPU.",
        *_training_time_floor_lines(params),
        *textwrap.wrap("- " + train_time_rule(params), width=118, subsequent_indent="  "),
        "- At the end of the training time no new training starts, and each training that still runs is stopped. A batch",
        "  that started at the lease had the whole training time. If the first try of its training is still running at",
        f"  the end, the batch is `{TIMED_OUT}` as above. Each GPU starts scoring when its own training is done or stopped;",
        "  other GPUs may still train.",
        f"- A batch that the box gave less time is `{NOT_TRAINED}`: you are not charged, your seat is first in the next round,",
        "  and no failure is counted for the seat. This is the case when the training time ended before the batch could",
        "  start, when a try of its training failed before (a failure of the box) and a later try is stopped at the end",
        f"  of the training time, and when the box started its work on the round later than {AT_THE_LEASE_S} s after the start",
        "  of the lease (for example when the validator's program started again in the round).",
        f"- Scoring streams over the draw with no chunk barrier. Null M and every open LoRA answer every task. An open LoRA is a",
        "  LoRA that was not dropped at a look (section 6).",
        "- The stop time cuts every look, the first one too. No rollout may run past the stop time. The common prefix scored",
        f"  by then is truncated to a whole block of {params.eval_chunk_tasks} tasks; an unfinished block is not used. There are no further looks.",
        f"- At the stop time, with the first look ({first_look} tasks) complete: each open LoRA is judged by the win rule of",
        "  section 6 on the complete cutoff blocks that null M and every open LoRA finished. Those tasks are then the whole",
        f"  test: {'each entry adds its running-score step of section 6 from them (there is no z bar)' if params.sprt else ('delta above the tie tolerance and z strictly above ' + show(params.crown_bar) + ' can win' if params.crown_bar > 0 else 'delta above the tie tolerance can win') if params.crown_gate == 'argmax_symmetric' else 'z strictly above ' + show(params.z_bar) + ' can win'}. Such an entry is charged, win or lose, as in a full round.",
        f"- At the stop time, with fewer than {first_look} tasks scored: each trained LoRA is `{NOT_SCORED}`. You are not charged,",
        "  your seat is first in the next round, and no failure is counted for the seat.",
        f"- The lease ends {show(params.lease_timeout_s / 60)} minutes after it starts. A box result that arrives after the end of the lease is",
        "  never used: the round then has no result (section 4). No task is scored after the stop time: the time between",
        "  the stop time and the end of the lease is only a reserve, so that a round that stopped in time does not lose",
        "  its result.",
        f"- `{NO_DECISION}` as the status of an entry means: not charged, and the seat goes to the front of the queue",
        "  (section 4).",
        "",
    ]


def _cluster_lines(record: Any, label: str) -> list[str]:
    clusters = record.get("duplicate_clusters") or [] if isinstance(record, Mapping) else []
    if not clusters:
        return []
    lines = [f"{label} duplicate clusters (public evidence only; timestamps are UTC):", ""]
    for cluster in clusters:
        keeper, dropped = cluster["keeper"], cluster.get("dropped") or []
        lines += [f"Keeper for {len(dropped)} dropped cop{'y' if len(dropped) == 1 else 'ies'}:", ""]
        lines += rows_table([keeper, *dropped], DUPLICATE_MEMBER_COLUMNS)
        lines += ["", "Dropped-copy links (a past-king keeper has the sentinel queue position documented in section 5):", ""]
        lines += table(("dropped queue_pos", "keeper_queue_pos"), ((row["queue_pos"], row["keeper_queue_pos"]) for row in dropped))
        lines.append("")
    return lines


def _duplicate_lines(params: Params) -> list[str]:
    enabled = "on" if params.dedup_enabled else "off"
    settable_keys = {row["key"] for row in miner_settable(params.recipe)}
    signal_recipe = "`minibatches`" if "minibatches" in settable_keys else "minibatches"
    static_cap = "`train.global_norm_cap`" if "global_norm_cap" in settable_keys else "global_norm_cap"
    signal = [
        f"- Minimum signal: after `{NO_SIGNAL}` rejects a file in which nothing trains, `{MIN_ROLLOUTS}` rejects a file with fewer",
        f"  than {params.min_signal_rollouts} rollouts with a nonzero advantage and at least one usable output token inside the training caps.",
        f"  The configured minimum signal is {params.min_signal_rollouts}; {signal_recipe} adds no admission floor. With fewer active rows than",
        "  requested minibatches, training makes fewer nonempty minibatches rather than rejecting the file. Without tokenizer checks no rollout",
        "  is known to be dropped by the training caps. This admission rejection is invalid and uncharged: the seat keeps its place, and no",
        "  training GPU is used. Upload a new file with enough signal rather than equal-reward filler, whose zero-advantage rows do not count.",
    ]
    static_norm = [
        f"- Static null-update admission: `{NULL_UPDATE}` rejects {static_cap} below {show(params.min_step_norm)} (`min_step_norm`)",
        "  before any training GPU work. The file is invalid, uncharged and keeps its seat. A cap equal to the floor passes",
        "  this static test, but does not guarantee that training reaches it.",
    ] if params.min_step_norm > 0 else []
    stored_norm = [
        f"- Stored null update: after training, a stored `step_norm` below {show(params.min_step_norm)}, or one that is not finite, is terminal",
        f"  `{NULL_UPDATE}`. It is charged, cannot win or be paid, and is not a candidate or keeper in Stage B. The floor applies to",
        "  the stored norm after any global cap, not to the uncapped gradient or to `step_norm_before_cap`.",
    ] if params.min_step_norm > 0 else [
        f"- Stored null update: after training, a stored `step_norm` that is not finite is terminal `{NULL_UPDATE}`. It is charged,",
        "  cannot win or be paid, and is not a candidate or keeper in Stage B. There is no minimum norm.",
    ]
    subfloor = [f"- {kl_rule(params)}"] if params.kl_floor_on else []
    subfloor += [f"- {rule}" for rule in crown_check_rules(params)]
    subfloor += [
        "- Why a sub-floor update cannot beat M except by luck: the trainer's first-order step changes the head by at most",
        "  its small stored norm. The scoring noise and a favorable task sample can then produce a positive result even",
        "  when the update carries no reproducible improvement. Without the floor, many tiny steps could win by chance",
        "  and turn the payout into a lottery. The floor makes a charged entry show a material model change; it is not a",
        "  guarantee that a larger update improves M.",
    ] if params.min_step_norm > 0 else []
    return [
        "### Duplicate and null batches",
        "",
        "This section covers both the file-check rules and the terminal outcomes `duplicate` and `null_update`. A",
        "frozen file can also fail another admission rule first; the rule table above gives that order.",
        "",
        *signal,
        *static_norm,
        *stored_norm,
        f"- Duplicate filtering is {enabled} (`dedup_enabled`). Stage A runs immediately after the files are frozen and before the",
        "  entropy read, training tickets or GPU work. Exact equal `batch_sha256` is a duplicate even when rollout evidence",
        "  is unavailable. Otherwise each rollout becomes a (prompt, output) pair: strip its ends, collapse each whitespace",
        "  run to one space, and ignore rewards. Compare the distinct normalized sets by intersection size / the size of",
        f"  the smaller set. Overlap >= {show(params.dedup_rollout_overlap)} (`dedup_rollout_overlap`) is a duplicate; exact equality is not required.",
        "- Stage A compares with earlier batches in this round and with the exact hashes and available normalized sets of",
        f"  the past winners in the current payout window (the last {params.kings_window} distinct king UIDs, section 7). A past winner always",
        "  keeps its position against a later copy. Reusing a past winner's rollouts counts as a duplicate even from the same",
        "  hotkey: a king resubmitting >= dedup_rollout_overlap of its own already-applied rollouts is dropped as",
        "  `past_king_rollout`, or `past_king_exact` for the same batch bytes. Within the round, greedy priority is (first_seen,",
        "  queue_pos): the first `first_seen_unix` recorded for valid batch bytes in UTC, then `queue_pos` to break ties. Files",
        "  already waiting",
        "  when this ledger starts all receive its first post-deployment check time, so queue position breaks their tie.",
        "  Once kept, that entry remains the keeper for later comparisons; dropped entries never become comparison anchors.",
        f"  A half-and-half mixture ({show(params.dedup_rollout_overlap)} of each) of two kept honest batches is itself the only copy;",
        "  it cannot drop either part through a dropped mixture. Priority is not a proof of who generated rollouts first.",
        "- Stage B runs on trained, verified LoRA artifacts after Stage A and the null-update exclusion. It compares the",
        "  cosine of the whole scaled LoRA delta-W across target modules, computed from A and B without materializing",
        f"  delta-W. With the same verified training seed, cosine >= {show(params.dedup_cos_shared_seed)} (`dedup_cos_shared_seed`) is a duplicate.",
        f"  With own or mixed seeds, the threshold is {show(params.dedup_cos_own_seed)} (`dedup_cos_own_seed`). The same greedy (first_seen,",
        "  queue_pos) priority applies. Missing or unusable evidence does not create a duplicate.",
        f"- A dropped copy has status `{DUPLICATE}`: it is charged, cannot win and receives no payout. This applies to a copy",
        "  found before training as well as one found by Stage B. A duplicate never displaces its keeper merely by scoring",
        "  higher. Regenerated or rewritten rollouts are new evidence, not an exemption: judge them by the same hashes,",
        "  normalized sets and update cosine. Changing whitespace or rewards alone does not avoid normalized overlap.",
        *subfloor,
        "- Public duplicate evidence never includes batch content, prompts, outputs, rewards or the normalized rollout",
        "  hashes. `duplicate_clusters` in the open/closed round objects of mining.json and in the round file has one",
        "  `keeper` and a `dropped` list for each cluster. Each member publishes `queue_pos`, `uid`, `hotkey`,",
        "  `batch_sha256`, `stage`, `similarity` and `first_seen_unix`; a dropped member also names `keeper_queue_pos`.",
        "  Past-king keepers use the past-king sentinel queue position. Stage names are " + ", ".join(f"`{name}` ({meaning})" for name, meaning in DUPLICATE_STAGES.items()) + ".",
        "  All published times are UTC; `first_seen_unix` counts seconds from the Unix epoch.",
        "",
    ]


def _state_lines(doc: Mapping[str, Any], params: Params) -> list[str]:
    round_now, queue = doc.get("round") or {}, doc.get("queue") or {}
    entries, seats = round_now.get("entries") or [], queue.get("next") or []
    checked = queue.get("files_checked_at")
    return [
        "## 3. The round now",
        "",
        f"- phase: {show(doc.get('phase'))} (IDLE: no round is open; RUNNING: training and scoring; APPLY: decided, the",
        "  new head is being published). The last closed rounds are in mining.json under `history`.",
        "- `service` is a sibling of `phase` in mining.json. `service.state` is `running` for RUNNING, `applying` for APPLY,",
        "  `idle` while no round is open without a close-publish error, or `stalled` when such an error remains.",
        "  A stop request takes priority for the reason but does not hide a stalled state. Running and applying have",
        "  `reason` and `next_open_at` null. Idle/stalled `reason` is one of `deploying fix`, `publish retrying`,",
        "  `waiting for seats`, `between rounds`; in that order when more than one applies. The first is the coarse",
        "  form of an operator stop-after-round request. A close-publish retry is `publish retrying`; insufficient",
        "  valid files/seats is `waiting for seats`; a recently closed round with enough seats is `between rounds`.",
        "- `service.next_open_at` is UTC ISO-8601 with seconds and Z, rounded up to a five-minute boundary. It is a",
        "  coarse estimate for between rounds, publish retrying and deploying fix, and null for running, applying,",
        "  waiting for seats or when no coarse estimate is possible. No exact sleep, retry budget, request-file path,",
        "  retry count or scheduler timing is public.",
        *(f"- {key}: {show(round_now[key])}" for key in in_order(round_now, ROUND_FIELDS) if not isinstance(round_now[key], (dict, list))),
        *(["", *table(ENTRY_COLUMNS, ([row.get(column) for column in ENTRY_COLUMNS] for row in entries)), ""] if entries else []),
        f"- A round takes at most {params.batch_cap} batches and needs at least {params.n_min_start}. It does not wait",
        "  for a full round. Registrations for the next round are always open.",
        "- Round loop: (1) pin head M, the recipe and the task sampler snapshot; (2) copy the next valid files in queue",
        "  order, freeze their bytes and run Stage-A duplicate checks, then read entropy only after those files are frozen",
        "  to derive and pin the public round seed and task draw; (3) train one LoRA per remaining file; (4) score every",
        "  LoRA and a null copy of M (no adapter), and run null-update and Stage-B duplicate checks;",
        *([
            "  null M sample 0 and every LoRA use the same tasks and seed; later king samples are king-only;",
        ] if params.null_samples_per_task is not None else [
            "  null M and every LoRA use the same tasks and seeds;",
        ]),
        "  (5) " + ("update each entry's running score; apply at most one crowned entry; carry the others"
                   if params.sprt else "crown at most one winner as pending; merge it only after next-round confirmation"
                   if params.merge_after_confirm else "apply at most one winner") + "; (6) publish; (7) start again. Batches cannot use advance knowledge of",
        "  the entropy, round seed or training seeds to target a particular draw or initialization.",
        "",
        *_round_time_lines(params),
        "## 4. The queue",
        "",
        f"Seats that wait: {show(queue.get('length'))}. The next seats, in order:",
        "",
        *(rows_table(seats, QUEUE_COLUMNS) if seats else ["The queue is empty."]),
        "",
        "- `file_valid`: the validator's verdict on the file that was stored for the hotkey at its last check of the",
        f"  files: {utc(checked) if checked else 'no check yet'} (`queue.files_checked_at` in mining.json). The validator reads the waiting files when it picks the entries",
        "  of a round, and again and again while no round runs. It does not read them while a round runs: a file that",
        "  you store then shows the old verdict until the round ends. The validator never publishes waiting or losing",
        "  batch content or their `train` values. To see the rule that a file breaks, run the `check` command of section",
        "  5: it prints the rule code and the reason. Waiting files have the SHA256 + check-time-only exception below;",
        "  `train` values become public only for a crowned winner.",
        "- A new process of the validator has no verdict until its first check of the files. A publication before that",
        "  check has `queue.files_checked_at` null and `file_valid` no for every waiting seat, also for a good file.",
        "  This can be so when a process starts while the chain gives no answer. It can also be so when a process",
        f"  starts, or closes a round, in the {duration(params.apply_retry_s)} after a round with no result: in that time the validator does",
        "  not read the files. No seat and no place in the queue changes by it: the validator picks the entries of a",
        "  round from a new check of the files, never from the published value. So do not replace a good file because",
        "  of it: wait for the next check.",
        "- The verdicts of the whole line are in mining.json under `queue.files`. Its list `verdicts` has one row for",
        "  each hotkey with a waiting seat, in UID order: `uid`, `hotkey`, `file_valid`, `file_verdict`, `batch_sha256`,",
        "  `checked_at`, `valid_ahead` and `eta_rounds`. UID order is not queue order; for a repeated hotkey the count",
        "  belongs to its earliest waiting seat. `queue.line` is the full real waiting order, including seats beyond",
        f"  this {QUEUE_PREVIEW}-row preview, and `queue.next` is its first {QUEUE_PREVIEW} rows. Every seat row has its own SHA256 and check time.",
        f"  `file_verdict` is `{VALID}`, `{NOT_VALID}` or `{NOT_JUDGED}`. `{NOT_JUDGED}`: the validator has no verdict for the hotkey. No file",
        "  was stored at the last check, or the seat came after that check, or a new process made no check yet. In",
        "  that case `batch_sha256` and the row's `checked_at` are null. Otherwise `batch_sha256` is the 64-lowercase-hex",
        "  SHA256 of the stored bytes at that verdict, and `checked_at` is that verdict's Unix UTC seconds. The outer",
        "  `queue.files.checked_at` is `queue.files_checked_at`: the time at which the whole check started.",
        f"  `file_valid` is yes only with `{VALID}`. `hotkeys` counts the rows; `{VALID}`, `{NOT_VALID}` and `{NOT_JUDGED}` count the rows",
        "  with that verdict; `seats` counts the waiting seats.",
        "- `valid_ahead` counts only waiting seats strictly ahead in the real waiting order whose last verdict has",
        "  `file_valid` true. Seats leased in the open round are not counted. `eta_rounds` is the coarse upper bound",
        f"  ceil(valid_ahead / {params.batch_cap}), using only public `batch_cap`. It is not a scheduler prediction or a promise of",
        "  files, duplicate owners, holds and available capacity can change a turn. No exact next-check or start time",
        "  is published, and these fields reveal no draw-targeting information.",
        "- Waiting-file publication is SHA256 + check time only. No waiting or losing batch bytes, prompts, outputs,",
        "  train values, reason, rule, counts, format, stage count, SFT count, stage plan, store URI, download link",
        "  or presigned URL is public. Use the local `check` command to diagnose your own file; only crowned winners'",
        "  batches become public.",
        "- `queue.pending` lists chain registrations which have no waiting seat and no leased seat in the open round.",
        "  Each row contains only `uid`, `hotkey`, `registration_block` and `status: pending`; there are no file fields",
        "  or URLs. The rows come from the controller's latest complete chain read, with no publisher-time chain query.",
        "  A newly seen registration can therefore appear after its next ordinary read, and `pending` here does not",
        "  refer to the private `pending/` store staging prefix.",
        "- Identity: a registered UID on this subnet (`btcli subnets register --netuid "
        f"{params.netuid}`). One registration (UID + registration block) buys one seat in one round, win or lose.",
        "  A hotkey gets one turn. When its entry was charged, the hotkey never enters again, also with a new",
        "  registration. A turn in v1 that the cutover imported counts too. To enter again, register a new hotkey.",
        f"- Order: registration block, then UID. UID {params.burn_uid} has no seat.",
        "- A seat exists only while its registration is on chain. The validator reads the chain before each round.",
        "  When the registration leaves the chain (the UID is deregistered, or the UID goes to a newer registration),",
        "  the seat is removed and its turn is lost. A seat that is in an open round stays until that round closes.",
        "- When the hotkey of the UID changes and the registration stays, the seat keeps its place. The validator then",
        "  reads the file of the new hotkey: a file that was stored for the old hotkey does not count. When the new",
        "  hotkey already had its turn, the seat is removed.",
        "- One entry for each hotkey in a round. A second seat of the same hotkey waits for a later round.",
        f"- `{NO_DECISION}`: our infrastructure failed (section 3). You are not charged and you go to the front of the",
        "  queue.",
        "- When the whole round fails on our side (no scores for anyone), every seated batch returns to the front of the queue, is not charged, and the failure is not counted toward max_infra_attempts.",
        *textwrap.wrap(f"- `{TIMED_OUT}`: " + train_time_rule(params) + " Your batch had the whole training time (it started at the"
                       f" lease, and the box started its work on the round at most {AT_THE_LEASE_S} s after the start of the lease) and"
                       " the first try of its training was still running at its end (section 3). The entry has no scores. The hotkey's"
                       " turn is used and the seat does not return to the queue.", width=118, subsequent_indent="  "),
        f"- Rounds before the `{TIMED_OUT}` status wrote such a batch as `{NO_DECISION}` and counted a failure for the seat;",
        f"  those records stay as they were. When {params.max_infra_attempts} failures are counted for a seat, the seat is held:",
        "  it takes no turn until the operator releases it. A release also sets the count to zero. No failure is counted",
        f"  for a new round. A `{NO_DECISION}` that comes from the scoring (section 6) has scores and is not counted.",
        "- A training job that failed is never counted for your seat: out of memory on the box, a crash of the job,",
        "  any other error of the training. The box tries the training again (section 3). If each try fails, your",
        f"  entry has the status `{NO_DECISION}` and no scores, and its `reason` starts with `training failed`. You are not",
        "  charged and you go to the front of the queue.",
        "- A round with no result: the box failed, not a seat. This is the case when the training failed for at least",
        f"  one batch and no batch finished its training or was `{TIMED_OUT}`, when the box stopped with an error, when its result did not arrive",
        "  before the end of the lease, or when the operator ended the round. Ordinarily nobody is charged, no failure",
        "  is counted for a seat, and each seat of the round goes to the front of the queue. The next round starts",
        f"  {duration(params.apply_retry_s)} after the",
        "  failure, or later. In the round file (section 9) you see it thus: `outcome` is `no_decision`, no entry has a",
        "  `status`, and `note` gives the cause. In `history` of mining.json the round has the same `outcome` and its",
        "  entries have no `status`; the `note` is only in the round file. If Stage A already found duplicates, those",
        f"  copies remain charged `{DUPLICATE}` and lose their seats even when every lease fails. Their terminal entries",
        "  are shown; every other seat stays uncharged and goes to the front, and the same retry delay applies.",
        f"- A round that has a result also gets the outcome `{NO_DECISION}` when none of its entries was charged. A round whose",
        f"  charged entries are all `{TIMED_OUT}` has the outcome `null`: the head stays and nobody is paid. Each entry",
        "  then has a `status`, and the status of your entry says what applies to your seat.",
        f"- `{NOT_TRAINED}`: the training time of the round ended before your batch was trained (section 3). You are not",
        "  charged and you go to the front of the queue. It is not counted as a failure, so it never holds a seat.",
        f"- `{NOT_SCORED}`: the time limit of the round came before the first look of the scoring (section 3). You are",
        "  not charged and you go to the front of the queue. It is not counted as a failure, so it never holds a seat.",
        f"- `{SKIP}`: the trainer could not train the copy of your file, for example because a gradient or trained weight",
        "  was not finite. This training failure is uncharged and you keep your place. A non-finite stored `step_norm`",
        f"  that reaches judging is instead the charged `{NULL_UPDATE}` outcome described in section 5.",
        f"- `{DUPLICATE}` and `{NULL_UPDATE}`: your frozen batch was a duplicate, or its stored update fell below the floor."
        if params.min_step_norm > 0 else
        f"- `{DUPLICATE}` and `{NULL_UPDATE}`: your frozen batch was a duplicate, or its stored `step_norm` was not finite.",
        "  These are charged terminal outcomes, not `skip`: the hotkey's turn is used, the entry cannot win or be paid,",
        "  and it does not return to the queue. The rules and evidence are in `Duplicate and null batches` (section 5).",
        f"- A round with the outcome `{ABANDONED}`: a winner was named, but its files could not be checked or applied.",
        "  The head does not change, no entry of the round is charged, and a seat that was scored goes to the front of",
        "  the queue.",
        "",
        "### Your place while you wait",
        "",
        "- A seat that has a valid file stored keeps its place and is never moved back. While your entry is not",
        "  evaluated, you may replace your file as often as you like (section 5): a new valid file does not change",
        "  your place.",
        *(( "- At the first successful round open after this rule is switched on, every unheld waiting seat with a file",
            "  definitively proven missing or not valid is dropped once, regardless of its zone or age. The cleanup is",
            "  recorded even when it drops no seat and does not repeat when the rule is switched off and on again.",
            "- Seats run in front, normal and back zones, each ordered by registration block and then UID. Carried and",
            "  validator-fault front seats keep their existing precedence. Upload a valid file before your seat's turn.",
            "- When your seat's turn comes and its file is definitively missing, not valid or refused by the current",
            "  recipe or hotkey check, the seat is dropped permanently. You are not charged and it is not counted as a",
            "  turn; that registration and hotkey never re-enter the queue. The next seat runs. There are no demotions.",
            "- Unknown or transient evidence, an unreadable ledger, and infrastructure freeze failures pass over the",
            "  seat exactly as before. Held, carried and same-hotkey seats are passed over, not dropped.",
            "- A seat at the back with a valid file returns to its normal place at the round open.",)
          if params.queue_drop_at_turn else (
            "- If your file is missing or invalid when the validator picks the entries of a round, your seat is skipped. You are not charged, and you",
            "  keep your place, with one exception: squat-trim.",)),
        "- Squat-trim moves a seat to the back of the queue. It applies only when the validator picks the entries of a",
        "  round, only to a seat whose file is missing at that check or stays not valid, and only when the registration",
        "  of that seat is older than",
        f"  {show(params.squat_age_factor)} x {duration(params.squat_min_wait_s)} = {duration(params.squat_age_factor * params.squat_min_wait_s)}",
        "  (`squat_age_factor` x `squat_min_wait_s`). No seat is moved when no turn was charged in the last 24 hours.",
        *(() if params.queue_drop_at_turn else (
        "  A seat with a valid file is never moved. A file that was once judged valid under the same params is not",
        "  trimmed for a later check that contradicts it, and a check that could not finish (a held fault) moves no",
        "  seat. The two values are parameters (section 11). The validator can change them. This text always shows",
        "  the values that it uses.",)),
        "- A seat at the back still gets its turn: a round takes it when it has room after the front seats and the",
        "  normal seats that have a valid file. At each round open, a seat at the back that has a valid file returns",
        "  to its normal place, by registration block.",
        "- A seat that v1 had moved to the back of its queue starts at the back here.",
        "- The operator can send a waiting seat to the front, between rounds only. The action is for a seat that had",
        "  a turn outside v2 that was not charged. Such a seat is then no longer at the back. Nothing is charged or",
        "  counted for it.",
        "- In the table: `front` = yes: the seat goes before the normal seats (it had a turn that was not charged).",
        "  `demoted` = yes: the seat is at the back, unless `front` is also yes. `held` = yes: the seat takes no turn",
        "  until the operator releases it. `position` counts every seat ahead of you, also a seat with no valid file,",
        "  which a round skips.",
        *(( "`dropped` lists the bounded public history of dropped seats. It gives the registration, round and reason,",
            "not any new batch content or batch hash.",) if params.queue_drop_at_turn else ()),
    ]


def _file_lines(doc: Mapping[str, Any], params: Params) -> list[str]:
    recipe = params.recipe
    example = {
        "version": TRAIN_FORMATS[0],
        "hotkey": "<your hotkey ss58 address>",
        "train": {recipe.miner_bounds[0].key: getattr(recipe, recipe.miner_bounds[0].key)} if recipe.miner_bounds else {},
        "groups": [
            {
                "prompt": "<official instruction of section 6>\n\n<problem text>",
                "rollouts": [
                    {"output": "<reasoning> \\boxed{<right answer>}", "reward": 1.0},
                    {"output": "<reasoning> \\boxed{<wrong answer>}", "reward": 0.0},
                ],
            }
        ],
    }
    cost_cap = [
        f"  A file with a cost above {show(params.max_train_token_steps)} token-steps is invalid. To get below the cap: fewer steps, fewer",
        "  rollouts, or shorter outputs. The rule needs token counts, so `check` runs it only with `--tokenizer`.",
    ] if params.max_train_token_steps > 0 else ["  There is no cap on the cost now (`max_train_token_steps` is 0)."]
    return [
        "## 5. Your file",
        "",
        "You have one private object for each hotkey. A hotkey whose queue entry is not evaluated yet keeps its queue",
        "position, and may replace its file as often as it likes until the entry is evaluated. There is no fixed",
        "window. The validator copies the latest file when a round takes the entry: that copy is",
        "what is trained. The admission checks run again on each new file.",
        *(( "A definitively missing or invalid file drops the seat at its turn (section 4); waiting seats are no longer",
            "moved back. The file stays private unless it wins. Then the exact file is published (section 9).",)
          if params.queue_drop_at_turn else (
            "The only rule that moves a waiting seat back is squat-trim (section 4): it applies to a seat whose file is",
            "missing or stays not valid, never to a seat with a valid file. The file stays private unless it wins. Then",
            "the exact file is published (section 9).",)),
        "",
        "```json",
        json.dumps(example, indent=1),
        "```",
        *_v4_file_lines(params),
        "",
        f"- UTF-8 JSON, at most {params.max_batch_bytes} bytes. Top keys: `version`, `hotkey`, `groups`, and the optional",
        f"  `train` for flat formats; `{FORMAT_V4}` uses `stages` instead of `groups` as documented below. `version` is one of",
        f"  {show(FORMATS)}. `hotkey` must be the owner of the object.",
        "- `groups`: a non-empty list of {prompt, rollouts}, with no other key. Each prompt is text with more than white",
        "  space in it, and differs from every other prompt. Each prompt has at least 1 rollout: {output, reward}, with",
        "  no other key. `output` is text.",
        f"- {show(CONTROL_TOKENS)} may not appear in a prompt or an output.",
        f"- Caps: {params.max_prompts} prompts and {params.max_rollouts} rollouts. Whole groups are kept in file order while",
        "  both caps hold. The other groups are dropped. All rules below apply to the groups that are kept.",
        f"- Tokens: an output has at most {params.max_output_tokens} tokens. Prompt + output has at most",
        f"  {params.max_context_tokens} tokens: an output below the output cap counts 1 token more there, its end-of-sequence",
        "  token. The prompt is counted with the exact chat messages, template and `enable_thinking=True` of scoring",
        f"  and training (section 2). Training reads at most {recipe.train_max_output_tokens} output tokens and",
        f"  {recipe.train_max_context_tokens} prompt + output tokens of a rollout. A longer rollout is valid: the trainer",
        "  truncates it (section 2).",
        "- Reasoning: the reasoning of an output is the text before its first `\\boxed`, or the whole output when it",
        "  has none. A rollout with fewer than",
        f"  {params.min_reasoning_tokens} reasoning tokens is answer-only. At most {show(params.max_answer_only_frac)} of the",
        f"  rollouts may be answer-only. At least {show(params.reasoning_token_share)} of all output tokens must be reasoning.",
        "- Repeats: the final answer is the content of the last `\\boxed{}`, with all white space removed. One final",
        "  answer may be in at most",
        f"  max({params.max_answer_repeat_count}, {show(params.max_answer_repeat_frac)} x rollouts) rollouts.",
        "- `reward`: a finite number. The rewards of one prompt must be small enough to take their mean. A reward must",
        "  equal the grade that the official grader gives to (prompt, output). The",
        f"  allowed difference is {show(params.reward_tolerance)}. One wrong reward makes the whole file invalid. Only an output of exactly",
        f"  `params.max_output_tokens` ({params.max_output_tokens} tokens now) is an official cap-hit: its grade is 0. A shorter local serving cap",
        "  (for example 8192) is not an official cap-hit; a correct boxed answer below the official cap can grade 1.0. At least",
        f"  {show(params.min_pool_prompt_frac)} of the prompts must be tasks of the public pool (0 = no such rule). A prompt that",
        "  is not a task of the pool has no official grade: its rewards are not compared with anything.",
        "- A rollout that the official grader cannot grade inside its time limit is not allowed in a file, whatever its",
        f"  reward: rule code `{TIME_LIMIT}`.",
        f"- `{NO_SIGNAL}`: your file must train something. A rollout trains when its advantage is not 0 and it has at",
        "  least 1 output token inside the training caps. The advantage is the reward minus the mean reward of its",
        "  group (`group_size`, section 2). A file in which no rollout trains is invalid. One rollout per prompt never",
        "  trains. So the example above has two rollouts with different rewards.",
        *textwrap.wrap("- " + SAMPLING_GUIDANCE, width=118, subsequent_indent="  "),
        f"- `{TRAIN_COST}`: for v1-v3, cost = steps x the tokens of the rollouts that train. For `{FORMAT_V4}`,",
        "  resolve each stage's recipe after top-level and stage overrides, then sum",
        "  `steps * (grpo_tokens + sft_tokens) + grpo_tokens` across stages. The added GRPO tokens count its q_old",
        "  rescoring pass; SFT needs no such pass. Both active GRPO rows and positive-weight verified SFT traces",
        "  contribute their trained tokens to their stage and to `min_signal_rollouts`; an SFT trace with `sft_weight=0`",
        "  contributes neither. The",
        "  token-count rule for one row is the same for either form: the tokens of one rollout or trace are its",
        f"  prompt tokens plus its output tokens. room = min({recipe.train_max_output_tokens},",
        f"  {recipe.train_max_context_tokens} - prompt tokens). An output shorter than the room counts its tokens + 1",
        "  (the end-of-turn token). An output as long as the room or longer counts the room. A GRPO rollout with advantage",
        "  0 counts 0. Thus v1-v3 compare `max_train_token_steps` with `steps x tokens`, summed over the kept training",
        "  rows; v4 uses the formula above for each stage and sums those costs.",
        *(textwrap.wrap("- " + train_cost_example(params), width=118, subsequent_indent="  ") if params.max_train_token_steps > 0 else []),
        *cost_cap,
        *textwrap.wrap("- " + train_time_rule(params) + (f" The cost cap above ({show(params.max_train_token_steps)} token-steps) also"
                       " applies to one file." if params.max_train_token_steps > 0 else ""), width=118, subsequent_indent="  "),
        "- The cost does not count `minibatches`; more minibatches mean more updates at the same token cost. The v4",
        "  formula includes GRPO's q_old rescoring pass. Each update also has a fixed cost",
        f"  of its own, about {show(UPDATE_COST_S)} s. That number is an estimate and not a measured value. So steps x minibatches",
        f"  updates add about {show(UPDATE_COST_S)} s x steps x minibatches to the training of your file, and no rule of the file check",
        "  counts that time. A training that still runs at the end of the training time is stopped, and the batch is",
        f"  `{TIMED_OUT}` (section 3). Keep a margin of your own when you set `minibatches` high.",
        "- Nothing is repaired or clamped. The first rule that fails makes the whole file invalid.",
        "- Check a file before you upload it, with the same code as the validator:",
        "  `python v2/miner/affine_miner.py check --mining-json mining.json --hotkey <ss58> batch.json`. Add",
        "  `--tokenizer <head directory>` for the token rules and `--grade` for the reward rule. `--grade` needs",
        "  `--tokenizer`: only a token count can tell that an output stopped at the cap. `--tokenizer` also accepts the",
        "  `<work>/cache` parent made by `replicate fetch`: the tool selects its current-head `<base_hash>` directory and",
        "  logs the path. Install, from a copy of the",
        '  code (section 2): `pip install -e "v2[miner,envs]"`.',
        "",
        "### Rule codes",
        "",
        "A check stops at the first rule that a file breaks. The `check` command names that rule. The validator",
        "publishes only `file_valid` (section 4), not the rule. The rules run in this order:",
        "",
        *table(("rule code", "the file is invalid when"), ((f"`{code}`", meaning) for code, meaning in RULES.items())),
        "",
        f"Not a final verdict: {', '.join(f'`{code}`' for code in TRANSIENT)}. Such a code comes from one check on our machine at one",
        f"moment, so the validator checks the file again when it tries to open a round, at most once each {FAULT_HOLD_S // 60} minutes.",
        "A failed check is counted only when our checker passes its own known-good case at that moment. After",
        f"{FAULT_TRIES} counted checks in a row that fail at the same place of the same",
        "file, the verdict stays until you upload a new file. A new file is checked at the next try, with no wait.",
        "With such a code, before and after that, a round does not take the file: you are not charged, and the seat",
        "is skipped as with any invalid file (section 4). The validator does not publish the code or the count: you",
        "see only `file_valid`. Every other code is final for those bytes: upload a new file.",
        "",
        *_rollout_lines(params),
        "",
        *_duplicate_lines(params),
        "### How to upload",
        "",
        *_upload_lines(doc["contract"]),
    ]


def _rollout_lines(params: Params) -> list[str]:
    """A guide: how a miner makes rollouts that the trainer can use.

    It states no rule of its own. Each line follows the file check (``admission.py``), the trainer (``gpu/``),
    the grader call (``envs/math_grader.grade``) or the scoring request (``gpu/evaluator.chat_body``).
    """
    recipe = params.recipe
    pool = [
        "  For a task of the pool, `task_for_prompt` also recognizes the bare problem for grading. The recommended",
        '  stored `prompt` is the official `MathPool.task.batch_prompt()`: `MANDATE + "\\n\\n" + problem`. Put the',
        "  official instruction of section 6, a blank line and the problem in that one field.",
    ] if params.env == ENV_ID else []
    return [
        "### How to make rollouts",
        "",
        "A rollout is one sampled answer of a model to a prompt, with its reward. This is one way to make a file that",
        "is valid and that trains. Each step says what the code of the validator does with your choice. To see what",
        "the file does before you upload it, train and score it on your machine (section 10).",
        "",
        "- Model: sample from head M. Get its files as section 1 says. The trainer scores your tokens under head M,",
        "  and a token outside the support of head M does not train (section 2). The head has a VL-shaped architecture:",
        "  disable image and video inputs in vLLM serving, evaluation and miner sampling with the exact option",
        '  `--limit-mm-per-prompt \'{"image":0,"video":0}\'`. The official evaluator and miner Generator search already pass it.',
        "- Prompt: the trainer and scorer use the same chat messages and template options (section 2).",
        *pool,
        "  For your sampler, match the trainer's render: strip a leading official instruction + blank line from the",
        "  stored `prompt` if present; render system = the official instruction, user = the problem; then apply the",
        "  head's chat template with `add_generation_prompt=True` and `enable_thinking=True`. Do not apply the template",
        "  to the raw stored `prompt` as a single user message. Sample on-policy with those exact tokens.",
        "- Bare-problem and other stored-prompt forms stay valid. The miner `check` warns when a stored prompt maps to",
        "  a pool task but differs from its official `task.batch_prompt()` text.",
        f"- Sampling: use the temperature that you state in `train.sample_temperature` (default {show(recipe.sample_temperature)}), top_k {recipe.support_top_k}",
        f"  and top_p {show(recipe.support_top_p)}. These are the settings of the support (section 2). The sampler must work as the",
        "  support does: top_k first, then top_p over the tokens that are left. Then each token that you",
        "  sample is in the support of head M on your machine. On the box the logits come from other hardware, so a",
        "  token at the edge of the support can be outside it there; no run has measured how often. No rule checks",
        "  where an output comes from: text of another model or of other settings is valid, and only its tokens in the",
        "  support of head M train.",
        "- Output: `output` is the text that the model wrote after the generation prompt: its tokens decoded with the",
        "  special tokens kept (`skip_special_tokens` false), so that `<think>` and `</think>` are in the text, and",
        f"  without the final `{END_OF_TURN}`. The trainer encodes this text again and adds the end-of-turn token itself",
        "  (section 2). It trains on the tokens of that encoding, which are the tokens that you sampled only if the text",
        "  encodes back to them.",
        f"- Stop: let the model end by itself, or stop it at {params.max_output_tokens} tokens (`params.max_output_tokens`). Only an output of",
        "  exactly that many tokens is an official cap-hit; a longer output is invalid. A shorter local serving cap (for example 8192)",
        "  is not an official cap-hit: below the official cap, a correct boxed answer can grade 1.0.",
        "- Live pool: sample from the official-active set shown in the start-here section, not the stale bundled active-list approximation.",
        "  `python v2/miner/live_pool.py --out tasks.jsonl` resolves verified base and reserve bodies and official stored prompts.",
        "  The reference `miner/kit/generate.py` defaults to that live pool; local mode requires explicit `--pool local`.",
        "  It picks a random seed and prints it unless `--seed` is set.",
        "- Reward of a pool task: the official grade, 1.0 for a pass and 0.0 for every other result. Take it from the",
        "  grader itself, `sn120_v2.envs.math_grader.grade(task, output, capped).reward`, with `capped` true only for an",
        "  output that reached `params.max_output_tokens`. `task` is a `Task` or a mapping with string `task_id`, `slice`,",
        "  `problem` and `answer` fields. Or let the `check` command compare your rewards (`--tokenizer` and `--grade`,",
        "  above). The grader reads the same `output` text.",
        "- Signal: give a prompt two rollouts or more, with different rewards. The advantage is the reward minus the",
        "  mean reward of the group, so a group in which all rewards are equal trains nothing.",
        "- Length: the trainer reads the room of section 2 and no more. It cuts a longer output there and takes it as a",
        "  rollout that did not end; with a negative advantage the derail rule then applies to it. The cost rule above",
        "  counts the same tokens.",
        "- Before each upload, run the `check` command with `--tokenizer` and `--grade`. It runs the check of the",
        "  validator. It does not train.",
    ]


def _upload_lines(contract_block: Mapping[str, Any]) -> list[str]:
    """The upload steps. The addresses and the two times come from ``links.upload_entry``."""
    upload, links_url = contract_block.get("upload"), contract_block.get("links_url")
    header = show([f"`{name}: {value}`" for name, value in UPLOAD_HEADERS.items()])
    tool = "`python v2/miner/affine_miner.py upload --mining-json mining.json --hotkey <ss58> --tokenizer <head directory> --grade batch.json`"
    if not upload:
        return [
            "- Each registered hotkey gets a sealed link: a public file that only the secret key of the hotkey can",
            "  open. It holds a time-limited upload URL for your object.",
            "- Where to get the link: not published yet. This file gives the address and the steps when the link files",
            "  exist.",
            f"- Upload: an HTTP PUT of the file bytes to the opened URL with the header {header}. {tool} checks the file,",
            "  reads the URL from the environment variable `AFFINE_PUT_URL` and sends the file with that header.",
        ]
    return [
        "You upload with a sealed link: a public file that only the secret key of your hotkey can open. It holds a",
        "time-limited upload URL for your object.",
        "",
        "- Activation (one time): your hotkey must be an Ed25519 key. Run",
        "  `python -m sn120_v2.links activate --wallet <wallet name> --hotkey <hotkey name>` to see the activation. Add",
        "  `--execute` to write it to the chain. It costs the fee of one commitment. The chain shows it after about 3",
        "  minutes. An activation made for v1 stays valid: do not make it again. Install:",
        '  `pip install -e "v2[links,chain]"`.',
        f"- Where to get the link: {upload['sealed_links']}. The file is public, but only the secret key of your hotkey",
        f"  opens it. The links job runs every minute. Each link works for {show(upload['link_ttl_seconds'] / 3600)} hours.",
        f"  The live index {upload['index']} gives the authoritative `reissue_every_seconds`.",
        "- A new registration gets its sealed link within about 5 minutes of the registration showing on chain (after",
        "  activation), also while a round is open. The public queue is re-checked about every five minutes, including",
        "  while a round is RUNNING (`queue.files_checked_at` in mining.json), so a mid-round registration with a valid",
        "  file becomes visible then. The file that is trained is the file stored when a round takes your entry, at open.",
        "  Upload before that open check to be judged for the next round.",
        "- You have a link while your hotkey is registered, has the activation, and its queue entry is not evaluated",
        "  yet. You may upload again as often as you like. Each upload replaces the file before. The file that is",
        "  stored when a round takes your entry is the file that is trained.",
        "- Open the link:",
        f'  `export AFFINE_PUT_URL="$(python -m sn120_v2.links open --hotkey <ss58> --key <seed file> --links-url {links_url})"`.',
        "  `open_link` is a CLI alias of `open`: `python -m sn120_v2.links open_link ...` has the same behavior.",
        "  The Python function which decrypts a link document is named `open_link`; there was no earlier `open_link` CLI",
        "  subcommand. Use either spelling; `--help` documents both.",
        "  The seed file holds the 32-byte Ed25519 seed of your hotkey as 64 hex characters. A bittensor hotkey file",
        '  that is not encrypted also works. Install: `pip install -e "v2[links]"`.',
        f"- Upload: {tool} checks the file, reads the URL from the environment variable `AFFINE_PUT_URL` and sends the",
        f"  file. Or use any HTTP tool: an HTTP {upload['method']} of the file bytes to that URL with the header {header}. The link",
        "  is signed for that header: without it the store refuses the upload.",
        "- The opened URL is a secret. Anyone who has it can replace your file until the link expires.",
        "- HTTP 404 on your link file means one of three things: the hotkey is not registered, it has no activation, or",
        "  its entry was evaluated. After a new registration or activation, wait for the next link file, within about 5",
        "  minutes. A hotkey whose entry was evaluated gets no link again (section 4).",
        "- After the upload, read `file_valid` in section 4.",
    ]


def _onboarding_lines(doc: Mapping[str, Any], params: Params) -> list[str]:
    """The first-screen miner workflow. Every value that can change is read from this document."""
    base = (doc["contract"].get("public_url") or "https://affine.io").rstrip("/")
    mining = f"{base}/{layout.MINING_JSON.rsplit('/', 1)[-1]}"
    check = f"`python v2/miner/affine_miner.py check --mining-json {mining} --hotkey <ss58> batch.json`"
    if params.sprt_mixture:
        crown = ("evidence for better M+ over the rounds it plays that reaches the crown bound after at least "
                 f"`sprt_min_rounds` = {params.sprt_min_rounds} round{'s' if params.sprt_min_rounds != 1 else ''} (this snapshot: crown bound = {params.sprt_config().crown_bound:.4f}; "
                 "`sprt` in mining.json). It is dropped when its evidence for worse reaches the drop bound and otherwise carries to the next round")
    elif params.sprt:
        crown = ("a running score S over the rounds it plays that reaches the upper bound A after at least "
                 f"`sprt_min_rounds` = {params.sprt_min_rounds} round{'s' if params.sprt_min_rounds != 1 else ''} (this snapshot: A = {params.sprt_config().upper:.4f}; "
                 "`sprt` in mining.json). It is dropped at the lower bound B and otherwise carries to the next round")
    elif params.crown_gate != "argmax_symmetric":
        crown = "the crown gate in the live params"
    elif params.z_crown is None:
        crown = (f"strict `z > z_bar` (currently live: `z_bar=0.5`, so `z > 0.5`; this snapshot: `z > {show(params.z_bar)}`; "
                 "always reread the live value rather than treating 0.5 as permanent)")
    else:
        crown = (f"strict `z > z_crown` (this snapshot: `z_crown={show(params.z_crown)}`, so `z > {show(params.z_crown)}`; "
                 "always reread the live value rather than treating it as permanent; confirmation uses `z_bar`)")
    if params.sprt:
        confirmation = ("There is no separate confirm round: the running score over the rounds an entry plays is the repeated "
                        "test. The crown round's LoRA is applied and paid immediately; carried, dropped and restarted entries are "
                        "not paid. The confirmation rule (`z_bar`, next-round test) applied only to crowns made before "
                        f"{SPRT_GO_LIVE}.")
    elif params.merge_after_confirm:
        confirmation = (f"The crown is not merged until next round's fresh paired confirmation passes with strict `z > {show(params.z_bar)}`. "
                        "Miners train on and are judged against the unchanged head until then; only a confirmed crown is merged and paid.")
    elif params.confirm_next_round:
        confirmation = f"The crown is applied now but paid only after next round's fresh paired confirmation with `z > {show(params.z_bar)}`."
    else:
        confirmation = "The current params apply and pay a crown without a separate next-round confirmation."
    return [
        "## Start here: live-pool mining in nine steps",
        "",
        "**Scoring draws from the live official-active pool, which rotates every round.** The bundled",
        f"`sn120_v2/envs/{POOL_FILE.name}` is **STALE / test-only as an active list, not the king-draw source**.",
        "It supplies only base task bodies. Do not sample from a saved pool or an earlier active SHA for a new round.",
        "",
        f"1. **Register a hotkey.** Register an Ed25519 hotkey on Finney netuid {params.netuid} and activate its sealed link as section 5 says.",
        f"2. **Build from the live pool.** Fetch cache-busted `{mining}` with a named `User-Agent`. Use `round.pool.active` and",
        f"   `round.pool.active_sha`; use `{base}/{layout.POOL_SUMMARY}` only when the round has no pool. Fetch",
        f"   `{base}/public/pool/active/<active_sha>.json` and require sha256(exact bytes) = active_sha. Then run",
        "   `python v2/miner/live_pool.py --out tasks.jsonl`. It performs those checks and emits `task_id`, `problem`, `answer`",
        "   and official `prompt = task.batch_prompt()` rows. The reference `miner/kit/generate.py` defaults to this live pool;",
        "   local generation requires explicit `--pool local`, optionally with `--local-pool PATH`.",
        f"3. **Check locally.** Run {check}. After the ordinary file check, the CLI adds a warning if more than half of mapped",
        "   batch prompts are outside the active set. `--active FILE` uses a saved active object or helper JSONL; `--no-live-pool`",
        "   skips this diagnostic. A fetch failure or pool finding never changes `valid`, rejects a batch or changes validator admission.",
        "4. **PUT to your sealed link.** Open it with the section-5 command, keep the resulting URL secret, and upload the file bytes",
        "   with `Content-Type: application/octet-stream`. The official `upload` command performs the same check and PUT.",
        "5. **Read file verdicts by timestamp.** The public queue is re-checked about every five minutes, including during",
        "   a RUNNING round, and again when a round takes its entries. `queue.files_checked_at` and each row's `checked_at`",
        "   identify the snapshot. A mid-round check is for visibility; the open check is the one that picks the entries.",
        "6. **One entry per hotkey per round; no coldkey seat limit.** A charged hotkey needs a new hotkey/registration for another turn.",
        *([f"7. **Crown gate.** An eligible entry needs {crown}. `python -m sn120_v2.sprt show` prints the live numbers.",
           f"   **What to screen for:** {sprt_screen_target(params.sprt_config())}",
           f"8. **Paid at the crown.** {confirmation}",
           "9. **Weights and public results.** Crowned, still-registered kings split weight equally; a crown adds no backpay."]
          if params.sprt else
          [f"7. **Crown gate.** The eligible highest-delta candidate needs the published tie tolerance and {crown}.",
           f"8. **Confirm before payment.** {confirmation}",
           "9. **Weights and public results.** Only confirmed, still-registered kings split weight equally; confirmation adds no backpay."]),
        "   The sole writer follows the cadence in live params and preserves the last valid weights across chain/state failures.",
        f"   Canonical stats: `{base}/{layout.WINNER_STATS}`; byte-identical root alias: `{base}/{layout.WINNER_STATS_ALIAS}`.",
        "",
        "### Live task bodies and rotation",
        "",
        f"- **Base `dapo:` / `math:` IDs:** bodies come from the checked-in `sn120_v2/envs/{POOL_FILE.name}` catalog, but only the live",
        "  active object selects which IDs score. It is not the current active set.",
        f"- **`gen:` / reserve IDs:** `gen:` tasks are Generator-produced public reserve tasks. Read `{base}/{layout.RESERVE_MANIFEST}`",
        f"  and each `{base}/public/pool/reserve/shards/<name>.<sha>.jsonl` named by its manifest row. Reserve rows include `id`,",
        "  `problem`, `answer` and optional `prior_p`. Verify manifest and shard SHAs; the helper refreshes pointers every time and",
        "  caches only immutable, SHA-addressed shards. Every HTTP request needs a `User-Agent` and cache-busting/no-cache headers.",
        *GENERATOR_TASK_CHECK_LINES,
        "- **Rotation-v2:** sufficiently measured tasks use IRT-predicted head pass rate `p`. Otherwise an available reserve `prior_p`",
        "  is used, then `rotation_prior_p`. An active task with an IRT row but too few rounds uses the configured fallback, not that",
        "  reserve prior. Non-dead candidates score `p(1-p)`; dead tasks with enough head rollouts and zero passes score zero.",
        "  Thus `score > 0.16` is exactly `0.2 < p < 0.8`, and the maximum `0.25` occurs at `p=0.5`; scores from `0.15` through",
        "  `0.16` can lie just outside that middle interval. `irt_middle_band` applies only to `irt_draw_rule=\"band\"`, not rotation-v2.",
        "",
    ]


def _pool_lines(params: Params) -> list[str]:
    if params.env != ENV_ID:
        return []
    pool = load_pool()
    dropped_file = POOL_FILE.with_suffix(".dropped.json")
    dropped = json.loads(dropped_file.read_bytes())
    if dropped["from_sha256"] != POOL_V2_0_SHA256 or dropped["to_sha256"] != POOL_SHA256:
        raise ConfigError("the dropped-task list does not belong to the current pool")
    count, removed = f"{len(pool):,}", f"{len(dropped['dropped']):,}"
    rotation = []
    rotation_changed = any(getattr(params, f.name) != f.default for f in dataclasses.fields(params) if f.name.startswith("rotation_"))
    if params.rotation_rule in ("info", "info-guard"):
        guarded = params.rotation_rule == "info-guard"
        rule_name = "affine-pool-rotation-v3" if guarded else "affine-pool-rotation-v2"
        rotation = [
            f"- Task rotation uses `{rule_name}`. Every active, reserve and non-withdrawn retired task is a public candidate.",
            "  With enough known history, p is the IRT predicted head pass rate. A reserve row may publish `prior_p`; otherwise the configured prior is used.",
            "  Score = p(1-p), Bernoulli Fisher information. Dead tasks (at least the configured head rollouts and zero passes) score zero.",
            "  Saturated tasks keep their score; their retirement reason is `high`. Withdrawn active tasks leave outside the churn cap.",
            f"  The target is {params.rotation_active_size or 'the initial active size'}: shrink and fill have no churn cap. Steady-state swaps need a strictly higher score and are capped at",
            f"  floor(rotation_churn_frac * target) = floor({show(params.rotation_churn_frac)} * target). Ties use sha256(round_id|rank|task_id).",
            "  Retired tasks may return by score and restore their archived IRT row. The complete ranking, next-up queue and summary are public.",
            "  `python -m sn120_v2.replicate rotation --mining-json <mining.json> --round rNNNNNN` recomputes a decision from public inputs.",
        ]
        if guarded:
            rotation += [
                "- Pool quality guard (`info-guard`): a candidate enters the active pool only with a recorded guard PASS for its id and its current content hash.",
                "  The sealed public ledger `public/pool/guard/<sha>.jsonl`, named by each round's `guard_ledger_sha`, is append-only: one public-safe row per decision",
                "  (id, content hash, pass or reject, category, guard version, UTC date). Judge reasoning is never published. A short fill is recorded as `guard_shortfall`.",
                "  `next_up` ranks every non-withdrawn candidate; `next_up_eligible` counts the next-up candidates that may enter. Guard decisions never remove active tasks.",
            ]
    elif params.rotation_enabled or rotation_changed:
        low = "off" if params.rotation_retire_low_p == 0 else f"on at empirical head p < {show(params.rotation_retire_low_p)} with {params.rotation_n_min_low} rollouts"
        rotation = [
            "- Task rotation is " + ("on" if params.rotation_enabled else "off") + ". Each round may retire at most the configured k high/low pass tasks and admits from the",
            "  public FIFO reserve before the draw. Active ids, the full decision, the next-up queue and mirrored reserve",
            "  bytes are linked from `pool` in the current round and mining.json. New tasks start at head difficulty (p=.5).",
            f"- Retire high: rounds_seen >= {params.rotation_n_min} and IRT head p > {show(params.rotation_retire_p)}. Low retirement is {low}.",
            "  Withdrawn active tasks leave outside k. `python -m sn120_v2.replicate rotation --mining-json <mining.json>",
            "  --round rNNNNNN` recomputes a decision from its public inputs.",
        ]
    return [
        f"- Base task-body catalog: {count} tasks in `sn120_v2/envs/{POOL_FILE.name}` (sha256 `{POOL_SHA256}`). This bundled catalog is",
        "  **STALE / test-only as an active list**: scoring draws from the live official-active pool in the start-here section, not from this file.",
        f'  For a live base task, scoring sends this instruction as the system message and the problem as the user message: "{MANDATE}"',
        f"- {removed} tasks of the earlier pool (sha256 `{POOL_V2_0_SHA256[:8]}…`) were removed because their key is wrong, the problem",
        "  is ambiguous or broken. The list is",
        f"  `sn120_v2/envs/{dropped_file.name}` in the code: {REPO}/blob/v2/v2/sn120_v2/envs/{dropped_file.name}.",
        "  A prompt that is one of the removed tasks is no longer a pool task. It has no official grade, and its reward is not compared,",
        "  same as any non-pool prompt (see the `min_pool_prompt_frac` line).",
        "- A prompt of your file is a pool task when it is the problem text, with or without that instruction and one",
        "  blank line before it. The official grader is `sn120_v2.envs.math_grader.grade(task, output, capped)`. It",
        "  grades model outputs in scoring and the rewards in your file. `task` is a `Task` or a mapping with string",
        "  `task_id`, `slice`, `problem` and `answer` fields.",
        *rotation,
    ]


def _server_command(params: Params) -> list[str]:
    """The command of one vLLM server (``gpu.evaluator.server_argv``), one option on a line.

    The address of the server is left out: it is local to the box and changes no score.
    """
    argv = server_argv("<directory of the base files>", 0, params, params.max_num_seqs)
    if not params.eval_merged:
        argv[argv.index("--max-loras") + 1] = LORA_TABLE  # a value of the round, not of the parameters: gpu.evaluator.lora_table
    start = argv.index("-m")
    options: list[list[str]] = []
    for word in argv[start + 2 :]:
        if word.startswith("--"):
            options.append([word])
        else:
            options[-1].append(shlex.quote(word))
    lines = [f"python -m {argv[start + 1]}", *("    " + " ".join(option) for option in options if option[0] not in LOCAL_OPTIONS)]
    return [line + " \\" for line in lines[:-1]] + lines[-1:]


def _scoring_lines(params: Params) -> list[str]:
    """The scoring of a round, step by step.

    Every word here follows ``worker.LocalRunner._evaluate`` (chunks, looks, the clock), ``gpu/evaluator.py``
    (servers, requests, outcome codes), the head of ``envs/math_grader.py`` (the steps of the grader) and
    ``judging.py`` (the estimator and the rules). When one of them changes, change this function.
    """
    # The messages of a task as the pool makes them. The instruction stands in section 6 as it is sent; JSON would double its backslashes.
    named = {MANDATE: "<the instruction above>"}
    messages = [message | {"content": named.get(message["content"], message["content"])} for message in Task("", "", "<the problem text>", "").messages()]
    body = chat_body(f"<{NULL_MODEL} or the lora_hash>", messages, 0, params) | {"seed": "<the seed of the rollout>"}
    grader = [
        f"- Grader: `sn120_v2.envs.math_grader.grade(task, output, capped)`, version `{GRADER_VERSION}`. `output` is the text of",
        "  the reply, with the special tokens kept. The strict format is: one `<think>...</think>` block first, then",
        "  exactly one balanced, non-empty `\\boxed{}` with nothing after it. math-verify compares the boxed answer with",
        "  the reference answer of the task. When the answer is not yet right, the lenient rules try again: P1 and P2",
        "  find a box that the strict format refused, and E1 to E7 accept other common ways to write the same answer.",
        "  That file states each rule and the version of each package that the grader needs; with another version",
        f"  the grader refuses to run. The grade is `{PASS}` or `{FAIL}`, or `{ERROR}` when the grader itself cannot decide: it cannot",
        f"  parse the reference, math-verify raises an error, or a time limit of the grader passes. Such an `{ERROR}` is",
        "  final: the text is not graded again. The grader does not know which model wrote a text.",
    ] if params.env == ENV_ID else []
    return [
        "### The scoring procedure",
        "",
        *([
            f"- Merged-candidate evaluation: {MERGED_EXPLANATION}",
            "  Each candidate has its own vLLM server for its merged base; null keeps the bf16 king base. A GPU serves one model at a time",
            "  and may switch after its in-flight work finishes. No runtime LoRA is loaded. The candidate's result records the merged base",
            "  manifest hash and install kernel; promotion refuses a fold whose base manifest differs.",
        ] if params.eval_merged else []),
        "This is everything that the box does to score a round, in the order in which it does it. The code is in four",
        "files: `sn120_v2/worker.py` (chunks, looks and the clock), `sn120_v2/gpu/evaluator.py` (servers, requests and",
        "outcome codes), `sn120_v2/envs/math_grader.py` (the grader) and `sn120_v2/judging.py` (the estimator and the",
        "rules). Section 10 has the command that runs this code on your machine.",
        "",
        f"- Servers: an idle GPU may prewarm its normal vLLM server for null. A GPU never starts vLLM while its training job",
        *([
            "  is active; after training exits it serves the candidate it trained, or null if it trained no candidate. Each merged",
            f"  model is served under its candidate's `lora_hash`; null is `{NULL_MODEL}`. The servers run with `HF_HUB_OFFLINE` set.",
            "  The vLLM version is the one that the `gpu` extra of `v2/pyproject.toml` names. The command of one merged server,",
        ] if params.eval_merged else [
            "  is active; after training exits it starts or reuses that same default-argv server. Each server",
            f"  holds the base of head M under the model name `{NULL_MODEL}`. The box loads each LoRA of the round into every",
            "  server with `/v1/load_lora_adapter`, with its `lora_hash` as the model name. The servers run with the",
            "  variable `VLLM_ALLOW_RUNTIME_LORA_UPDATING` set (vLLM needs it for that route) and with `HF_HUB_OFFLINE` set.",
            "  The vLLM version is the one that the `gpu` extra of `v2/pyproject.toml` names. `--max-loras` is the number of",
            "  batches of the round, trained or not: it is the same for every chunk of the round. The command of one server,",
        ]),
        "  without its local address:",
        "",
        "```",
        *_server_command(params),
        "```",
        "",
        "- Request: one POST to `/v1/chat/completions` for each model, each sample and each task of a chunk. The body",
        "  is the same for null M and for a LoRA, but for `model`:",
        "",
        "```json",
        json.dumps(body, indent=1, ensure_ascii=False),
        "```",
        "",
        f"- `model` is `{NULL_MODEL}` for null M and the `lora_hash` for a LoRA. The seed is the seed of the pairing rule above.",
        f"  Task i of the full draw (i counts from 0) goes to a free GPU according to the solo scheduler. A GPU may steal",
        *([
            "  another candidate's remaining block. Null M sample 0 and every LoRA use the same task, sample and seed.",
            f"- Null M (the king) runs {params.null_samples} sample(s) per task; every LoRA runs {params.samples_per_task}. Sample 0 has the same seed",
            "  for null M and every LoRA. Later king samples use their own seed and are not run for any LoRA. Only the adapter",
            "  and the serving GPU can differ between paired rollouts.",
        ] if params.null_samples_per_task is not None else [
            "  another candidate's remaining block. Null M and every LoRA use the same task, sample and seed; only the adapter",
            "  and the serving GPU can differ.",
        ]),
        f"- The box feeds {params.max_num_seqs} concurrent requests to each server (`max_num_seqs`), subject to the local file",
        "  descriptor limit. A server runs at most `--max-num-seqs` of them at a time; the",
        f"  others wait in the server. The time limit of one try of a request is {params.eval_time_budget_s} s (`eval_time_budget_s`),",
        "  or the time that is left to the stop time of the round, when that is less.",
        f"- Reply: with `finish_reason` `stop` the model ended by itself. A final `{END_OF_TURN}` is removed from the text,",
        f"  and the grader grades the text. With `finish_reason` `length` the model hit the token cap: the outcome is `{CAP}`",
        "  and the text is never graded. A reply of any other form is not usable.",
        "- A request is sent again after a failure of the connection, a time limit, an HTTP status of 500 or above, or",
        f"  a reply that is not usable: at most {ServeSettings().retries + 1} tries in all. After an HTTP status below 500 it is not sent again. A",
        f"  request with no usable reply has the outcome `{ERROR}`. One exception: when the stop time passed during the chunk",
        "  and a request has no reply, the whole chunk is not used (section 3).",
        *grader,
        "- A grade that is lost because a worker process of the grader died is not an outcome. The reply is graded again:",
        f"  at most {ServeSettings().grade_tries} grades in all. When a worker still dies, the chunk failed.",
        f"- Streaming: tasks are claimed in draw order by the solo scheduler and may be served or stolen by any free GPU.",
        "  Each model is graded in draw order;",
        "  a look is judged only after null and that model have all samples through the exact look size. Speculation",
        "  past a look is allowed, but results after a drop are discarded and never appear in the outcome strings.",
        f"- Cutoff blocks: for the stop-time prefix, tasks are grouped in blocks of {params.eval_chunk_tasks} tasks",
        "  (`eval_chunk_tasks`). Only a complete block shared by null and every open LoRA is used. This is not a",
        "  scheduling barrier (section 3).",
        "- A failure of the box in a chunk (a server died, a LoRA did not load, the grader failed) is not an outcome.",
        f"  The chunk runs again: at most {BOX_TRIES} runs in all. When each of them fails before the stop time, the box stops with an",
        "  error and the round has no result (section 4). A run that fails after the stop time ends the scoring, and",
        "  the chunk is not used.",
        "- Outcome strings: each model has one string for each sample" + (": null M has `null_samples_per_task` strings (or" if params.null_samples_per_task is not None else ". A string has one character for each task, in"),
        *([
            "  `samples_per_task` when it is null), and every LoRA has `samples_per_task`. A string has one character for each task, in",
        ] if params.null_samples_per_task is not None else []),
        f"  the order of the draw: `{PASS}`, `{FAIL}`, `{CAP}`, `{ERROR}`, or `{NOT_RUN}` for a task that was not run.",
        "- Estimator, in full: n is the number of tasks that the LoRA answered. They are the first n tasks of the draw.",
        f"  The pass rate of a model on a task is the share of its samples with `{PASS}`. The sums of the estimator above run",
        "  over these n tasks, with the weights w_t of the draw. When se is 0, z is 0.",
        *(["- Argmax mode has no early drops: every candidate is scored on the full draw, or the shared stop-limit prefix."]
          if params.crown_gate == "argmax_symmetric" else [
        "- Drop rule, in full: after each look but the last, the box computes z of each open LoRA on the tasks so far.",
        "  Look k has scored the share t_k of the draw. a_k = spent(t_k) - spent(t_(k-1)), with spent(t) = `drop_alpha` *",
        "  ln(1 + (e - 1) * t), and spent = 0 before the first look. c_k is the normal quantile of 1 - a_k. The LoRA is",
        "  dropped when (z + c_k) / sqrt(t_k) <= `z_bar`. No LoRA is dropped at a look with fewer than",
        f"  {params.min_scored_tasks} tasks (`min_scored_tasks`), or when its se is 0. A dropped LoRA answers no later chunk. When no LoRA is",
        "  open, the scoring ends.",
        ]),
        *([
            *([
                "- Argmax-symmetric win rule, in full: duplicates are removed first by the existing dedup, and the round uses one",
                "  round-wide training seed.",
                *_no_floor_lines(params),
                *([
                    "  Merged evaluation is unchanged. The highest mean pass rate among the king and the candidates wins; the king stays",
                    "  if it is best (ties go to the king, then to the earlier queue position). There is no z threshold; the old z bars are",
                    f"  retired. {'`z_bar` and `z_field_bar` are ignored.' if params.z_crown is None else '`z_field_bar` is ignored; `z_bar` still gates confirmation.'} Early drops are disabled, so every candidate is scored on the full",
                    "  draw or shared stop-limit prefix. The cap-hit (`cap_hit_floor`/`cap_hit_margin`), full-draw, cover and",
                ] if params.crown_bar == 0 else [
                    *([
                    "  Merged evaluation is unchanged. Is-better test: each round adds the clipped paired delta to the entry's",
                    "  evidence; it crowns at the crown bound after the minimum rounds (section 6). There is no z bar;",
                    ] if params.sprt_mixture else [
                    "  Merged evaluation is unchanged. SPRT running score: each round adds a step from the clipped paired z to the",
                    "  entry's running score; it crowns at the upper bound after the minimum rounds (section 6). There is no z bar;",
                    ]),
                    "  `z_bar` and `z_field_bar` are ignored. Early drops are disabled, so every candidate is scored on the full draw or",
                    "  shared stop-limit prefix. The cap-hit",
                    "  (`cap_hit_floor`/`cap_hit_margin`), full-draw, cover and",
                ] if params.sprt else [
                    "  Merged evaluation is unchanged. A LoRA crowns only with the highest delta among entries with delta above the tie",
                    f"  tolerance ({show(TIE_TOLERANCE)}) AND z strictly above {crown_name(params)} ({show(params.crown_bar)}). `z_field_bar` is ignored. Early",
                    "  drops are disabled, so every candidate is scored on the full draw or shared stop-limit prefix. The cap-hit",
                    "  (`cap_hit_floor`/`cap_hit_margin`), full-draw, cover and",
                ]),
                "  `min_scored_tasks` checks are anti-gaming pre-filters, not z gates. Here mean pass rate is the HT-weighted mean of",
                "  per-task pass rates using the draw's sampling weights; each king task rate is the mean of its null runs, and",
                f"  `{CAP}` counts as not-pass. Threshold calibration is provisional.",
            ] if params.crown_gate == "argmax_symmetric" else [
            "- Field-median win rule, in full: duplicates are removed first by the existing dedup, and the round uses one",
            "  round-wide training seed.",
            *_no_floor_lines(params),
            "  For each task t, m_t is the median of the per-task pass rates of the deduped scoring batches plus the king;",
            "  an even 0/1 split gives 0.5. A batch dropped early contributes only",
            "  on tasks it ran. For your scored tasks, d_t = your pass rate - m_t; `field_delta` is the weighted mean of d_t",
            "  and `field_se` its standard error, with the same weights as the king estimate. `field_z` = `field_delta` / `field_se`,",
            "  or 0 when `field_se` is 0. Crown only when `field_z` > `z_field_bar` AND paired z",
            f"  against the king > `z_bar`. The highest delta among eligible LoRAs wins; otherwise the king stays. The old z {show(RETIRED_KING_Z_BAR)}",
            "  king-only bar is retired. The thresholds are provisional and will be recalibrated.",
            ]),
        ] if params.crown_gate != "king" else []),
        "- Win rule, in full. A LoRA is eligible when all of these are true. It has an outcome for every task of the",
        "  draw, or, when the stop time ended the scoring, for every task that null M has an outcome for; a LoRA that",
        "  was dropped at a look does not. n is at least `min_scored_tasks`.",
        *(["  Its se must be positive; its running score then moves by the step of section 6." if params.sprt else
           "  its delta above the king must be greater than the tie tolerance" + (f" ({show(TIE_TOLERANCE)}), and its se must be positive and z strictly above {crown_name(params)} ({show(params.crown_bar)})." if params.crown_bar > 0 else ".")] if params.crown_gate == "argmax_symmetric"
          else ["  z > `z_bar` AND `field_z` > `z_field_bar`."] if params.crown_gate == "field_median" else ["  z > `z_bar`."]),
        "  (its count of",
        *([
            f"  `{CAP}`) / (n x LoRA sample count) <= max(`cap_hit_floor`, (the count of `{CAP}` of null M on the same n tasks) / (n x king sample count) +",
            "  `cap_hit_margin`), where the LoRA denominator is n x `samples_per_task` and the null M denominator is n x its number of",
            "  outcome strings. Each side is divided by its own denominator. This test uses exact fractions of whole counts, and each parameter as the",
        ] if params.null_samples_per_task is not None else [
            f"  `{CAP}`) / rollouts <= max(`cap_hit_floor`, (the count of `{CAP}` of null M on the same n tasks) / rollouts +",
            "  `cap_hit_margin`), where rollouts = n x `samples_per_task`. This last test uses exact fractions of whole counts, and each parameter as the",
        ]),
        "  decimal number that is written here: a share exactly on the limit passes.",
        f"- Cover, in full: (rollouts - the count of `{ERROR}`) / rollouts >= `min_cover`, as exact fractions, for null M on the",
        "  tasks that it answered and for a LoRA on its n tasks.",
        "- Winner: the eligible LoRAs are read in queue order. A later LoRA takes the place of the best one so far",
        f"  only when its delta is higher by more than {show(TIE_TOLERANCE)}.",
        "- The box does not pick the winner. The controller computes every score again from the outcome strings",
        "  (`sn120_v2.judging.decide`). The round file (section 9) holds the draw with its weights (`draw`), the outcome",
        "  strings of null M (`null_outcomes`) and those of the winner (`winner_outcomes`). With",
        "  `sn120_v2.judging.score_entry` you can compute the scores of the winner again. The round file also holds",
        "  the outcome strings of every other entry that was scored (`entry_outcomes`: queue position, UID, hotkey,",
        "  LoRA hash, one string per sample). After the round closes, the eval rollouts (prompt, completion text,",
        "  extracted answer and outcome for each task and sample) of null M (`public/rollouts/gate/<round_id>/head.jsonl.gz`),",
        "  the winner (`winner.jsonl.gz`) and every scored entry (`entries/<queue_pos>.jsonl.gz`) are published,",
        "  listed with sizes and sha256 in `public/rollouts/gate/<round_id>/meta.json`. Training batches stay private;",
        "  only the winner's batch is published (`public/rounds/<round_id>/batch.json`).",
        "- What a scoring of your own repeats: the draw and its weights, the seed and the body of each request, the",
        "  grade of a given text (but for a time limit of the grader), and each formula above. It does not repeat the",
        "  text of a rollout: the same request with the same seed can give another text on another machine or at",
        "  another time, and no run has measured how often. So your outcome strings and your delta can differ from",
        "  those of the box. The tests of the code start no vLLM server: they put a stand-in in its place. The box",
        "  runs vLLM on GPUs.",
    ]


def _no_floor_lines(params: Params) -> list[str]:
    return [
        f"  There are no minimum-signal or update-norm floors (`min_signal_rollouts` {params.min_signal_rollouts},",
        f"  `min_step_norm` {show(params.min_step_norm)}); only non-finite or stored null updates and duplicates are removed.",
    ] if params.min_signal_rollouts == 1 and params.min_step_norm == 0 else []


def _win_rule_lines(params: Params) -> list[str]:
    if params.crown_gate == "king":
        return [
            f"- Win rule: z is strictly above {show(params.z_bar)} (beat M by more than that many standard errors), on at least",
            f"  {params.min_scored_tasks} tasks, with no correction for the number of LoRAs. The cap-hit rate of the LoRA may",
            f"  not be above max({show(params.cap_hit_floor)}, null M cap-hit rate + {show(params.cap_hit_margin)}).",
        ]
    if params.crown_gate == "argmax_symmetric":
        return [
            "- Win rule (`crown_gate` = `argmax_symmetric`): duplicates are removed first (the existing dedup), and the round has one",
            "  round-wide training seed.",
            *_no_floor_lines(params),
            *([
                "- Merged evaluation is unchanged. The highest mean pass rate among the king and the candidates wins; the king stays if",
                "  it is best (ties go to the king, then to the earlier queue position). There is no z threshold; the old z bars are retired.",
                f"  {'`z_bar` and `z_field_bar` are ignored.' if params.z_crown is None else '`z_field_bar` is ignored; `z_bar` still gates confirmation.'} Early drops are disabled: every candidate is scored on the full draw, or the",
            ] if params.crown_bar == 0 else [
                "- Merged evaluation is unchanged. A LoRA crowns only with the highest delta among entries with delta above the tie tolerance",
                f"  ({show(TIE_TOLERANCE)}) AND z strictly above {crown_name(params)} ({show(params.crown_bar)}). `z_field_bar` is ignored. Early drops are",
                "  disabled: every candidate is scored on the full draw, or the",
            ]),
            "  shared stop-limit prefix. The cap-hit (`cap_hit_floor`/`cap_hit_margin`), cover, full-draw and `min_scored_tasks` checks",
            "  are anti-gaming pre-filters, not z gates. Here mean pass rate is the HT-weighted mean of per-task pass rates using",
            f"  the draw's sampling weights; each king task rate is the mean of its null runs, and `{CAP}` counts as not-pass.",
            "  Between eligible candidates, the highest delta wins and a tie goes to the earlier queue position.",
        ]
    return [
        "- Win rule (`crown_gate` = `field_median`): duplicates are removed first (the existing dedup), and the round has one",
        "  round-wide training seed.",
        *_no_floor_lines(params),
        "- Per task t, the field median m_t is the median of the per-task pass rates of the deduped scoring batches plus the king.",
        "  With an even number of members, the two middle values are averaged (0.5 for a 0/1 split). A batch dropped at an",
        "  early look contributes only on the tasks it ran. On your scored tasks, d_t = your pass rate - m_t; `field_delta` is",
        "  the weighted mean of d_t and `field_se` its standard error, using the same sampling weights as the king estimate.",
        "  `field_z` = `field_delta` / `field_se`, or 0 when `field_se` is 0. There is no task re-weighting.",
        f"- To crown, you need `field_z` > `z_field_bar` ({show(params.z_field_bar)}) AND paired z against the king > `z_bar`",
        f"  ({show(params.z_bar)}), on at least {params.min_scored_tasks} tasks. The cap-hit limit is",
        f"  max({show(params.cap_hit_floor)}, null M cap-hit rate + {show(params.cap_hit_margin)}), as before. The old z {show(RETIRED_KING_Z_BAR)}",
        "  king-only bar is retired. These thresholds are provisional and will be recalibrated.",
    ]


def _anchor_lines(params: Params) -> list[str]:
    """Anchors (easy-task regression check). No text while ``anchor_n`` is 0."""
    if params.anchor_n <= 0:
        return []
    high = round(params.anchor_n * params.anchor_hi_share)
    return [
        "- Anchors (easy-task regression check): rotation retires tasks the head solves, so each round also scores up to",
        f"  `anchor_n` ({show(params.anchor_n)}) anchors: retired tasks only (never active, reserve or candidate tasks), not withdrawn,",
        "  not rejected by the pool quality guard, whose body resolves, and whose measured head record while active (passes /",
        f"  rollouts) has at least `anchor_min_rollouts` ({show(params.anchor_min_rollouts)}) rollouts and a pass rate of at least",
        f"  `anchor_min_p` ({show(params.anchor_min_p)}). The record is the measured one, not the IRT estimate. The pending crown's",
        ("  training prompts are excluded from the gate draw (in SPRT mode there is no pending crown, so none are). Up to "
         if params.sprt else "  training prompts are excluded from the gate draw. Up to ")
        + f"{high} anchors come from records of at least `anchor_hi_p` ({show(params.anchor_hi_p)}), a share of",
        f"  `anchor_hi_share` ({show(params.anchor_hi_share)}); the rest from [`anchor_min_p`, `anchor_hi_p`); a short stratum is filled from the other.",
        "  Within a stratum the rank is sha256(\"<round_seed>|anchor|<task_id>\"), smallest first. The round seed is taken after",
        "  the round's batches are frozen. The `n_tasks` gate draw is unchanged; anchors are added at evenly spaced, seed-offset",
        "  positions, weight 1, and the round names them (`round.anchors`, `draw.anchor_ids`, rollout rows with `anchor: true`).",
        ("- Anchors never count toward delta, se, z, the running score, the cover/cap/full-draw checks, the IRT update, rotation,"
         if params.sprt else "- Anchors never count toward delta, se, z, the cover/cap/full-draw checks, confirmation, the IRT update, rotation,"),
        "  retirement or admission, and a retired anchor stays retired. The box scores the whole task list, so the KL sample",
        "  may include anchor rollouts (KL measures divergence from the head only). Per entry, the anchor delta, se and z use",
        "  the estimator above on the anchors scored by that entry (each weight 1). Veto (one-sided): an otherwise-eligible entry",
        f"  is not eligible when at least `anchor_min_scored` ({show(params.anchor_min_scored)}) anchors were scored, se > 0 and anchor z is",
        f"  strictly below -`anchor_z_veto` (-{show(params.anchor_z_veto)}); "
        + ("in SPRT mode that is a gate failure: the entry is dropped, unpaid (section 6). With fewer anchors" if params.sprt else
           "the next-best eligible entry may win. With fewer anchors"),
        "  scored the check is \"not evaluated\" and vetoes nothing.",
    ]


def _payout_lines(doc: Mapping[str, Any], params: Params) -> list[str]:
    """The payout rule and the paid set that survives its simulation, newest first."""
    paid = doc.get("paid_kings") or []
    if not params.null_prune_from_round:
        return [
            f"- A round with no winner changes nothing in the payout: the window of the last {params.kings_window} kings keeps being",
            "  paid.",
            *(rows_table(paid, ("uid", "round_id")) if paid else ["There is no paid king yet."]),
        ]
    return [
        f"- From `{params.null_prune_from_round}`, each round with no new king (the king held) removes the oldest king from the paid set, down to one.",
        f"  A new king joins the paid set (and pushes out the oldest if {params.kings_window} are paid). Pruned kings return only by winning again."
        if not params.confirm_next_round else
        f"  A confirmed king joins the paid set at confirmation (and pushes out the oldest if {params.kings_window} are paid); there is no back-payment.",
        "  Pruned kings return only by winning and confirming again." if params.confirm_next_round else "",
        "  Rounds without a decision (operator stop, failure) do not prune. Paid kings split the weight equally.",
        "- Current paid set, newest first. Registration of each winning hotkey is checked when the writer sets weights.",
        *(rows_table(paid, ("uid", "round_id")) if paid else ["There is no paid king yet."]),
    ]


def _confirmation_record_lines(doc: Mapping[str, Any], params: Params) -> list[str]:
    """Descriptive paired-test history, rendered from the same object as mining.json and its public mirror."""
    stats = doc.get("confirmations") or {}
    rows, total = stats.get("rows") or [], stats.get("total") or {"n": 0, "paid": 0, "rate": None, "pending": 0, "no_decision": 0}

    def z(value: Any) -> Any:
        return f"{value:.3f}" if value is not None else "none"

    def delta(value: Any) -> Any:
        return f"{value:.4f}" if value is not None else "none"

    def rate(value: Any) -> Any:
        return f"{round(100 * value)}%" if value is not None else "none"

    def band_table(entries: Sequence[Mapping[str, Any]]) -> list[str]:
        return table(("band", "n", "paid", "rate"),
                     [(row["band"], row["n"], row["paid"], rate(row["rate"])) for row in entries])

    return [
        "### Crown confirmation record",
        "",
        *([f"History only: this record and its rule apply ONLY to crowns made before {SPRT_GO_LIVE} (SPRT go-live). Crowns since",
           "then are paid immediately at the crown, with no next-round test (section 6 and `sprt` in mining.json). For those",
           "earlier crowns: each applied crown, its original paired z and delta, and the fresh paired test in the next round",
           "that decided payment; such a crown was paid only if that test passed."] if params.sprt else
          ["After-the-fact record: each applied crown, its original paired z and delta, and the fresh paired test in the next round",
           "that decides payment. A crown is paid only if that test passes."]),
        "Crowns before the confirmation rule are omitted. `pending` has no next-round test yet; `no_decision` means that test",
        "could not run for an infrastructure reason and nothing was scored, so it is unpaid and has null confirmation z/delta.",
        *([f"Such a crown can be re-armed for a later round, up to {REARM_MAX} times in total per crown; a re-armed crown shows as",
           "`pending` again."] if params.merge_after_confirm else []),
        "Bands, cumulative rows and the total rate include only completed paid/unpaid tests. A crown that is no longer in the",
        "current paid window still has `paid=true`: this records the result of its test, not a separate or new payout rule.",
        "",
        *band_table(stats.get("bands") or []),
        "",
        *table(("minimum original z", "n", "paid", "rate"),
               [(f"{row['min_z']:.2f}".rstrip("0").rstrip(".") + (".0" if row["min_z"] == int(row["min_z"]) else ""),
                 row["n"], row["paid"], rate(row["rate"])) for row in stats.get("cumulative") or []]),
        "",
        f"Resolved tests: {total.get('n', 0)}; paid: {total.get('paid', 0)}; rate: {rate(total.get('rate'))}. "
        f"Pending: {total.get('pending', 0)}; no_decision: {total.get('no_decision', 0)}. "
        f"Lowest paid original z: {z(stats.get('lowest_paid_z'))}; highest unpaid original z: {z(stats.get('highest_unpaid_z'))}.",
        *(["This record is descriptive, from the rule before the SPRT running score. The current rule is in section 6 and in "
           "`sprt` of mining.json."] if params.sprt else
          ["This record is descriptive, not a rule change. The crown bar is unchanged: strict "
           f"`z > {show(params.z_bar)}`."] if params.z_crown is None else
          [f"This record is descriptive, not a rule change. The crown bar is strict `z > {show(params.z_crown)}` (`z_crown`); "
           f"the confirmation bar is strict `z > {show(params.z_bar)}` (`z_bar`)."]),
        "",
        "Last 30 crowns, newest first. `confirmation z` and `confirmation delta` are the next round's fresh paired test.",
        "",
        *table(("round_id", "uid", "z", "delta", "status", "confirmed", "confirmation z", "confirmation delta", "paid"),
               [(row["round_id"], row["uid"], z(row["z"]), delta(row["delta"]), row["status"], show(row["confirmed"]),
                 z(row["confirmation_z"]), delta(row["confirmation_delta"]), row["paid"]) for row in rows[:30]]),
        f"Machine-readable record: `{layout.CONFIRMATION_STATS}`; the same object is `confirmations` in mining.json.",
        *(["In SPRT mode mining.json also has `confirmations_note` next to `confirmations`, saying that it is this history. The",
           "machine-readable current rule is `contract.sprt`; `contract.crown_confirmation` is kept only as a retired marker",
           f"(`enabled: false`, `retired: true`, `retired_at` {SPRT_GO_LIVE}, `replaced_by` `contract.sprt`)."] if params.sprt else []),
        "",
    ]


def _judging_lines(doc: Mapping[str, Any], params: Params) -> list[str]:
    kings, keys, url = doc.get("kings") or [], object_keys(), doc["contract"]["public_url"]
    beneficiaries = "paid king" if params.null_prune_from_round else "king of the window"
    snapshots = {"the open round": (doc.get("round") or {}).get("irt_snapshot_id"), "the last closed round": doc.get("irt_snapshot_id")}
    where = [
        f"- Snapshot of {name}: id `{found}`, object `{layout.irt_snapshot(found)}`" + (f", {url}/{layout.irt_snapshot(found)}" if url else "")
        for name, found in snapshots.items() if found
    ]
    looks, n = params.look_sizes(), params.n_tasks
    mass = ([
        f"- The IRT sampler gives each task a mass in proportion to sqrt(p(1 - p)), where p is the head's predicted pass rate on it, mixed with a uniform share of {show(params.irt_explore_frac)} over all tasks. Every task keeps a mass above zero; the published weights 1/pi keep the estimate unbiased.",
    ] if params.irt_draw_rule == "sqrt_fisher" else [
        f"- The IRT sampler gives each task a mass in proportion to p(1 - p), where p is the head's predicted pass rate on it (the Fisher information of the task under the Rasch model), mixed with a uniform share of {show(params.irt_explore_frac)} over all tasks. Every task keeps a mass above zero; the published weights 1/pi keep the estimate unbiased.",
    ]) if params.irt_draw_rule in ("fisher", "sqrt_fisher") else [
        f"- The IRT sampler favours tasks where the predicted pass rate of the head is from {show(params.irt_middle_band[0])}",
        f"  to {show(params.irt_middle_band[1])}, and keeps {show(params.irt_explore_frac)} of the draw for new tasks.",
    ]
    drops = [
        f"{params.z_bar * math.sqrt(size / n) - drop_margin(look, n, params):.3f} after {size} tasks"
        for look, size in enumerate(looks[:-1])
    ] or "no early look"
    separate_king = params.null_samples_per_task is not None
    return [
        "## 6. Judging",
        "",
        "- All tasks are public. There is no hidden task set.",
        *_pool_lines(params),
        *([
            f"- Draw: {params.n_tasks} tasks from the public pool of `{params.env}`. The king (null M) has {params.null_samples} sample(s)",
            f"  per task; every LoRA has {params.samples_per_task}.",
        ] if separate_king else [
            f"- Draw: {params.n_tasks} tasks from the public pool of `{params.env}`, {params.samples_per_task} sample(s) per task.",
        ]),
        "  The draw is a fixed function of the public sampler snapshot and the public round seed. Both are frozen at",
        f"  round start. Rebuild a draw with `{draw_from_snapshot.__module__}.{draw_from_snapshot.__name__}(snapshot,",
        "  round_seed, n_tasks)`.",
        *mass,
        *([
            "- Pairing: null M sample 0 and every LoRA run the same tasks with the same seeds. Later null M samples are king-only.",
        ] if separate_king else [
            "- Pairing: the null copy of M and every LoRA run the same tasks with the same seeds. The seed of rollout j",
        ]),
        f"  The seed of rollout j on a task is the first {SEED_BITS} bits of sha256(\"<round_seed>|<task_id>|<j>\"), as a whole number; j counts from 0." if separate_king else f"  on a task is the first {SEED_BITS} bits of sha256(\"<round_seed>|<task_id>|<j>\"), as a whole number; j counts from 0.",
        f"- Decode: temperature {show(params.temperature)}, top_p {show(params.top_p)}, top_k {params.top_k}, {params.dtype},",
        f"  at most {params.max_output_tokens} output tokens and {params.max_context_tokens} prompt + output tokens.",
        f"- Outcome of a rollout: `{PASS}` pass, `{FAIL}` fail, `{CAP}` hit the token cap (not passed), `{ERROR}` our",
        "  infrastructure failed (not passed, stays in the count).",
        *([
            "- Estimator: d_t = lora_pass_t - mean(king_samples_t), where lora_pass_t and each king sample are 1 for PASS and 0 otherwise. delta = sum(w_t * d_t) / sum(w_t), with the",
            "  published sampling weights w_t. se = sqrt(n / (n - 1) * sum((w_t * (d_t - delta))^2)) / sum(w_t). z = delta / se.",
            "  Conditional on task and sample-0 pairing, Var(d_t) = Var(lora_t) + Var(king_t)/k - 2Cov(lora_t, king_t),",
            "  for k king samples. The realized-d spread retains the same design-based standard error with HT weights.",
        ] if separate_king else [
            "- Estimator: d_t = LoRA pass rate - null M pass rate on task t. delta = sum(w_t * d_t) / sum(w_t), with the",
            "  published sampling weights w_t. se = sqrt(n / (n - 1) * sum((w_t * (d_t - delta))^2)) / sum(w_t). z = delta / se.",
        ]),
        *(mixture_rule_lines(params) if params.sprt_mixture else sprt_rule_lines(params) if params.sprt else _win_rule_lines(params)),
        *_anchor_lines(params),
        *(["  With no crown, M stays and there is no new king."] if params.sprt else [
        "- The eligible LoRA with the highest delta wins. A tie goes to the miner that was earlier in the queue.",
        "  With no eligible LoRA, M stays and there is no king. There is no second confirmation round."
        if not params.confirm_next_round else
        "  With no eligible LoRA, M stays and there is no new crown."]),
        *([
            *([
                "- Paired crown confirmation with merge after confirmation (`confirm_next_round`, `merge_after_confirm`): a winner of",
                "  round r is not merged into the head. Its LoRA is folded into a candidate that is not served for training; payout waits.",
                "  In round r+1 miners train on and are judged against the unchanged head, which is null M.",
                f"  The candidate (the unchanged head plus the crown's LoRA, folded) and the unchanged head each run {params.null_samples} fresh",
                "  samples per task on the same draw. Below, new is the candidate and parent is the unchanged head.",
            ] if params.merge_after_confirm else [
                f"- Paired crown confirmation (`confirm_next_round`): a winner of round r is applied, folded and served immediately, but payout waits.",
                f"  In round r+1, the old parent and the installed new head each run {params.null_samples} fresh samples per task on the same draw.",
            ]),
            "  Parent sample k uses exactly the same seed and sampling configuration as new-head null sample k on each task.",
            "  For each task, new_mean_t and parent_mean_t average their respective samples; d_t = new_mean_t - parent_mean_t.",
            "  delta is the weighted mean of d_t; SE uses the paired-difference estimator above on those differences of sample means.",
            "  Round r's winner outcomes are never inputs to confirmation.",
            f"  Confirm only when the weighted mean of new_pass - old_pass exceeds TIE_TOLERANCE ({show(TIE_TOLERANCE)})"
            + (f", fresh paired z is strictly above `z_bar` ({show(params.z_bar)}), and the pending crown's recorded crown-round z is"
               f" strictly above `z_bar` ({show(params.z_bar)}). z == `z_bar` fails on both rounds. Exact ties and losses fail."
               if params.crown_gate == "argmax_symmetric" and params.z_bar > 0 else
               ". Exact ties and losses fail. SE and diagnostic z are published, but neither is a threshold."),
            "  Missing parent files or parent-scoring failures are unpaid",
            *([
                "  no_decision, not confirmation and not a round failure. A crown that fails its confirmation (a scored test that does not",
                "  pass, or a `failed:` check) is discarded and never touches the head. When an infrastructure failure of the validator",
                "  leaves the confirming round itself with no decision and no task scored, the crown is unpaid, re-armed and re-tested in",
                f"  a following round, up to {REARM_MAX} times in total per crown. It is re-tested on the unchanged head only; if the head",
                "  moved it is discarded. An undecided crown that is not re-armed, or is undecided after its last allowed retry, is",
                "  discarded unpaid. The head never takes a crown until its confirmation passes; no_decision stays unpaid unless a later retry",
                "  confirms. A confirmed crown's candidate becomes the head at its confirmation (head.json, mining.json head_chain).",
                "  A crown that was folded into the head before this rule (a legacy pending crown) and then fails or has no decision is reverted:",
                "  the head goes back to that crown's parent while the crown is still the head tip.",
                "  The previous pending crown resolves first; then round r+1's own winner (z > z_crown against the unchanged head) becomes the",
                "  next pending crown, re-tested in round r+2 on the head that is current then.",
            ] if params.merge_after_confirm else [
                "  no_decision, not confirmation and not a round failure. A failed or undecided crown stays installed and is the next training base.",
                "  The previous pending crown resolves before a new winner applies; every new crown becomes the next pending crown.",
            ]),
            "  Only a confirmed king joins the paid set, at its confirmation; the confirming round pays it no back-payment.",
            "  The pending crown's winner-batch prompts are mapped, by exact problem text with or without the mandate prefix",
            "  (task.batch_prompt()), to task ids in the base pool and in every reserve pool, including archived reserve tasks,",
            "  and those task ids are excluded before the shared draw.",
            "  Unmapped prompts are skipped without blocking round open. With no pending crown the draw is unchanged; disabled mode is immediate apply-and-pay.",
            "  Every confirming round publishes new_head_pass_rate, old_head_pass_rate, n_tasks, delta, se, diagnostic z, paid and",
            "  payout_status (paid for a confirmed king, otherwise unpaid) in round.json and mining.json's round/history confirmation",
            "  block, including unavailable or failed parent cases. parent_outcomes is public too; parent rollout archives are optional.",
        ] if params.confirm_next_round else []),
        *(["- Looks: scores are checked after " + show(looks) + " tasks. The win rule runs only at the last look. Argmax-symmetric has",
           "  no early drops: looks drop no one on this gate."]
          if params.crown_gate == "argmax_symmetric" else [
              f"- Looks: scores are checked after {show(looks)} tasks. The win rule runs only at the last look. An early",
              "  look can only drop a LoRA that can no longer reach the win bar: after a share t of the tasks, it is",
              f"  dropped when (z + c) / sqrt(t) <= {show(params.z_bar)}. c comes from a Pocock-type alpha-spending function with",
              f"  total level {show(params.drop_alpha)}. For this draw, a LoRA is dropped when z is at or below: {show(drops)}.",
          ]),
        "- When the time limit of the round stops the scoring, the win rule runs on the tasks scored by then, with no",
        f"  further look. With fewer tasks than the first look, there is no decision: `{NOT_SCORED}` (section 3).",
        f"- If fewer than {show(params.min_cover)} of the rollouts of a LoRA resolve without an infrastructure error, its entry is",
        f"  `{NO_DECISION}`. If that is so for null M, every scored entry of the round is `{NO_DECISION}`. Neither is counted as a",
        "  failure for the seat (section 4).",
        f"- After {params.fold_every_k} applied winner(s), the stacked LoRAs are folded into a new base."
        + (
            " The validator publishes the LoRAs and the sha256 of every file of the new base and of the new fp32 master. It"
            " publishes the files themselves only for a checkpoint head (section 1)."
            if doc.get("head_chain")
            else ""
        ),
        "",
        *_scoring_lines(params),
        "",
        "## 7. Payout",
        "",
        (f"- A king is a crowned entry (section 6), applied and paid in its crown round. The window is the last {params.kings_window}"
         "  distinct king UIDs. Entries that carry, restart or are dropped are never paid."
         if params.sprt else
         f"- A king is a round winner that was applied. The window is the last {params.kings_window} distinct king UIDs. A UID that wins"
         "  again has one place in the window, with its newest win."
         if not params.confirm_next_round else
         f"- A king is a round winner that was applied and then confirmed in the next round. The window is the last {params.kings_window}"
         "  distinct king UIDs. Pending and failed crowns are never paid. A confirmed UID that wins again keeps one place, with its newest win."),
        f"- Each {beneficiaries} gets an equal share of all the weight, while the hotkey that won is still registered",
        "  on that UID: 1 / (the number of such kings).",
        "- The share of a paid king that is no longer registered is split among the other registered paid kings."
        if params.null_prune_from_round else
        "- The share of a king that is no longer registered is split among the other registered kings of the window.",
        *_payout_lines(doc, params),
        f"- No burn, in any case: no weight goes to UID {params.burn_uid} or to the owner as a fallback. If no {beneficiaries} is",
        "  registered, the writer sets nothing and the last valid weights stay on chain.",
        f"- One writer sets the weights, with one attempt each {params.weights_cadence_s} s. If the chain read fails or is not complete, or",
        "  the state does not load, that attempt sets nothing and the last valid weights stay on chain.",
        "- A newly paid king first gets weights from the next hourly write (:05 UTC); with commit-reveal that shows in",
        "  incentive one to two epochs later (about 1–2.5 h after the round closes).",
        "",
        *(rows_table(kings, KING_COLUMNS) if kings else ["There is no king yet."]),
        "",
        *_confirmation_record_lines(doc, params),
        "",
        "## 8. The IRT snapshot",
        "",
        "The task table of the sampler is public for every round. It is one JSON object for each snapshot id:",
        f"`{keys['irt_snapshot']}`. mining.json names the id (`irt_snapshot_id`); it does not hold the table.",
        "",
        *(where or ["- No round has used a snapshot yet. The first round names its snapshot in section 3."]),
        f"- Model: {MODEL}. The object holds the ability of each head and LoRA, and for each task: {show(TASK_COLUMNS)}.",
        f"- Mass rule: {MASS_RULES[params.irt_draw_rule]}.",
        f"- Draw rule: {DRAW_RULE}.",
        "- A round names its snapshot (`irt_snapshot_id`) and its seed (`round_seed`) in section 3, in `history` and in",
        "  its round file. With the snapshot object and the round seed you can rebuild the draw of the round.",
        "",
        "## 9. Objects and how to verify them",
        "",
        *table(("object", "key"), keys.items()),
        "",
        "- A file set (base, fp32 master, LoRA) has the id sha256(canonical JSON of {file name: sha256}). Check each",
        "  file hash, then the id. The fp32 master has its own prefix: do not put it in the directory of the base.",
        "- `version_id` of a head is the sha256 of the canonical JSON of the head object without `version_id`.",
        "- Only a crowned/applied winner has a public batch, and with it public `train` values. For every other entry the round file",
        "  shows the decision, batch sha256 and available scores. `duplicate` and `null_update` are charged and cannot",
        "  win or be paid. Duplicate clusters publish only the identity and comparison fields listed in section 5; they",
        "  never publish batch content. Waiting seats get only their own stored-file SHA256 and verdict check time,",
        "  never stage counts, SFT counts or SFT verification details. Losing entries likewise expose no stage plan.",
        f"- `{layout.WINNER_STATS}` is `{WINNER_STATS_SCHEMA}`: integer Unix UTC `generated_at` and a newest-first",
        f"  `winners` list covering the same last {HISTORY_PREVIEW} closed rounds as `mining.json` (not an all-time archive). Each row",
        "  has `round_id`, `uid`, `hotkey`, `applied_at`, `z`, `delta`, `se`, `head`, `lora`, `batch_sha256`,",
        "  `batch_prompts`, `batch_rollouts`, `batch_format`, winner-only `train`, `batch_url`, and confirmation/paid",
        "  flags already in state. `batch_url` is the public `public/rounds/<round_id>/batch.json` object.",
        *([f"  The confirmation flags come from the next-round confirmation rule, which applied only to crowns before {SPRT_GO_LIVE};",
           "  a crown since then is paid at the crown (`contract.sprt`)."] if params.sprt else []),
        "  When readable and SHA-verified, optional best-effort fields are `group_count`, `boxed_frac` (exactly one final",
        "  balanced nonempty `\\boxed{}`), `output_chars_p50` (median Python character count, not tokens),",
        "  `prompt_sources` (per-prompt source-prefix counts including `unmapped`) and `prompt_band` (mapped prompt",
        "  counts `low`, `middle`, `high` by that crown round's IRT middle band; absent for non-band IRT).",
        "  Missing, unreadable or mismatched public data omits these fields and never blocks publication.",
        f"  `{layout.WINNER_STATS_ALIAS}` at the site root is byte-identical to `{layout.WINNER_STATS}`.",
        "  Losing, waiting, queued, invalid and unapplied batches are never read for these fields or represented here.",
        "- In a round file each entry has a `reason`. The round has a `note`, and a `reason` when it has a result. The",
        f"  `note` is empty unless the round had no result or has the outcome `{ABANDONED}` (section 4). These texts give a",
        "  cause in words, for a person to read: the class of an error and its message. Before the validator",
        f"  publishes such a text, a marker replaces each part that it takes for private (`{CUT_SECRET}`,",
        f"  `{CUT_LOGIN}`, `{CUT_QUERY}` for the query string of a link, `{CUT_ADDRESS}` for an IP address), and a",
        f"  text of more than {TEXT_LIMIT} characters is cut there and ends with a note of how many characters were cut. The",
        "  same rule applies to the `reason` of a round in mining.json and in section 3. To decide what applies to your",
        "  seat, read `outcome` and `status`, not the words of a text.",
        *(
            [
                "- The LoRA of a winner has a download link while it is stacked on the head, and after its fold for as long",
                "  as a rebuild of the head needs it: until a newer head is a checkpoint (section 1).",
            ]
            if doc.get("head_chain")
            else [
                "- The LoRA of a winner has a download link only while it is stacked on the head (section 1). After the fold",
                "  (section 6) it is part of the new base, and there is no link for the LoRA alone.",
            ]
        ),
        "",
        *_replicate_lines(doc, params),
    ]


def _replicate_lines(doc: Mapping[str, Any], params: Params) -> list[str]:
    """Section 10: the local train-and-score tool, ``python -m sn120_v2.replicate``.

    The publisher does not import that module (it needs the GPU install). A test parses each command of this
    text with the parser of the tool, and checks that the document and the backend function exist.
    """
    mining = f"{doc['contract']['public_url'] or '<the public address>'}/{layout.MINING_JSON.rsplit('/', 1)[-1]}"
    tool = f"python -m {REPLICATE_MODULE}"
    return [
        "## 10. Train and score your batch at home",
        "",
        f"`{tool}` takes your file, checks it as the validator does, trains the LoRA from head M, scores the",
        "LoRA and null M on the tasks of a round, and judges the result with the win rule. It has no training code and",
        "no scoring code of its own: it runs the code of the box (the procedures of section 2 and of section 6) on your GPUs. So",
        "the GPU backend is published: it is the code under `sn120_v2/gpu/`, and this tool builds it for a machine that",
        f"is not the box. The document of the tool is `{REPLICATE_DOC}` in the code: {REPO}/blob/v2/{REPLICATE_DOC}. It has",
        "every argument, the fields of the report, and the complete list of what differs from the box.",
        "",
        "- Fresh clone, from the repository root: `git clone https://github.com/AffineFoundation/affine`, then",
        "  `cd affine && git switch v2`. " + LOCAL_INSTALL,
        "  Run each command below at that repository root; the editable install makes `sn120_v2` importable.",
        "  No secrets are needed for these public reads. N is the number of your GPUs.",
        f"- `{tool} compare --mining-json {mining} --gpus <N>` prints what differs between your machine and the box.",
        "  It starts nothing and needs no GPU.",
        f"- `{tool} fetch --mining-json {mining} --work <directory>` gets the base files of head M through the signed",
        "  links of section 1 and checks each file against the head manifest. With `eval_merged=true`, it also downloads",
        "  and verifies the real fp32 king master, tens of GB, from `master` / `master_files`. Both sets are staged and",
        "  renamed into cache only when complete. A later fetch retains correct files. The report gives base and master",
        "  digests, directories, file counts and bytes. `--master-from <directory>` can supply the master with `--from`;",
        "  it is never replaced by an upcast bf16 base. The master is optional only when `eval_merged=false`.",
        f"- `python v2/miner/affine_miner.py check --mining-json {mining} --hotkey <ss58> --tokenizer <directory>/cache",
        "  --grade batch.json` checks your actual file and its token/reward rules before upload.",
        f"- `{tool} run --mining-json {mining} --hotkey <ss58> --work <directory> --gpus <N> batch.json` checks the",
        "  file, trains, scores and judges. For merged evaluation it verifies the master before training, uses `SoloRunner`",
        "  to build the fp32-master + LoRA candidate, scores it against null M, then runs the official `gpu/kl.py` path.",
        "  A missing or corrupt master fails before training. When either KL floor is enabled, the measurement uses up to",
        f"  `kl_rollouts` scored, non-error rollouts ({LOCAL_KL_DEFAULTS}); `kl_max_tokens` caps measured tokens per rollout.",
        f"  A positive `params.min_kl_seq` (currently {params.min_kl_seq:g}) applies to mean `kl_seq`; a positive",
        f"  `params.min_kl_tok` (currently {params.min_kl_tok:g}) applies to summed KL divided by total measured tokens, `kl_tok`.",
        "  When both floors are positive both must pass; equality passes. With both at zero no KL measurement runs.",
        "  The report gives `kl_seq`, `kl_seq_se`, `kl_tok`, `kl_k`, `kl_tokens`, both floors and pass/fail in `kl_gate`, cap-hit",
        "  details in `cap_hit`, and the one-batch result in `win_vs_null`. Add `--first-tasks <N>` for a one-GPU smoke",
        "  test; fewer than `min_scored_tasks` cannot produce a winner. With no round argument it uses the open round,",
        "  or the last closed round when none is open. There is no separate `replicate kl` subcommand.",
        "- **Do not rank batches by a short-run z.** Use the first 300 only to drop clear losers. On public rounds",
        "  r000205-r000219 (54 scored entries), mean delta se was about 0.023 on 300 tasks versus 0.0086 on 2000, while",
        "  estimated true LoRA spread was only about 0.005. A z of 2.4 on 300 tasks implies delta about +0.055; with",
        "  spread tau=0.005, Bayesian shrinkage delta*tau^2/(tau^2+se^2) gives about +0.0025 (factor about 0.045;",
        "  about 0.25 on 2000). Among N no-effect screens, expected best z is about 1.5, 2.0, 2.25, 2.4 and 2.5 for",
        "  N=10, 30, 50, 74 and 100. In mining.json `confirmations.rows`, 29 measured crowned candidates with initial",
        "  z>=1.5 had mean z about 1.9 and delta about +0.0205; next-round means were z about +0.23 and delta about",
        *([
        "  +0.0021 (crowns before the SPRT rule). These estimates move over time. Count every screen and re-screen",
        "  finalists on fresh, screen-disjoint draws; judge them by the pooled delta and the summed running-score steps",
        "  (`python -m sn120_v2.sprt step`), not by a z bar. For the draw recipe see " + REPLICATE_DRAW + ";",
        "  for the estimator and shrinkage calculation see " + REPLICATE_Z + ".",
        f"- **What to screen for.** {sprt_screen_target(params.sprt_config())}",
        "- **Replicating a round that had a pending crown (before the SPRT rule) needs an extra draw step.** In SPRT mode",
        "  no crown is pending, so `replicate` rebuilds the gate draw directly. For an older round: `replicate` rebuilds the",
        "  exact gate draw only with no",
        ] if params.sprt else [
        "  +0.0021. These estimates move over time. Count every screen, confirm finalists on fresh, screen-disjoint",
        "  draws. For the draw recipe see " + REPLICATE_DRAW + "; for the estimator and shrinkage calculation see",
        "  " + REPLICATE_Z + ".",
        "- **A confirmation round needs an extra draw step.** `replicate` rebuilds the exact gate draw only with no",
        ]),
        "  pending crown (`confirmation` absent or `excluded_training_prompts` 0). Otherwise the controller first",
        "  removes the pending crown's mapped training tasks from the sampling masses; replicate does not. Map the",
        "  public pending winner batch through every pool the draw can sample (the base math pool, every reserve pool and",
        "  archived reserve tasks), check the count against `confirmation.excluded_training_prompts`, remove those ids and",
        "  call `irt.draw_from_masses`. " + REPLICATE_DRAW + " has tested code: on r000221 it reproduces all 2000 gate tasks",
        "  in order with the same weights; without it, only 54 of the first 300 and 355 of 2000 tasks overlap (no",
        "  same-position matches in the first 300). Public `draw.task_ids` also interleaves `draw.anchor_ids`; filter those",
        "  ids out of gate comparisons. Confirmations resolved in r000225 and later exclude every mapped pool; earlier ones",
        "  (including r000221, 7 ids, and r000224) used the base pool only, and `confirmation.excluded_training_prompts` shows which.",
        "  The one-sided anchor veto can reject a crown but anchors never enter delta or z; replicate does not apply",
        "  the veto. On v2, `against_box` does not yet filter anchors, so `same_draw` is not anchor-aware.",
        "- **A screen is not the scoring round.** Live `train_seed_scope` is `round`: training uses the first 63 bits",
        "  of sha256(\"<round_seed>|train\"), so the same batch trains to a different LoRA in another round. Tasks and",
        "  rollout seeds change too. Use weighted paired delta with `null_samples_per_task` null samples (sample 0",
        "  shares the LoRA seed), live params and `params_hash`, and `--round` for the mining.json head. Keep screens",
        *([
        "  disjoint from training prompts. Even a re-screened z=2 on 1200 tasks is noisy: the official running score adds",
        f"  one clipped step per round on {params.n_tasks} fresh tasks and must reach {bound_name(params)} {after_rounds(params.sprt_min_rounds, True)}.",
        ] if params.sprt else [
        "  disjoint from training prompts. Even confirmed z=2 on 1200 tasks is noisy: official z must exceed",
        f"  `z_crown` on {params.n_tasks} tasks and then pass next-round confirmation.",
        ]),
        "- **The file check does NOT train and does NOT measure `kl_seq` or `kl_tok`; a passing file check is NOT a passing KL",
        "  gate.** Use `replicate run` above for the trained merged candidate and full live gate. The official floors",
        "  are `params.min_kl_seq` and `params.min_kl_tok`, not fixed numbers in the miner tool.",
        *(["- **Training cost:** `max_train_token_steps = steps x tokens`, summed over kept training rows; minibatches do",
           f"  NOT multiply it. Worked example: cap {params.max_train_token_steps:,} with steps={EXAMPLE_STEPS} gives"
           f" {params.max_train_token_steps // EXAMPLE_STEPS:,} tokens (integer floor)."] if params.max_train_token_steps > 0 else
          ["- **Training time:** there is no cost cap (`max_train_token_steps` is 0)."]),
        *textwrap.wrap("  " + train_time_rule(params) + " A bound's `decided` flag freezes the bound into `recipe_id`; you may"
                       " still choose its value within the published range.",
                       width=118, subsequent_indent="  "),
        "- What differs from the box. The report of `run` names each difference under `differences`. Your install:",
        "  the list of the packages of the box, with their versions, is not published, so in practice your install has",
        "  another digest than the pinned one, and its versions of torch and vLLM can differ. The number of GPUs, when it is not",
        f"  {params.n_gpus}. The time limits of a round: they do not apply unless you ask for them. The round has one batch, yours:",
        "  `winner` in the report says that your LoRA beats null M by the win rule, not that it wins a real round,",
        "  where the eligible LoRA with the highest delta wins. For such a difference the tool changes that one value",
        "  in a local copy of the params. Each training value, each scoring value and each rule of the decision stays",
        "  that of mining.json.",
        "- What a run cannot repeat exactly: the text of a rollout, and so its outcome code, and so `delta` and `z`;",
        "  and the trained values of the LoRA, and so `lora_hash`. These depend on the GPU type, on the package",
        "  versions and on the requests that a server computes together. Expect the same pass rate within the noise",
        "  of sampling, not the same text for the same seed. What a run repeats exactly: a no-pending-crown draw",
        "  (with the exclusion in " + REPLICATE_DRAW + " otherwise), each seed, the prompt and request settings, the",
        "  training rows with their advantages and tokens, the grade of a given text, and the decision for given",
        "  outcome strings.",
        "- What is verified. The box trains and scores its rounds on GPUs with the code that `run` calls. The tool",
        "  itself has not run on a real GPU yet. Tests run it on a CPU, with a stand-in for the training process, for",
        "  the vLLM servers and for the grader. So it is not known which GPU is large enough, how long a run takes, or",
        "  how close null M on your machine is to null M on the box. With `--round-file` and the round file of a closed",
        "  round (section 9), the report compares the two, task by task.",
        f"- {LOCAL_DELTA_SE}",
        "- The miner tool can call the same code: `python v2/miner/affine_miner.py reproduce --mining-json",
        "  mining.json --hotkey <ss58> --irt-snapshot irt.json --round-seed <seed> --work <directory> --backend",
        f"  {REPLICATE_MODULE}:{REPLICATE_BACKEND} batch.json`. This is the code of the box with the params as they are: the same",
        "  trainer, evaluator, round runner and judging. It runs only on a machine with the pinned install, the pinned",
        "  code and the GPU count of the params, so in practice only on the box. It needs the base files: run `fetch`",
        f"  with the same `--work` directory first. On any other machine use `{tool} run`.",
        "- `python v2/miner/affine_miner.py bounds --mining-json mining.json` prints the bounds of section 2.",
    ]


def _weight_lines(doc: Mapping[str, Any], where: str) -> list[str]:
    """Section 1: where the weight files of head M are. The second form is for a box that keeps the folded weight files."""
    chain = doc.get("head_chain")
    if not chain:
        return [
            "- Weight files are not served under the public address. Signed download links for the files of the current",
            f"  head (the base, the stacked LoRAs and the fp32 master) are in {where}/{READ_LINKS}. Each link works until",
            "  `expires_at`; fetch the file again for new links. Check each file against its `sha256` and `size`.",
            "  `head_version_id` in that file names the head of the links. Ordinary mining/sampling needs the `base` and the",
            "  `loras`; local `replicate run` with `eval_merged=true` also requires the real fp32 `master` (section 10).",
        ]
    start, steps = chain["start"], chain["steps"]
    kernels = ", ".join(f"`{kernel}`" for kernel in sorted({str(step["kernel"]) for step in steps}))
    behind = f"The base of head M is {len(steps)} fold(s) after it (kernel {kernels})." if steps else "The base of head M is that checkpoint."
    mining = f"{where}/{layout.MINING_JSON.rsplit('/', 1)[-1]}"
    return [
        "- Weight files are not served under the public address, and the store does not hold the weight files of every",
        "  head. It holds the full files (the base and the fp32 master) of each **checkpoint** head, and the LoRA of every",
        "  winner. The launch model is a checkpoint. You make the base of a head that is not a checkpoint on your",
        "  machine: start from a checkpoint and fold each LoRA after it, in order. The result is exact: each file must",
        "  have the sha256 that the head manifest names.",
        "- `head_chain` in mining.json has the newest checkpoint (`start`) and one entry in `steps` for each fold after",
        "  it: the LoRAs of the fold, its `kernel`, and the ids of the base and the fp32 master after it. The whole chain",
        f"  from the launch model is `{chain['file']}`.",
        f"- The newest checkpoint is head `{start['version_id']}`. {behind}",
        f"- {HEAD_REVERT_NOTE}",
        f"- Signed download links are in {where}/{READ_LINKS}. Each link works until `expires_at`; fetch the file again",
        "  for new links. Check each file against its `sha256` and `size`. `head_version_id` in that file names the head",
        "  of the links. `loras` has the LoRAs that are stacked on the head. `checkpoints` has the base and the fp32",
        "  master of the newest checkpoint, and `chain_loras` has the LoRAs of each fold after it. `base` and `master`",
        "  are the files of the base of head M when it is a checkpoint, and null when it is not.",
        f"- To get the base of head M: `python -m {REPLICATE_MODULE} fetch` (section 10), or `python -m {REBUILD_MODULE}",
        f"  rebuild --chain {mining} --work <directory>`. It downloads what the directory does not hold (the first",
        "  time: the fp32 master of the checkpoint, which has two times the bytes of the base), does each fold again,",
        "  checks every file, and leaves the base in `<directory>/cache/<base_hash>/`. After that, a new king costs one",
        "  LoRA download and one fold. Keep the directory: the next fold starts from the fp32 master in it.",
        f"- `kernel` names the rule for the arithmetic of the LoRA product. `{FIXED_ORDER}` gives the same bytes on each",
        f"  machine. `{MATMUL}` is the matrix product of torch on the CPU of the box, and another machine can give other",
        "  bytes: start from a checkpoint after such a fold. Stop when you do not know a kernel name.",
        f"- For the launch model (`{GENESIS_MODEL_REPO}`): {REBUILD_COST}",
        f"- `{FOLD_IMPLEMENTATION_ENV}=blas` in the environment of the rebuild uses the matrix product of torch, which",
        "  takes less time on a CPU. Its bytes are those of the rule only on some machines. The sha256 values decide:",
        "  a fold with other values is deleted, and the tool prints a line that starts with `refused: ` and names the",
        "  default (`reference`) as the way out.",
    ]


def _genesis_lines(head: HeadVersion) -> list[str]:
    """Where the base files are while the base is the launch model. Nothing when the base is a folded one."""
    if head.base_hash != GENESIS_BASE_HASH:
        return []
    return [
        f"- The base of this head is the genesis model: the files of `{GENESIS_MODEL_REPO}` on Hugging Face at revision",
        f"  `{GENESIS_MODEL_REVISION}`. Get the base files there. `base_hash` is the id of that file set (section 9)."
        + ("" if head.parent_version_id else " No winner is applied yet: head M is this model as it is."),
    ]


def llms_text(doc: Mapping[str, Any]) -> str:
    """llms.txt from a mining.json document. Pure: the same document always gives the same text."""
    params, head = Params.from_dict(doc["params"]), HeadManifest.from_dict(doc["head"]).head
    loras = [(ref.lora_hash, ref.round_id, ref.miner_uid, ref.batch_sha256) for ref in head.loras]
    numbers = [(f"`{name}`", value) for name, value in table_params(params)]
    url = doc["contract"]["public_url"]
    if params.sprt:
        winner_action = (f"Each entry keeps a running score over the rounds it plays; it crowns at {bound_name(params)} after at least "
                         f"{params.sprt_min_rounds} round{'s' if params.sprt_min_rounds != 1 else ''} and its LoRA is applied and paid at once. Others carry or are dropped.")
    elif params.merge_after_confirm:
        winner_action = ("The winner becomes a pending crown and is not merged into the head until next round's fresh paired confirmation passes. "
                         "Only confirmed crowns are merged and paid.")
    elif params.confirm_next_round:
        winner_action = "The winner is applied to the head now and payout waits for the next round's fresh paired sample-mean confirmation. Only confirmed kings earn."
    else:
        winner_action = "The winner is applied to the head and its miner becomes a king. Only kings earn."
    where, pair = url or "<the public address>", [key.rsplit("/", 1)[-1] for key in (layout.LLMS_TXT, layout.MINING_JSON)]
    lines = [
        "# Affine (Bittensor SN120) v2: the miner contract",
        "",
        f"Generated {utc(doc.get('generated_at'))} from snapshot `{doc['snapshot_digest']}`.",
        "The machine-readable companion is mining.json. It has the same `snapshot_digest`. If the two digests differ,",
        "an update is in progress: fetch both files again. These two files are the whole miner contract. The document",
        "of the local tool (section 10) explains a tool; it sets no rule.",
        "",
        "You upload one JSON file per hotkey: prompts, rollouts and rewards. At round start the validator copies it,",
        "checks it, and trains one bounded LoRA from the current head M with the published recipe. Every LoRA of the",
        *([
            "round and a null copy of M are scored on the same public tasks. Sample 0 of each uses the same seed; later king",
            "samples are king-only. At most one LoRA wins,",
        ] if params.null_samples_per_task is not None else [
            "round and a null copy of M are scored on the same public tasks with the same seeds. At most one LoRA wins,",
        ]),
        f"and only if its evidence for better over the rounds it plays reaches the crown bound {params.sprt_config().crown_bound:.4f}."
        if params.sprt_mixture else
        f"and only if its running score over the rounds it plays reaches the upper bound A = {params.sprt_config().upper:.4f}."
        if params.sprt else
        f"and only if it beats M by more than the tie tolerance" + (f" and has z strictly above {show(params.crown_bar)}." if params.crown_gate == "argmax_symmetric" and params.crown_bar > 0 else ".")
        if params.crown_gate == "argmax_symmetric" else
        f"and only if it beats M by more than {show(params.z_bar)} standard error.",
        winner_action,
        "",
        *_onboarding_lines(doc, params),
        "## 1. Network and head",
        "",
        f"- Network: Bittensor Finney, netuid {params.netuid}. Environment: `{params.env}` (pin `{show(params.env_pin)}`).",
        f"- Head M `version_id`: `{head.version_id}` (parent `{show(head.parent_version_id)}`)",
        f"- `base_hash`: `{head.base_hash}`; fp32 master digest: `{head.base_fp32_master_digest}`",
        f"- Made by round `{head.round_id}` at {utc(head.applied_at)}.",
        *_genesis_lines(head),
        f"- Head manifest (every file with its sha256): `{layout.head_manifest(head.version_id)}`",
        f"- `params_hash`: `{params.params_hash}`; `recipe_id`: `{params.recipe_id}`",
        f"- Public objects are served under: {url or 'not set in this file'}. Each key below is a path under it, except",
        "  the weight files.",
        *_weight_lines(doc, where),
        f"- This file and mining.json are also at {where}/{pair[0]} and {where}/{pair[1]}. There the two files are",
        "  always a matching pair.",
        f"- The current head is also at {where}/head.json. It is updated when a head is applied, without waiting",
        "  for the full close publish.",
        "- Send a client name of your own (the HTTP header `User-Agent`) with each read of a file under",
        f"  `{READ_LINKS.split('/')[0]}/` and of a link file (section 5). The site can answer HTTP 403 to a read with the default client",
        "  name of Python's `urllib` (`Python-urllib/<version>`), also for a file that exists. curl, wget and the Python",
        "  package `requests` send a name that the site accepts. HTTP 403 does not say that a file is missing: with an",
        "  accepted name a missing file gives HTTP 404. Each command that this file names sends a name of its own.",
        "",
        *(table(("stacked LoRA", "round", "miner uid", "batch sha256"), loras) if loras else ["No LoRA is stacked on the base."]),
        "",
        *_recipe_lines(params),
        "",
        *_state_lines(doc, params),
        "",
        *_file_lines(doc, params),
        "",
        *_cluster_lines(doc.get("round"), "Open round"),
        *_judging_lines(doc, params),
        "",
        f"## 11. {PARAMS_HEADING}",
        "",
        "Each value is pinned into a round when the round starts. The `train_seed_scope` formula is in section 2.",
        "The duplicate and null-update parameters are explained in `Duplicate and null batches` (section 5), and the",
        "machine-readable `contract.duplicate_policy` block repeats their thresholds and public evidence schema.",
        *([f"The `sprt_*` rows are the {'is-better test' if params.sprt_mixture else 'SPRT running score'} (section 6). The ones at their default ({', '.join(f'`{name}`' for name in sprt_table_keys(params) if getattr(params, name) == Params.__dataclass_fields__[name].default)}) are left out of mining.json `params`, so that",
           "`params_hash` stays the same; the `sprt` object of mining.json lists all of them. A row marked",
           f"\"{NOT_USED_UNDER_SPRT}\" belongs to the rule before {SPRT_GO_LIVE} and does not decide a crown now."] if params.sprt else []),
        "",
        *table(("parameter", "value"), numbers),
        "",
        *rule_changelog(params),
        "",
        "- `eval_time_budget_s`: the longest time that the box waits for one answer of a model in scoring. It is not the",
        "  time of the scoring: the times of a round are in section 3.",
        "- `burn_uid`: the UID of the owner. It has no seat (section 4) and gets no weight: nothing is burned (section 7).",
        "",
    ]
    return "\n".join(reflow(lines)) + "\n"


def render(snapshot: Mapping[str, Any], public_url: str = "", links_url: str = "") -> tuple[bytes, bytes]:
    """(mining.json bytes, llms.txt bytes) of one snapshot."""
    doc = mining_document(snapshot, public_url, links_url)
    mining = json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    return mining.encode("utf-8"), llms_text(doc).encode("utf-8")


SNAPSHOT_NAMED = re.compile(r"from snapshot\s+`([0-9a-f]{64})`")
PARAM_ROW = re.compile(r"^\| `(\w+)` \| (.*) \|$", re.MULTILINE)


def stated_params(text: str) -> dict[str, str]:
    """Each parameter with the value that a llms.txt text states for it, from the table of the section "Every parameter"."""
    section = re.split(rf"^## \d+\. {PARAMS_HEADING}$", text, flags=re.MULTILINE)
    return dict(PARAM_ROW.findall(section[1])) if len(section) == 2 else {}


def check_pair(mining: bytes, llms: bytes, live: Params | None = None, whole_text: bool = True) -> list[str]:
    """What is wrong with a published pair of mining.json and llms.txt. An empty list: llms.txt is true to the params.

    Four checks, each on the bytes as a reader gets them:

    1. mining.json is whole: its content has the ``snapshot_digest`` that it names, and its params have the
       ``params_hash`` and the ``recipe_id`` that it names.
    2. llms.txt is the text of that mining.json: it names the same digest, the same ``params_hash`` and the same
       ``recipe_id``, and its parameter table states each parameter of mining.json with the same value.
    3. With ``live`` (the params of the validator's state): they are the published params.
    4. With ``whole_text``: llms.txt is, byte for byte, the text that this code renders from that mining.json. A
       difference means that other code published the files, or that a file was changed after it was written.
    """
    try:
        doc, text = json.loads(mining), llms.decode("utf-8")
        params, named = Params.from_dict(doc["params"]), doc["contract"]
        whole = digest({key: value for key, value in doc.items() if key not in OWN_KEYS}) == doc["snapshot_digest"]
    except (ValueError, KeyError, TypeError, V2Error) as exc:
        return [f"mining.json or llms.txt cannot be read: {type(exc).__name__}: {exc}"]
    problems = [] if whole else ["mining.json: the content does not have the `snapshot_digest` that the file names"]
    for name, real in (("params_hash", params.params_hash), ("recipe_id", params.recipe_id)):
        if not real == doc.get(name) == named.get(name):
            problems.append(f"mining.json: `{name}` is not the id of its own params ({real})")
        if f"`{real}`" not in text:
            problems.append(f"llms.txt does not name the `{name}` of the params in mining.json ({real})")
    found = SNAPSHOT_NAMED.search(text)
    if found is None or found.group(1) != doc["snapshot_digest"]:
        problems.append(f"llms.txt and mining.json are not a pair: llms.txt names snapshot {found and found.group(1)}, mining.json {doc['snapshot_digest']}")
    stated = stated_params(text)
    values = {name: show(value) for name, value in table_params(params, doc.get("sprt"))}
    for name in sorted(values.keys() | stated.keys()):
        if stated.get(name) != values.get(name):
            problems.append(f"`{name}`: llms.txt states {stated.get(name, 'no value')}, mining.json has {values.get(name, 'no such parameter')}")
    if live is not None and live.params_hash != params.params_hash:
        ours, theirs = to_jsonable(live.to_dict()), to_jsonable(params.to_dict())
        names = sorted(key for key in ours.keys() | theirs.keys() if ours.get(key) != theirs.get(key))
        problems.append(f"the published params are not the params of the state: {', '.join(names)} differ")
    if whole_text:
        try:
            ours = llms_text(doc)
        except Exception as exc:  # a document of other code can lack anything; the cause is named, never raised
            return problems + [f"this code cannot render the published mining.json: {type(exc).__name__}: {exc}"]
        if ours != text:
            theirs, mine = text.splitlines(), ours.splitlines()
            changes = [op for op in difflib.SequenceMatcher(None, theirs, mine, autojunk=False).get_opcodes() if op[0] != "equal"]
            _, i1, i2, j1, j2 = changes[0]
            first = f'published "{" ".join(theirs[i1:i2])[:200]}", this code "{" ".join(mine[j1:j2])[:200]}"'
            count = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in changes)
            problems.append(f"llms.txt is not the text that this code renders from mining.json: {count} lines differ. The first, at line {i1 + 1}: {first}")
    return problems


def fetch(location: str) -> bytes:
    """The bytes of a file or of an http(s) address, as any reader gets them."""
    if not location.startswith(("http://", "https://")):
        return Path(location).read_bytes()
    request = urllib.request.Request(location, headers={"User-Agent": "sn120-v2-publisher-check", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return reply.read()


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m sn120_v2.publisher check``: exit 0 when the published llms.txt is true to the params, 1 when not."""
    parser = argparse.ArgumentParser(prog="python -m sn120_v2.publisher", description="Check a published llms.txt against the params.")
    check = parser.add_subparsers(dest="command", required=True).add_parser("check", help="compare llms.txt with mining.json and the params")
    check.add_argument("--url", help="the public address: the two files are read from <url>/llms.txt and <url>/mining.json")
    check.add_argument("--mining-json", help="a mining.json file or address, in place of --url")
    check.add_argument("--llms-txt", help="a llms.txt file or address, in place of --url")
    check.add_argument("--state-dir", help="the state directory of the validator: its params must be the published params")
    check.add_argument("--values-only", action="store_true", help="do not compare the whole text: for a host whose code is not the code that publishes")
    check.add_argument("--tries", type=int, default=3, help="fetch again this many times when the two files are not a pair (an update is in progress)")
    check.add_argument("--wait-s", type=float, default=5.0, help="seconds between two tries")
    args = parser.parse_args(argv)
    names = [key.rsplit("/", 1)[-1] for key in (layout.MINING_JSON, layout.LLMS_TXT)]
    places = [args.mining_json, args.llms_txt] if args.mining_json and args.llms_txt else [f"{(args.url or '').rstrip('/')}/{name}" for name in names]
    if not (args.url or (args.mining_json and args.llms_txt)):
        parser.error("give --url, or both --mining-json and --llms-txt")
    try:
        live = None
        if args.state_dir:
            live = load(Path(args.state_dir) / JOURNAL_FILE).params
            if live is None:
                raise ConfigError(f"the state in {args.state_dir} holds no params")
        for attempt in range(max(1, args.tries)):
            mining, llms = (fetch(place) for place in places)
            problems = check_pair(mining, llms, live, whole_text=not args.values_only)
            if not any("are not a pair" in problem for problem in problems):
                break
            time.sleep(args.wait_s if attempt + 1 < args.tries else 0)
    except (OSError, V2Error) as exc:
        print(f"the check did not run: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if problems:
        print(f"DIVERGED: {places[1]} against {places[0]}:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1
    doc = json.loads(mining)
    scope = "every stated parameter" if args.values_only else "every line"
    print(f"ok: {places[1]} is true to the params of {places[0]} ({scope}; params_hash {doc['params_hash']}; generated {utc(doc.get('generated_at'))})")
    return 0


class StorePublisher:
    """The ``Publisher`` seam: writes both files to the public zone of an object store.

    ``public_url`` is the address under which the public zone is served. ``links_url`` is the public address of
    the upload link files (``python -m sn120_v2.links issue --links-url``). Each is "" until it exists.
    """

    def __init__(self, store: ObjectStore, public_url: str = "", links_url: str = "", prompt_pool: Any = None,
                 enrichment_log: Any = None) -> None:
        self.store = store
        self.public_url = public_url.rstrip("/")
        self.links_url = links_url.rstrip("/")
        self.prompt_pool = prompt_pool if prompt_pool is not None else load_pool()
        self.enrichment_log = enrichment_log
        if self.links_url:
            upload_entry(self.links_url)  # a bad address stops the start, not each publish

    @staticmethod
    def _put_checked(store: ObjectStore, key: str, data: bytes) -> None:
        store.put(key, data)
        if store.sha256(key) != sha256_hex(data):
            raise InfraError(f"{key} does not read back as written")

    def publish_head_now(self, manifest: HeadManifest, chain: Mapping[str, Any] | None, now: int) -> None:
        """Publish only the new head, then patch the head fields of the last public contract pair.

        This never receives or renders the open round. The rest of mining.json stays exactly as last published.
        """
        doc = head_now_document(manifest, chain)
        try:
            head_key = layout.head_manifest(manifest.head.version_id)
            if not self.store.exists(head_key):
                raise InfraError(f"head manifest {head_key} is not public yet; the current head may not be published")
            writes = [(layout.HEAD_NOW, (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))]
            if self.store.exists(layout.MINING_JSON):
                mining = json.loads(self.store.get(layout.MINING_JSON))
                mining["head"] = manifest.to_dict()
                mining["heads"] = head_now_preview(mining, manifest)
                if chain is None:
                    mining.pop("head_chain", None)
                else:
                    mining["head_chain"] = to_jsonable(chain)
                mining["generated_at"] = now
                mining["snapshot_digest"] = digest({key: value for key, value in mining.items() if key not in OWN_KEYS})
                refuse_private({key: value for key, value in mining.items() if key not in OWN_KEYS}, "head-now-contract")
                rendered = (json.dumps(mining, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                writes.extend(((layout.MINING_JSON, rendered), (layout.LLMS_TXT, llms_text(mining).encode("utf-8"))))
            for key, data in writes:
                self._put_checked(self.store, key, data)
        except V2Error:
            raise
        except Exception as exc:
            raise InfraError(f"cannot publish the current head: {exc}") from exc

    def publish(self, snapshot: Mapping[str, Any]) -> None:
        """Publish the validated contract pair before optional winner-stats enrichment.

        A malformed or private snapshot changes nothing. Every write reads back;
        a failed store raises ``InfraError`` and the controller publishes again.
        """
        stats = validate_winner_stats(snapshot, winner_stats_from_snapshot(snapshot, self.public_url), self.public_url)
        confirmations = validate_confirmation_stats(snapshot.get("confirmations") or {}, snapshot)
        confirmations_bytes = (json.dumps(confirmations, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        refuse_private(confirmations, "confirmation-stats")
        # This transport carries crowned-only facts into the separate public file. It is not part of mining.json;
        # the publisher still receives only a mapping, never State or private journal/batch locations.
        mining, llms = render({key: value for key, value in snapshot.items() if key != "winner_stats"},
                              self.public_url, self.links_url)
        refuse_private(stats, "winner-stats")
        head_key = layout.head_manifest(snapshot["head"]["head"]["version_id"])
        head_now = head_now_document(HeadManifest.from_dict(snapshot["head"]), snapshot.get("head_chain"))
        head_now_bytes = (json.dumps(head_now, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        try:
            if not self.store.exists(head_key):
                raise InfraError(f"head manifest {head_key} is not public yet; the contract may not name this head")
            # Every public pool reference is resolved before mining.json or its summary can point to it.
            # Only public rotation data is used; missing active bytes are restored byte-idempotently.
            try:
                verify_public_pool_snapshot(self.store, snapshot)
            except V2Error as exc:
                raise InfraError(f"public pool verification failed: {exc}") from exc
            for key, data in ((layout.HEAD_NOW, head_now_bytes), (layout.MINING_JSON, mining), (layout.LLMS_TXT, llms), (layout.CONFIRMATION_STATS, confirmations_bytes)):
                self.store.put(key, data)
                if self.store.sha256(key) != sha256_hex(data):
                    raise InfraError(f"{key} does not read back as written")
            # Optional public-batch enrichment must not hold back the already validated contract pair.
            stats = enrich_winner_stats(snapshot, stats, self.store, self.prompt_pool, self.enrichment_log)
            refuse_private(stats, "winner-stats")
            stats_bytes = (json.dumps(stats, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            for key, data in ((layout.WINNER_STATS, stats_bytes), *((alias, stats_bytes) for alias in layout.PUBLIC_ALIASES)):
                self.store.put(key, data)
                if self.store.sha256(key) != sha256_hex(data):
                    raise InfraError(f"{key} does not read back as written")
        except V2Error:
            raise
        except Exception as exc:  # any store failure is ours: the controller retries the same snapshot
            raise InfraError(f"cannot publish the miner contract: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
