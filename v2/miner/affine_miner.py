"""Miner tools for Affine SN120 v2: see your bounds, check a file, upload it, reproduce a round at home.

    python v2/miner/affine_miner.py bounds --mining-json mining.json
    python v2/miner/affine_miner.py check --mining-json mining.json --hotkey <ss58> batch.json
    AFFINE_PUT_URL=<link> python v2/miner/affine_miner.py upload --mining-json mining.json --hotkey <ss58> batch.json
    python v2/miner/affine_miner.py reproduce --mining-json mining.json --hotkey <ss58> \
        --irt-snapshot irt.json --round-seed <seed> --backend <module>:<function> batch.json

``--backend sn120_v2.replicate:backend`` is the code of the validator's box. It runs as it is only on a machine
with the pinned install and the GPU count of the params. On any other machine use
``python -m sn120_v2.replicate run``: see ``v2/REPLICATE.md``.

Every rule and every number comes from mining.json and from the validator's
own code in ``sn120_v2``: the same batch check, the same box runner on the
``Trainer`` and ``Evaluator`` seams, the same judging. This file holds no
rule of its own.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping

from sn120_v2 import judging, layout
from sn120_v2.admission import STAGE_TRAIN_KEYS, Batch, Grader, HFTokens, Invalid, Tokens, check_batch, env_grader, frozen_batch
from sn120_v2.canonical import to_jsonable
from sn120_v2.envs.math_pool import ENV_ID, load_pool
from sn120_v2.errors import ConfigError, ContractError, InfraError, V2Error
from sn120_v2.irt import draw_from_snapshot
from sn120_v2.params import TRAINER_OPTION_KEYS, Params
from sn120_v2.publisher import UPLOAD_HEADERS, miner_settable
from sn120_v2.seams import Evaluator, ObjectStore, RoundRunner, Trainer
from sn120_v2.types import Draw, Entry, FrozenBatch, HeadManifest, HeadVersion, Registration, RoundTicket
from sn120_v2.worker import LocalRunner

ROUND_ID, LEASE_ID, BOX_ID = "local", "local-l0", "local-box"
PUT_URL_ENV = "AFFINE_PUT_URL"  # the opened upload link; it is a secret, so it is not a command-line argument
# The public site answers 403 to the default client name of urllib on its files under public/. So every request of this tool names itself.
CLIENT = {"User-Agent": "sn120-v2-miner/1"}
LOCAL_KL_COMMAND = "python -m sn120_v2.replicate run"
LOCAL_KL_HELP = "python -m sn120_v2.replicate run --mining-json mining.json --hotkey <ss58> --work <directory> --gpus <N> batch.json"


def kl_guidance(params: Params) -> str:
    """The file check and the model-change measurement are separate gates."""
    return (
        "WARNING: check does NOT train and does NOT measure kl_seq. A passing file check is NOT a passing KL gate. "
        f"When enabled, the contract floor is params.min_kl_seq ({params.min_kl_seq:g} nats/sequence now), not a hard-coded value. "
        f"Measure the trained merged candidate and run the official KL gate locally with `{LOCAL_KL_COMMAND}`; "
        f"full command: `{LOCAL_KL_HELP}` (no separate `replicate kl` command is needed)."
    )


def train_cost_guidance(params: Params) -> str:
    """The published cap is total trained tokens multiplied by steps, never minibatches."""
    cap, bound = params.max_train_token_steps, params.recipe.bound("steps")
    text = (
        "train_cost: max_train_token_steps = steps × tokens; tokens is the sum of trained tokens "
        "(prompt + output + eos) over the kept training rows. Minibatches do NOT multiply this cost."
    )
    if cap > 0:
        text += f" The current cap is {cap:,}. With steps=16, the token budget is {cap // 16:,} (integer floor)."
    if bound is not None:
        text += f" Your allowed steps range is {bound.low:g}–{bound.high:g}."
    return text


def load_contract(source: str) -> tuple[Params, HeadVersion]:
    """Params and head from mining.json: a file or an http(s) URL. There is no built-in default."""
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(urllib.request.Request(source, headers=CLIENT), timeout=30) as reply:
            raw = reply.read()
    else:
        raw = Path(source).read_bytes()
    doc = json.loads(raw)
    return Params.from_public_dict(doc["params"]), HeadManifest.from_dict(doc["head"]).head


def bounds_text(params: Params) -> str:
    """Every field a miner may set under ``train``, read from ``Recipe.miner_bounds``."""
    lines = [f'Fields you may set under "train" (recipe_id {params.recipe_id}):',
             "decided means the bound is frozen into recipe_id, NOT that its value is locked. You may still set each value within its published range.",
             train_cost_guidance(params)]
    for row in miner_settable(params.recipe):
        status = " [decided: bound frozen into recipe_id; value is yours to set in range]" if row["decided"] else " [placeholder: bound can change; value is yours to set in range]"
        # A scalar choice bound (lr_decay) takes one string; this checkout's publisher.bound_text predates it.
        allowed = "one of: " + ", ".join(row["choices"]) if row.get("scalar") else row["allowed"]
        lines.append(f"  {row['key']}: default {json.dumps(row['default'])}; allowed: {allowed}{status}")
    lines.append(stage_train_guidance(params))
    return "\n".join(lines)


def stage_train_guidance(params: Params) -> str:
    """The v4 stage allowlist, and which trainer options this recipe publishes."""
    published = [key for key in TRAINER_OPTION_KEYS if params.recipe.bound(key) is not None]
    text = ("v4 stage train allows only: " + ", ".join(sorted(STAGE_TRAIN_KEYS))
            + "; each value also needs a published bound above. Each stage has a fresh Adam, so the trainer options' schedule and length shaping are per stage.")
    if published:
        text += " Trainer options published now: " + ", ".join(published) + " (see llms.txt section 2 for their formulas)."
    else:
        text += " No trainer option (" + ", ".join(TRAINER_OPTION_KEYS) + ") is published now."
    return text


def applied_train(params: Params, train: Mapping[str, Any]) -> dict[str, Any]:
    """The values the validator trains with for this ``train`` object. Raises ``BatchRejected``; never clamps."""
    recipe = params.recipe.for_miner(train)
    return {bound.key: to_jsonable(getattr(recipe, bound.key)) for bound in params.recipe.miner_bounds}


def check(raw: bytes, hotkey: str, params: Params, tokens: Tokens | None = None, grader: Grader | None = None) -> dict[str, Any]:
    """The validator's check of one file, as a report. Raises ``Invalid`` when the file breaks a rule."""
    return check_report(check_batch(raw, hotkey, params, tokens=tokens, grader=grader), params)


def check_report(batch: Batch, params: Params) -> dict[str, Any]:
    warning = kl_guidance(params)
    return {
        "valid": True,
        "format": batch.format,
        "batch_sha256": batch.sha256,
        "n_prompts": batch.n_prompts,
        "n_rollouts": batch.n_rollouts,
        "dropped_groups": batch.dropped_groups,
        "rules_run": list(batch.checked),
        "rules_not_run": [family for family in ("tokens", "grader") if family not in batch.checked],
        "train_applied": applied_train(params, batch.train),
        "train_cost_guidance": train_cost_guidance(params),
        "warnings": [warning],
        "kl_gate": {"trained": False, "kl_seq_measured": False, "passing_file_check_is_passing_kl_gate": False, "min_kl_seq": params.min_kl_seq, "command": LOCAL_KL_COMMAND, "warning": warning},
    }


def reproduce(
    raw: bytes,
    hotkey: str,
    params: Params,
    head: HeadVersion,
    draw: Draw,
    store: ObjectStore,
    runner: RoundRunner,
    *,
    train: Mapping[str, Any] | None = None,
    tokens: Tokens | None = None,
    grader: Grader | None = None,
) -> dict[str, Any]:
    """Run one batch as a one-entry round: check, then the validator's box code and judging.

    ``train`` replaces the ``train`` object of the file. It has the same
    shape and passes the same gate (``Recipe.for_miner``).
    """
    batch = check_batch(raw, hotkey, params, tokens=tokens, grader=grader)
    if train is not None:
        # Keep the existing local --train override; admission still validates it.
        batch = dataclasses.replace(batch, train=dict(train), stages=tuple(
            (stage[0], stage[1], {key: value for key, value in stage[2].items() if key in batch.train})
            for stage in batch.stages
        )) if batch.stages else dataclasses.replace(batch, train=dict(train))
    train = dict(batch.train)
    report = check_report(batch, params) | {"train_applied": applied_train(params, train)}
    key, now = layout.frozen_batch(ROUND_ID, hotkey), int(time.time())
    store.put(key, raw)
    frozen = frozen_batch(batch, Registration(0, hotkey, 0), key, params)
    entry = Entry(0, Registration(0, hotkey, 0), frozen)
    ticket = RoundTicket(ROUND_ID, LEASE_ID, BOX_ID, head, params, draw, (entry,), now, now + params.lease_timeout_s)
    result = runner.run(ticket)
    mine = result.entries[0]
    if mine.lora is not None:
        report |= {"lora_hash": mine.lora.lora_hash, "train_report": mine.lora.report.to_dict()}
    try:
        decision = judging.decide([(ticket, result)])
    except ContractError as exc:  # for example a worker image that the contract does not pin
        score = judging.score_entry(draw.weights, result.null_outcomes, mine.outcomes, params, n_total=len(draw.task_ids)) if mine.outcomes else None
        return report | {"status": "unofficial", "reason": f"the validator would refuse this run: {exc}", "score": score and score.to_dict()}
    row = decision.entries[0]
    return report | {"status": row.status, "reason": row.reason or decision.reason, "eliminated_at_look": row.eliminated_at_look, "score": row.score and row.score.to_dict()}


def upload(raw: bytes, url: str) -> None:
    """PUT the file to the presigned link, with the headers the link is signed for. The URL is a secret: it is never printed."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=raw, method="PUT", headers=UPLOAD_HEADERS | CLIENT), timeout=300):
            pass
    except OSError as exc:
        raise InfraError(f"the upload failed: {type(exc).__name__} {getattr(exc, 'code', '')}".strip()) from None


def resolve_tokenizer(path: str, base_hash: str) -> str:
    """Resolve ``<work>/cache`` to this head's verified inner directory when given."""
    place = Path(path).expanduser()
    candidate = place / base_hash
    if place.is_dir() and place.name == "cache" and candidate.is_dir():
        resolved = candidate.resolve()
        print(f"tokenizer: resolved cache parent {place.resolve()} to head {resolved}", flush=True)
        return str(resolved)
    return path


def load_tokens(path: str | None, base_hash: str | None = None) -> Tokens | None:
    """The head's tokenizer, or None. ``transformers`` is needed only when a tokenizer is given."""
    if path and base_hash:
        path = resolve_tokenizer(path, base_hash)
    return HFTokens(importlib.import_module("transformers").AutoTokenizer.from_pretrained(path, trust_remote_code=True)) if path else None


def official_grader(params: Params) -> Grader:
    """The validator's grader of the environment, built with the validator's own call. Needs the ``envs`` extra."""
    if params.env != ENV_ID:
        raise ConfigError(f"this tool has no grader for environment {params.env!r}")
    return env_grader(load_pool(), importlib.import_module("sn120_v2.envs.math_grader").grade)


def load_backend(spec: str, workdir: str) -> tuple[ObjectStore, Trainer, Evaluator, str]:
    """``module:function``. The function takes a work directory and returns (store, trainer, evaluator, image digest)."""
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)(workdir)



# Unified pre-flight (Jacob approved c0prhd #3, Dec 27 2026): `check` runs the admission/format
# rules and the validator's FLOP cap check in one command. The FLOP check runs in a subprocess of
# `python -m sn120_flop_check`, which loads its own vendored copy of the validator's flop_budget.
FLOP_CAP = 270_000_000_000_000_000
DUPLICATE_NOTE = ("duplicate content is checked by the validator at admission against every previously admitted batch "
                  "(identical training content from any hotkey, including resubmits, is rejected); it cannot be checked locally.")


def flop_preflight(batch: str, tokenizer: str | None) -> dict[str, Any]:
    """Run the official FLOP checker on ``batch``. Never raises; returns a status dict."""
    import subprocess
    if not tokenizer:
        return {"status": "NOT_RUN", "reason": "pass --tokenizer <qwen4 tokenizer dir> to run the FLOP cap check", "cap": FLOP_CAP}
    root = Path(__file__).resolve().parents[2]
    if not (root / "sn120_flop_check" / "__main__.py").is_file():
        return {"status": "ERROR", "reason": f"sn120_flop_check not found next to the repository root ({root})", "cap": FLOP_CAP}
    proc = subprocess.run([sys.executable, "-m", "sn120_flop_check", "check", str(batch), "--tokenizer", str(tokenizer), "--json"],
                          cwd=root, capture_output=True, text=True)
    try:
        res = json.loads(proc.stdout)
    except ValueError:
        res = None
    if proc.returncode not in (0, 1) or not isinstance(res, dict) or "flops" not in res:
        detail = (res or {}).get("error") if isinstance(res, dict) else (proc.stderr.strip().splitlines() or ["no output"])[-1]
        return {"status": "ERROR", "reason": f"the FLOP check could not run: {detail}", "cap": FLOP_CAP}
    budget = float(res.get("budget") or FLOP_CAP)
    return {"status": "PASS" if res["ok"] else "FAIL",
            "flops": res["flops"], "cap": int(budget), "percent_of_cap": round(100.0 * res["flops"] / budget, 2),
            "formula": res.get("formula_version"),
            "reason": None if res["ok"] else "rejected by FLOP check: training cost over the cap"}


def preflight_summary(report: dict[str, Any], flop: dict[str, Any], admission_failure: dict[str, Any] | None = None) -> tuple[dict[str, Any], bool]:
    """Combine admission/format and FLOP results. Returns (preflight block, overall pass)."""
    admission = "FAIL" if admission_failure else "PASS"
    flop_status = flop["status"]
    ok = admission == "PASS" and flop_status in ("PASS", "NOT_RUN")
    block = {
        "overall": "PASS" if ok else "FAIL",
        "admission_and_format": admission,
        "flop_cap": flop_status,
        "complete": flop_status != "NOT_RUN",
        "duplicate_content": DUPLICATE_NOTE,
    }
    if admission_failure:
        block["admission_rule"] = admission_failure.get("rule")
        block["admission_reason"] = admission_failure.get("reason")
    if flop_status == "NOT_RUN":
        block["overall"] = "PASS (INCOMPLETE: FLOP check not run)" if ok else "FAIL"
    return block, ok


def print_preflight(block: dict[str, Any], flop: dict[str, Any]) -> None:
    lines = [f"PREFLIGHT {block['overall']}", f"  admission/format: {block['admission_and_format']}"]
    if block.get("admission_reason"):
        lines.append(f"    rule {block.get('admission_rule')}: {block['admission_reason']}")
    flop_line = f"  FLOP cap: {flop['status']}"
    if "flops" in flop:
        flop_line += f" ({flop['flops']:,} FLOPs, {flop['percent_of_cap']:.2f}% of {flop['cap']:,})"
    elif flop.get("reason"):
        flop_line += f" ({flop['reason']})"
    lines += [flop_line, f"  note: {DUPLICATE_NOTE}"]
    print("\n".join(lines), file=sys.stderr)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("bounds", "check", "upload", "reproduce"):
        command = commands.add_parser(name)
        if name == "check":
            command.description = ("Unified pre-flight: runs the validator's admission and format rules and the official FLOP cap check "
                                   "(python -m sn120_flop_check) in one command. Exit 0 = PASS, 1 = FAIL. Pass --tokenizer so the token rules and the FLOP check run.")
            command.epilog = "WARNING: this does NOT train or measure kl_seq; a passing file check is NOT a passing KL gate. The floor comes from params.min_kl_seq. Measure it with `python -m sn120_v2.replicate run`. max_train_token_steps = steps × sum(prompt + output + eos over kept training rows); minibatches do NOT multiply it. Live worked example: cap 22,130,000 / steps=16 = 1,383,125 tokens; official check --tokenizer rejects a mixed batch above that budget."
        command.add_argument("--mining-json", required=True, help="mining.json: a file or an http(s) URL")
        if name == "bounds":
            continue
        command.add_argument("batch", help="your batch file")
        command.add_argument("--hotkey", required=True, help="the ss58 address of your hotkey")
        command.add_argument("--tokenizer", help="head tokenizer directory, <work>/cache from fetch, or model id; without it the token rules do not run")
        command.add_argument("--grade", action="store_true", help="match your rewards with the official grader (needs --tokenizer and the envs extra)")
        if name == "reproduce":
            command.add_argument("--irt-snapshot", required=True, help="the published IRT snapshot of the round (a JSON file)")
            command.add_argument("--round-seed", required=True, help="the public seed of the round")
            command.add_argument("--tasks", type=int, help="draw N tasks (default: n_tasks of the contract)")
            command.add_argument("--train", help='a JSON object that replaces "train" of the file')
            command.add_argument("--backend", required=True, help="module:function that returns (store, trainer, evaluator, image digest)")
            command.add_argument("--work", help="work directory (default: a temporary directory)")
    args = parser.parse_args(argv)
    try:
        params, head = load_contract(args.mining_json)
        if args.command == "bounds":
            print(bounds_text(params))
            return 0
        if args.grade and not args.tokenizer:  # with no token count no row counts as capped: not the validator's verdict
            raise ConfigError("--grade needs --tokenizer")
        if args.command == "upload" and not os.environ.get(PUT_URL_ENV):
            raise ConfigError(f"set {PUT_URL_ENV} to the upload URL of your sealed link")
        raw, tokens = Path(args.batch).read_bytes(), load_tokens(args.tokenizer, head.base_hash)
        grader = official_grader(params) if args.grade else None
        if args.command in ("check", "upload"):
            flop = None
            admission_failure = None
            try:
                report = check(raw, args.hotkey, params, tokens, grader)
            except Invalid as exc:
                if args.command != "check":
                    raise
                # Unified pre-flight: still run the FLOP check so one run reports every failure.
                admission_failure = {"rule": exc.rule, "reason": str(exc)}
                report = {"valid": False, "rule": exc.rule, "reason": str(exc)}
            if args.command == "check":
                tok_dir = resolve_tokenizer(args.tokenizer, head.base_hash) if args.tokenizer else None
                flop = flop_preflight(args.batch, tok_dir)
                block, ok = preflight_summary(report, flop, admission_failure)
                report["flop_check"] = flop
                report["preflight"] = block
                report["valid"] = ok
                print_preflight(block, flop)
                print(json.dumps(report, indent=1))
                return 0 if ok else 1
            if args.command == "upload":  # an invalid file is never sent
                upload(raw, os.environ[PUT_URL_ENV])
                report["uploaded"] = True
        else:
            print(bounds_text(params), file=sys.stderr)
            store, trainer, evaluator, image = load_backend(args.backend, args.work or tempfile.mkdtemp(prefix="affine-reproduce-"))
            runner = LocalRunner(trainer, evaluator, lambda: int(time.time()), image)
            train = json.loads(args.train) if args.train else None
            snapshot = json.loads(Path(args.irt_snapshot).read_bytes())
            draw = draw_from_snapshot(snapshot, args.round_seed, args.tasks or params.n_tasks)
            report = reproduce(raw, args.hotkey, params, head, draw, store, runner, train=train, tokens=tokens, grader=grader)
    except Invalid as exc:
        print(json.dumps({"valid": False, "rule": exc.rule, "reason": str(exc)}, indent=1))
        return 1
    except V2Error as exc:
        print(json.dumps({"error": type(exc).__name__, "reason": str(exc)}, indent=1))
        return 2
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
