"""The real parts of one validator box: ``--stack sn120_v2.assembly:stack``.

One process on the GPU box holds the controller, the round runner (trainer
and evaluator), the folder and the publisher. The object store is R2. The
journal's durable copy is in the store, so the box's disk is only a cache:
a new box runs the same command and continues.

Every setting comes from the environment. A missing one is an error.

  SN120_R2_ENDPOINT, SN120_R2_BUCKET, SN120_R2_ACCESS_KEY_ID,
  SN120_R2_SECRET_ACCESS_KEY, SN120_R2_PREFIX (optional)    the store
  SN120_PUBLIC_URL          where the public zone is served; "none" before a public address exists
  SN120_LINKS_URL (optional)  where the upload link files are served; not set or "none": not published
  SN120_V2_CHAIN_NETWORK    "finney" or a node address: the queue follows the chain and the round
                            seed uses a block hash. "none": no chain read (the smoke test)
  SN120_WORK_DIR, SN120_IMAGE_DIGEST                        the box; read by ``run`` only
  SN120_HEAD_PUBLISH (optional)  "full" (the default): each folded head is uploaded. "chain": the folded
                            weight files stay on the box, and the store gets the LoRAs and the head chain
                            (``headchain.py``). Then also: SN120_CHECKPOINT_EVERY, and the fold settings
                            SN120_FOLD_IMPLEMENTATION, SN120_FOLD_TWICE, SN120_FOLD_DEVICES, SN120_FOLD_THREADS
                            (``headfold.FoldSettings``); read by ``run`` and ``checkpoint`` only
  SN120_CHECK_STREAMS (optional)  how many waiting files the live check reads from the store at one time, 1 to 32.
                            Not set: 1, one file after the other. The verdicts are the same for each count.
                            Read by each command that makes the live check: ``run``, ``status``, ``publish``
                            and ``bootstrap``
  SN120_AFTER_KING (optional)  "serial" (the default): after a king, each step waits for the one before it.
                            "overlap": the fold and the check of the waiting files are before the next open; the
                            other steps run beside the fold or after the open (``afterking.py``). Only with
                            SN120_HEAD_PUBLISH=chain; read by ``run`` only

``run`` prints one line at its start for each of SN120_HEAD_PUBLISH, SN120_CHECK_STREAMS and SN120_AFTER_KING,
with the words NOT SET when the shell does not hold the variable. It prints no line for another setting.

The box holds no wallet. It only reads the chain.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable

from . import layout
from .admission import SERIAL_STREAMS, STREAMS_ENV, HFTokens, LazyPool, StoreAdmission, ThreadedJudge, check_batch, check_streams, pool_grader
from .afterking import ORDER_ENV, OVERLAP, after_king
from .canonical import file_sha256
from .catalog_view import LiveCatalog
from .chain import Feed, SubtensorClient
from .controller import HeadPublish, Stack, StackContext, check_env_pin, stored_irt_snapshot
from .envs.math_pool import load_pool
from .errors import ConfigError, InfraError, VerifyError
from .headchain import CHAIN, MODE_ENV, ChainWriter, checkpoint_every, mode, promote_fold
from .irt import IRTSampler
from .params import Params, require_env
from .publisher import StorePublisher
from .r2 import R2Store
from .rotation import INFO_RULES
from .seams import ObjectStore
from .store import get_record
from .types import ChainSnapshot, HeadManifest
from .worker import LocalRunner

NONE = "none"
# Admission grades the rewards of miner files in its own worker processes, apart from the evaluator's pool.
# A row that is not graded inside the limit makes its file invalid for that check (rule grader_time_limit).
# A normal row takes milliseconds, and math-verify stops itself after 5 seconds per step.
ADMISSION_GRADE_WORKERS = min(8, os.cpu_count() or 1)
ADMISSION_GRADE_TIMEOUT_S = 20.0
WEIGHT_SUFFIX = ".safetensors"
BOX_COMMANDS = ("run", "checkpoint")  # the commands that work on the local head of the box


def _admission_grade_pool():
    """The separate admission grader; never constructed while loading the stack."""
    from .envs.math_grader import GradePool

    return GradePool(workers=ADMISSION_GRADE_WORKERS, timeout_s=ADMISSION_GRADE_TIMEOUT_S)


def _AutoTokenizer():
    """Load transformers only when admission actually needs tokenizer files."""
    from transformers import AutoTokenizer

    return AutoTokenizer


class HeadTokens:
    """Token counts with the tokenizer of the current head.

    The tokenizer files are read from the public store on first use, each one
    checked against the head manifest. So the checker counts tokens with
    exactly the files that the trainer and the evaluator load.
    """

    def __init__(self, store: ObjectStore, cache: Path, journal_manifest: HeadManifest | None = None) -> None:
        self.store, self.cache, self.journal_manifest = store, cache, journal_manifest
        self._tokens: HFTokens | None = None

    def _load(self) -> HFTokens:
        if self._tokens is None:
            try:
                manifest = get_record(self.store, layout.CURRENT, HeadManifest)
            except KeyError:
                # A store that was bootstrapped when the pointer had another key has none at this key until the
                # controller's next tick writes it. The journal's manifest is what that pointer will hold.
                manifest = self.journal_manifest
                if manifest is None:
                    raise ConfigError("the store has no current head yet; run bootstrap first") from None
            base_hash = manifest.head.base_hash
            directory = self.cache / base_hash
            for name, sha in sorted(manifest.base_files.items()):
                path = directory / name
                if name.endswith(WEIGHT_SUFFIX) or (path.is_file() and file_sha256(path) == sha):
                    continue
                self.store.get_file(layout.public_base_file(base_hash, name), path)
                if file_sha256(path) != sha:
                    path.unlink()
                    raise VerifyError(f"{name} of base {base_hash[:16]} does not match the head manifest")
            self._tokens = HFTokens(_AutoTokenizer().from_pretrained(str(directory), local_files_only=True))
        return self._tokens

    def prompt_tokens(self, prompt: str) -> int:
        return self._load().prompt_tokens(prompt)

    def output_tokens(self, text: str) -> int:
        return self._load().output_tokens(text)


class ChainFeed(Feed):
    """Registrations and the round's entropy from one read-only chain connection: opened on first use, and again after a failed read."""

    def __init__(self, netuid: int, network: str) -> None:
        super().__init__(netuid, lambda: SubtensorClient.connect(netuid, network))  # no wallet
        self.network = network


def _read_groups(raw: bytes, hotkey: str, params: Params):
    batch = check_batch(raw, hotkey, params)
    return batch.frozen_stages() if batch.format == "affine-batch-v4" else batch.groups


def box_pins(image_digest: str, params: Params) -> None:
    """The check of the trainer (``check_pins``), with the pinned value and the value of this box in the text.

    No command shows the pinned digests, so the refusal of ``run`` must show them.
    """
    try:
        from .gpu.plan import check_pins

        check_pins(image_digest, params)
    except InfraError as exc:
        from .gpu import plan

        code = globals().get("code_digest", plan.code_digest)()
        recipe, differs = params.recipe, []
        if image_digest not in recipe.image_digests:
            differs.append(f"image digest: pinned {' or '.join(recipe.image_digests)}, this box has {image_digest} (the value of SN120_IMAGE_DIGEST)")
        if recipe.code_digest and recipe.code_digest != code:
            differs.append(f"code digest: pinned {recipe.code_digest}, this box has {code}")
        raise InfraError("; ".join(differs) or str(exc)) from None


def setting(name: str, meaning: str) -> str:
    """One line for the start of ``run``: what a setting does now, and whether the shell holds it."""
    value = os.environ.get(name, "").strip()
    return f"{meaning} ({name}={value})" if value else f"{meaning} ({name} is NOT SET: this is the default)"


# Commands that must not take the journal lock. They read the local journal
# with ``load()`` only, even when the stack would otherwise catch up from the store.
LOCK_FREE_COMMANDS = frozenset({"refresh-public-queue"})


def stack(context: StackContext) -> Stack:
    store = R2Store.from_env()
    # ``refresh-public-queue`` must not call journal.pull: that takes the lock
    # the run loop needs. The local journal is the live file on this box.
    state = context.load(store if context.command not in LOCK_FREE_COMMANDS else None)
    params = context.params
    pool = load_pool()
    pool_runtime = None
    # refresh-public-queue must not construct PoolRuntime: its init takes the
    # shared reserve ingest lock and can block the run loop's exclusive ingest.
    if params.rotation_enabled and context.command not in LOCK_FREE_COMMANDS and context.command != "set-params":
        from .pool_runtime import PoolRuntime
        pool_runtime = PoolRuntime(store, params, state)
    if context.command != "set-params":
        check_env_pin(params)
    tokens = HeadTokens(store, context.state_dir / "tokenizer", state.manifest)
    grades = LazyPool(_admission_grade_pool)  # starts at the first file that was not already judged by the run loop
    # The public queue refresh judges files against the loop's catalog (base pool plus reserve), read-only and lock-free:
    # a PoolRuntime would take the reserve ingest lock, and the base pool alone shows reserve-task files as valid.
    admission_pool = pool_runtime if pool_runtime else pool
    if pool_runtime is None and params.rotation_enabled and context.command in LOCK_FREE_COMMANDS:
        admission_pool = LiveCatalog(allow_retired=params.rotation_rule in INFO_RULES)
    # One chunk is one row for each worker: a file whose rows all hang costs one time limit, not several.
    streams = check_streams()
    admission = StoreAdmission(store, params, tokens=tokens, grader=pool_grader(admission_pool, grades, chunk=ADMISSION_GRADE_WORKERS), streams=streams)
    if context.command in LOCK_FREE_COMMANDS:
        admission.judge = ThreadedJudge(admission, max(streams, ADMISSION_GRADE_WORKERS))
    order = after_king()
    if order == OVERLAP and mode() != CHAIN:
        raise ConfigError(f"{ORDER_ENV}={OVERLAP} needs {MODE_ENV}={CHAIN}: in the mode {mode()!r} the upload of the folded head is the wait, and this order does not move it")
    shown = (
        setting(MODE_ENV, f"the head goes public in the mode {mode()!r}"),
        setting(STREAMS_ENV, "the check of the waiting files reads " + ("one file after the other" if streams == SERIAL_STREAMS else f"{streams} files at one time")),
        setting(ORDER_ENV, "after a king, " + ("only the fold is before the next open (the order 'overlap')" if order == OVERLAP else "each step waits for the one before it (the order 'serial')")),
    )
    sampler = IRTSampler(pool_runtime.active_ids if pool_runtime else pool.task_ids, params, snapshot=stored_irt_snapshot(store, state))
    public_url = require_env("SN120_PUBLIC_URL")
    links_url = os.environ.get("SN120_LINKS_URL", "").strip()
    publisher = StorePublisher(store, "" if public_url == NONE else public_url, "" if links_url == NONE else links_url,
                               prompt_pool=pool_runtime if pool_runtime else pool, enrichment_log=logging.getLogger(__name__))
    network = require_env("SN120_V2_CHAIN_NETWORK")
    feed = None if network == NONE else ChainFeed(params.netuid, network)
    chain: Callable[[], ChainSnapshot] | None = feed.snapshot if feed else None
    entropy: Callable[[], str] = feed.entropy if feed else lambda: os.urandom(16).hex()
    entropy_now: Callable[[], str] | None = feed.entropy_now if feed else None
    runner = folder = pins = rollout_publisher = None
    if context.command == "run":
        from .gpu.evaluator import VllmEvaluator
        from .gpu.fold_input import FoldInputs
        from .gpu.folder import LoraFolder
        from .gpu.plan import BoxConfig
        from .gpu.trainer import LoraTrainer
        from .envs.math_grader import GradePool

        box = BoxConfig.from_env()
        evaluator_pool = pool_runtime if pool_runtime else pool
        fold_input = FoldInputs(box.work_dir, state.genesis)
        trainer = LoraTrainer(store, box, _read_groups, fold_input=fold_input)
        evaluator = VllmEvaluator(store, box, evaluator_pool, LazyPool(GradePool), fold_input=fold_input)
        from .gpu.solo import SoloRunner
        from .rollouts import GateRolloutPublisher

        runner = SoloRunner(trainer, evaluator, lambda: int(time.time()), box.image_digest)
        rollout_publisher = GateRolloutPublisher(store, box.work_dir)
        folder = LoraFolder(store, box, fold_input=fold_input)
        pins = functools.partial(box_pins, box.image_digest)  # the check of the trainer, made before any work starts
    head = HeadPublish()
    if context.command in LOCK_FREE_COMMANDS and state.heads:
        # Read the already published chain only. This sidecar must never write
        # the head chain or reconstruct it with ChainWriter.
        from .headchain import tail

        doc = json.loads(store.get(layout.HEAD_CHAIN)) if mode() == CHAIN and store.exists(layout.HEAD_CHAIN) else None
        if doc is not None:
            shown_chain = tail(doc)
            head = HeadPublish(chain=lambda state: shown_chain)
    if mode() == CHAIN and context.command not in LOCK_FREE_COMMANDS:
        writer = ChainWriter(store)
        head = HeadPublish(promote=promote_fold, chain=writer)
    if mode() == CHAIN and context.command in (*BOX_COMMANDS, "liquid-run"):
        from .gpu.fold_input import FoldInputs
        from .gpu.plan import BoxConfig
        from .headfold import ChainFolder, FoldSettings, HeadKeeper

        box, settings = BoxConfig.from_env(), FoldSettings.from_env()
        if context.command == "liquid-run":
            folder = ChainFolder(store, box, settings, fold_input=FoldInputs(box.work_dir, state.genesis))
            head = dataclasses.replace(head, proven=folder.proven)
        elif folder is not None:
            folder = ChainFolder(store, box, settings, fold_input=fold_input)
            head = dataclasses.replace(head, proven=folder.proven)
        keeper = HeadKeeper(store, box.work_dir, writer, checkpoint_every(), settings, proven=head.proven)
        head = dataclasses.replace(head, prepare=keeper.prepare, after_round=keeper.after_round, checkpoint=keeper.checkpoint)
    overlap = order == OVERLAP and context.command == "run"
    return Stack(store, admission, sampler, runner, folder, publisher, entropy=entropy, chain=chain, pins=pins, mirror=True, head=head, rollout_publisher=rollout_publisher, settings=shown, overlap=overlap, entropy_now=entropy_now, pool=pool_runtime, prompt_pool=pool_runtime if pool_runtime else pool)
