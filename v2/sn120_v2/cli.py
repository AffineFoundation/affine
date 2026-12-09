"""Command line: ``python -m sn120_v2 <command>``.

  sim         a whole validator on CPU with fake training and scoring; no GPU, no network
  bootstrap   first start: pin the parameters, write the genesis head, the state carried over
              from v1 and the first queue, then publish llms.txt and mining.json
  run         the round loop
  status      read-only summary; with ``--stack`` also the count of queued files per verdict rule
  publish     read-only for the journal: write llms.txt and mining.json again
  refresh-public-queue  read-only for the journal (never takes the lock): re-check waiting
              files, including mid-round registrations still only on chain, and publish the
              public queue; safe while a round is RUNNING
  checkpoint  read-only for the journal: with a stack that keeps the folded weight files on the box, upload the
              full files of the last folded head now and mark it as a checkpoint (``run`` can go on)
  round       print the summary of a closed round as a short text to paste
  retag-irt   idle only: aim the IRT table at a known head; ``--dry-run`` writes nothing
              (stop ``run`` first: without ``--dry-run`` this command takes over the journal)
  dedup-dryrun  offline analysis of explicit frozen batches and optional LoRA directories; writes nothing
  set-params  pin new parameters (stop ``run`` first: this command takes over the journal)
  end-round   end the open round now with no decision, when its box is dead: nobody is charged, and its
              seats are first in the next round (this command takes over the journal). With a box result
              of that round in the store it ends nothing and exits with 3: ``run`` judges that result
  release-seat  undo what a fault of the box did to seats: a held seat takes a turn again, and the count of
              failures of a seat is 0 again (stop ``run`` first: this command takes over the journal)
  front-seats  between rounds: send the waiting seats of the named hotkeys to the front and clear ``demoted``;
              nothing is charged or counted. ``--dryrun`` shows the change and writes nothing (stop ``run`` first:
              without ``--dryrun`` this command takes over the journal). Every reader of the journal needs this code
  requeue-seats  between rounds: put named dropped seats back in registration order and clear their requeue ban;
              nothing is charged or counted. ``--dryrun`` shows the change and writes nothing (stop ``run`` first:
              without ``--dryrun`` this command takes over the journal). Every reader of the journal needs this code
  force-sync  for a chain sync that ``run`` refuses because more than a quarter of the seats would leave:
              show the changes that two chain reads agree on; with ``--confirm-remove N`` apply them once
              (stop ``run`` first: with ``--confirm-remove`` this command takes over the journal)

``--stack module:function`` names the builder of the parts. The real ones are
``sn120_v2.assembly:stack``; the CPU ones are ``sn120_v2.sim:stack``.
Nothing here has a default path. The state directory is always an argument.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import re
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from . import layout
from .afterking import Overlap
from .controller import Controller, Stack, StackContext, check_env_pin, public_snapshot
from .errors import ConfigError, FencedError, HeadLost, InfraError, V2Error
from .journal import JOURNAL_FILE, Journal, Mirror
from .params import GenesisSpec, Params, Recipe, load_params
from .payout import paid_set, payees
from .public import phase, public_text, round_text
from .queue import BACK, FRONT, FrontMove, SyncPlan, plan_front, plan_sync, waiting, zone
from .sim import SimWorld, sim_params
from .dedup import dryrun
from .state import SEATS_FRONTED, SEATS_REQUEUED, State, load, revert_refusal
from .stopafter import SAID, StopRequest, say, stamp
from .store import publish_head, timed, verify_files
from .types import ChainSnapshot, QueueEntry, Registration, V1Import, Verdict


HEAD_LOST_EXIT = 75  # ``run`` stopped because the local head did not read back as folded. The run loop takes every code but 0, 2, 130 and 143 as a crash, and starts ``run`` again
STOP_CLOSE_PUBLISH_TRIES = 10  # only a requested stop with no open round and a close-publication problem; never ordinary idle polling


def now() -> int:
    return int(time.time())


def summary(state: State, params: Params) -> dict[str, Any]:
    return {
        "phase": phase(state),
        "head": state.head.version_id,
        "head_folded": state.head.folded,
        "heads": len(state.heads),
        "rounds_closed": state.round_seq - (1 if state.round else 0),
        "last_outcomes": [record.outcome for record in state.rounds[-10:]],
        "queue": len(state.queue),
        "served": len(state.served_regs),
        "kings": [king.uid for king in payees(state.kings, params.kings_window)],
        "paid_kings": [{"uid": king.uid, "round_id": king.round_id} for king in paid_set(state.kings, state.null_rounds, params)],
        "null_prune_from_round": params.null_prune_from_round,
        "params_hash": params.params_hash,
        "journal_records": state.last_seq + 1,
    }


def load_stack(spec: str, context: StackContext) -> Stack:
    module_name, _, function_name = spec.partition(":")
    if not module_name or not function_name:
        raise ConfigError(f"--stack must be module:function, got {spec!r}")
    builder: Callable[[StackContext], Stack] = getattr(importlib.import_module(module_name), function_name)
    return builder(context)


def open_stack(args: argparse.Namespace, command: str) -> tuple[StackContext, Stack]:
    given = load_params(args.params) if getattr(args, "params", None) else None
    context = StackContext(Path(args.state_dir), given or Params(), command)
    stack = load_stack(args.stack, context)
    pinned = (context.state_dir / JOURNAL_FILE).exists() and load(context.state_dir / JOURNAL_FILE).params
    if pinned:  # the journal's parameters are the only ones in force
        if given and command != "set-params" and given.params_hash != pinned.params_hash:
            raise ConfigError("--params differs from the parameters pinned in the journal; change them with set-params")
        context.params = pinned
    return context, stack


def open_controller(args: argparse.Namespace, command: str) -> tuple[Controller, Stack]:
    """Take over the journal as its one writer. A controller that still runs elsewhere stops at its next write."""
    context, stack = open_stack(args, command)
    owner = f"{os.uname().nodename}:{os.getpid()}"
    journal = Journal(context.state_dir / JOURNAL_FILE, owner, now(), Mirror(stack.store) if stack.mirror else None)
    controller = Controller(journal, stack.store, stack.admission, stack.sampler, context.params, folder=stack.folder, publisher=stack.publisher, pins=stack.pins, head=stack.head, pool=stack.pool, prompt_pool=stack.prompt_pool, rollout_publisher=stack.rollout_publisher)
    return controller, stack


def read_state(args: argparse.Namespace, command: str) -> tuple[State, Params, Stack | None]:
    """The state without taking over the journal. With a stack that mirrors the journal, the store's copy is read."""
    if not getattr(args, "stack", None):
        state = load(Path(args.state_dir) / JOURNAL_FILE)
        return state, state.params or Params(), None
    context, stack = open_stack(args, command)
    state = context.load(stack.store if stack.mirror else None)
    return state, context.params, stack


def verdict_rule(verdict: Verdict | None) -> str:
    """The name under which ``status`` counts a queued file."""
    if verdict is None:
        return "no file"
    if verdict.valid:
        return "valid"
    return verdict.rule or "invalid: " + re.sub(r"\d+", "N", verdict.reason)[:80]


def print_round(stack: Stack, round_id: str) -> None:
    print(round_text(json.loads(stack.store.get(layout.round_file(round_id)))), flush=True)


def cmd_sim(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    world = SimWorld(Path(args.state_dir), sim_params())
    uid = 0
    for _ in range(args.rounds):
        for _ in range(args.miners):
            uid += 1
            quality = rng.choice([0.0, 0.0, -0.1, 0.05, 0.25]) if uid % 5 else None  # every fifth miner has no file
            world.register(uid, quality)
        world.round()
    live = summary(world.controller.state, world.params)
    replayed = summary(load(Path(args.state_dir) / JOURNAL_FILE), world.params)
    print(json.dumps({"summary": live, "replay_matches": live == replayed}, indent=2))
    return 0 if live == replayed and live["phase"] == "IDLE" else 1


def cmd_bootstrap(args: argparse.Namespace) -> int:
    read = lambda path: Path(path).read_text(encoding="utf-8")
    genesis = GenesisSpec.from_json(read(args.genesis))
    files = json.loads(read(args.genesis_files))
    v1 = V1Import.from_json(read(args.v1_import)) if args.v1_import else None
    chain = ChainSnapshot.from_json(read(args.chain)) if args.chain else None
    controller, stack = open_controller(args, "bootstrap")
    if controller.state.heads:
        raise V2Error("this journal already has a genesis; refusing to bootstrap again")
    # Fail closed before the journal gets a genesis: the head's files must be in the store with their hashes.
    print("checking every genesis file in the store against its sha256 (the weights are large: this takes minutes)", file=sys.stderr, flush=True)
    verify_files(stack.store, layout.public_base_prefix(genesis.base_hash), files["base_files"])
    verify_files(stack.store, layout.public_master_prefix(genesis.base_fp32_master_digest), files["master_files"])
    controller.bootstrap(genesis, files["base_files"], files["master_files"], now(), v1)
    if chain is not None:
        controller.sync_registrations(chain, now())
    params = controller.params
    # llms.txt and mining.json go out before the first round, with the first queue and the verdict on each waiting file.
    published = controller.publish(now(), check_files=True)
    print(json.dumps(summary(controller.state, params) | {"published": published}, indent=2))
    if controller.last_error:
        print(f"not finished: {controller.last_error}", file=sys.stderr)
        return 1
    return 0


def stopped_text(controller: Controller) -> str:
    """What is true when ``run`` stops for a request, for its one line."""
    last = controller.state.rounds[-1] if controller.state.rounds else None
    text = f"Round {last.round_id} is closed ({last.outcome}). " if last else ""
    text += "No round is open. All that a close writes is in the store."
    if controller.overlap is not None:
        text += " The second sha256 of the local head passed."
    return text + " run ends with exit code 0."


def cmd_run(args: argparse.Namespace) -> int:
    controller, stack = open_controller(args, "run")
    if stack.runner is None:
        raise ConfigError("this stack has no round runner")
    for line in stack.settings:  # a setting that the shell does not hold shows here: it does not pass in silence
        print(f"setting: {line}", file=sys.stderr, flush=True)
    raise_nofile_limit()
    stop = StopRequest.from_env()
    if stop.path is not None:
        say(stop.at_start())
    if stack.head.prepare is not None:
        with timed("the proof of the local head"):
            stack.head.prepare(controller.state)
    overlap = Overlap(stack.chain) if stack.overlap else None
    if overlap is not None:
        controller.use_overlap(overlap)
    done = idle = stop_close_failures = 0
    told = obeyed = stopped = None
    hold = (lambda: stop.asked() is not None) if stop.path is not None else None
    while args.rounds is None or done < args.rounds:
        # A request to stop after the round (``stopafter.py``) is read before a round opens, and nowhere else: here,
        # and in ``run_round`` after it finished a round that it found open (``hold``).
        asked = stop.asked()
        controller.stop_requested(asked is not None)
        if asked is not None and controller.state.round is None:
            waits = controller.close_in_public(now())
            if not waits:
                try:
                    if controller.overlap is not None:
                        with timed("the stop after the round: the wait for the second sha256 of the local head"):
                            controller.local_head_proven()
                except HeadLost as exc:
                    # As in a round: this ``run`` must not end as if these files were the head. The run loop starts ``run``
                    # again, that start rebuilds the head from the chain, finds the request, and stops.
                    say(f"stopped: {exc}")
                    say(f"{SAID}not obeyed yet, the request of {stamp(asked)} stays. The next start of run rebuilds the local head and then stops for it.")
                    return HEAD_LOST_EXIT
                obeyed = asked
                break
            stop_close_failures += 1
            if stop_close_failures >= STOP_CLOSE_PUBLISH_TRIES:
                last = controller.state.rounds[-1] if controller.state.rounds else None
                stopped = "The close is recorded. "
                if last:
                    stopped += f"Round {last.round_id} is closed ({last.outcome}). "
                stopped += (f"No round is open. A close-publish error remained after {STOP_CLOSE_PUBLISH_TRIES} tries. "
                            f"The next start of run should publish the recorded close; it opens no new round while this request stays. "
                            f"Last wait: {public_text(waits)}")
                obeyed = asked
                break
            say(f"{SAID}asked at {stamp(asked)}. No round is open, and run opens none. Not all that a close writes is in the store yet: {waits}. The next try is in {args.idle_sleep:g} s.")
            idle += 1
            if args.max_idle is not None and idle >= args.max_idle:
                break
            time.sleep(args.idle_sleep)
            continue
        if asked is not None and told != (asked, controller.state.round.round_id):
            told = (asked, controller.state.round.round_id)
            say(f"{SAID}asked at {stamp(asked)}. Round {told[1]} is open (phase {phase(controller.state)}): run stops when it is closed.")
        record = None
        try:
            if stack.chain is not None:
                with timed("the read of the chain and the sync of the registrations"):
                    ahead = overlap.snapshot(now()) if overlap is not None else None  # ``overlap``: read beside the fold of the last king
                    controller.sync_registrations(ahead or (overlap.on_chain(stack.chain) if overlap is not None else stack.chain()), now())
            # ``overlap``: the block of the seed is read at the open, not here. So the seed is not older than it is with ``serial``.
            if overlap is not None and stack.entropy_now:
                entropy = lambda: overlap.on_chain(stack.entropy_now)  # noqa: E731
            else:
                entropy = stack.entropy() if stack.entropy else os.urandom(16).hex()
            record = controller.run_round(stack.runner, now, entropy, hold)
            if record is not None and controller.state.round is None:
                controller.stop_requested(stop.asked() is not None)
        except FencedError:
            raise
        except HeadLost as exc:
            # The local files of the head are not what the fold wrote. The round that ran on them ended with a failed lease:
            # no result of it is stored, and nobody is charged. This ``run`` must not go on with these files. The run loop
            # takes this exit code as a crash and starts ``run`` again, and that start rebuilds the head from the chain.
            print(f"stopped: {exc}", file=sys.stderr, flush=True)
            return HEAD_LOST_EXIT
        except InfraError as exc:  # the chain or the store did not answer: nothing was decided, so the next pass continues
            print(f"waiting: {exc}", file=sys.stderr, flush=True)
        if stack.head.after_round is not None:  # also on a pass with no new round: a fold that was put off closes its round there
            stack.head.after_round(controller.state)
        if record is None and controller.state.round is None and hold is not None and hold():
            continue  # no round is open and none was opened: the start of the next pass stops ``run``
        if record is None:
            idle += 1
            state = controller.state
            note = f"idle: {len(waiting(state.queue))} seats wait, phase {phase(state)}"
            print(note + (f", last problem: {controller.last_error}" if controller.last_error else ""), file=sys.stderr, flush=True)
            controller.publish(now(), only_changes=True)  # a new or changed miner file shows up while no round runs
            if args.max_idle is not None and idle >= args.max_idle:
                break
            time.sleep(args.idle_sleep)
            continue
        done, idle = done + 1, 0
        print_round(stack, record.round_id)
    if overlap is not None:  # the steps that waited for a next open: there is none in this ``run``
        overlap.flush(now())
    print(json.dumps(summary(controller.state, controller.params), indent=2), flush=True)
    if obeyed is not None:
        stop.obeyed(obeyed, stopped or stopped_text(controller))  # the last line of this ``run``
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state, params, stack = read_state(args, "status")
    report = summary(state, params)
    # A seat is held after params.max_infra_attempts counted failures (no_decision); release-seat undoes both.
    report["held_seats"] = sorted(seat.reg.uid for seat in state.queue.values() if seat.held)
    report["seats_with_counted_failures"] = sum(1 for seat in state.queue.values() if seat.infra_attempts and not seat.held)
    if stack is not None:
        seats = waiting(state.queue)
        verdicts = stack.admission.verdicts([seat.reg.hotkey for seat in seats])
        report["queued_files"] = dict(sorted(Counter(verdict_rule(verdicts.get(seat.reg.hotkey)) for seat in seats).items()))
    print(json.dumps(report, indent=2))
    return 0


def cmd_checkpoint(args: argparse.Namespace) -> int:
    """Upload the full files of the last folded head and mark it as a checkpoint. ``run`` can go on: the journal is only read."""
    state, _, stack = read_state(args, "checkpoint")
    if stack is None or stack.head.checkpoint is None:
        raise ConfigError("this stack makes no checkpoints: each folded head is uploaded in full")
    print(json.dumps(stack.head.checkpoint(state)))
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    state, params, stack = read_state(args, "publish")
    if stack.publisher is None:
        raise ConfigError("this stack has no publisher")
    checked = now()  # this reads the file of every waiting seat
    verdicts = stack.admission.verdicts([seat.reg.hotkey for seat in waiting(state.queue)])
    if state.round is None and state.manifest is not None:
        # Idle (for example after revert-head): the store pointer follows the journal before the public files.
        current = stack.store.get(layout.CURRENT) if stack.store.exists(layout.CURRENT) else b""
        if current != state.manifest.to_json():
            publish_head(stack.store, state.manifest)
    stack.publisher.publish(public_snapshot(
        stack.head, state, params, now(), verdicts, checked,
        waiting_for_seats=sum(verdict.valid for verdict in verdicts.values()) < params.n_min_start,
    ))
    valid = sum(verdict.valid for verdict in verdicts.values())
    print(json.dumps({"published": True, "head": state.head.version_id, "queue": len(state.queue), "valid_files": valid}))
    return 0


def cmd_refresh_public_queue(args: argparse.Namespace) -> int:
    """Rebuild the public queue from a lock-free journal load and publish it.

    Safe while ``run`` holds the journal. Mid-round chain registrations are
    previewed in memory only; the journal is not synced here.
    """
    from .headchain import ChainWriter
    from .irt import IRTSampler
    from .queue_refresh import cache_path, load_journal, refresh, run_verdicts_path

    def progress(stage: str) -> None:
        print(f"refresh-public-queue: {stage}", file=sys.stderr, flush=True)

    progress("building CPU-only stack")
    context, stack = open_stack(args, "refresh-public-queue")
    progress("stack ready; no evaluator, vLLM or chain writer")
    if isinstance(stack.head.chain, ChainWriter):
        raise ConfigError("refresh-public-queue requires a read-only head view")
    if stack.publisher is None or stack.admission is None:
        raise ConfigError("this stack has no publisher or admission")
    params = context.params

    def once() -> dict:
        progress("loading journal")
        current = load_journal(context.state_dir)
        current_params = current.params or params
        progress("reading chain registrations" if stack.chain is not None else "using journal registrations")
        current_chain = stack.chain() if stack.chain is not None else None
        current_irt = stack.sampler.public_snapshot() if isinstance(getattr(stack, "sampler", None), IRTSampler) else None
        progress("checking waiting files against same-byte run verdicts")
        report = refresh(
            state=current, params=current_params, admission=stack.admission, now=now(),
            chain=current_chain, head=stack.head, publisher=stack.publisher,
            cache=cache_path(context.state_dir), irt_snapshot=current_irt, publish=True,
            run_verdicts=run_verdicts_path(context.state_dir),
        )
        shown = {key: report[key] for key in (
            "published", "phase", "round_id", "files_checked_at", "length", "valid_files", "preview_added"
        )}
        print(json.dumps(shown, indent=2), flush=True)
        return shown

    if getattr(args, "loop", False):
        interval = float(args.interval)
        while True:
            try:
                once()
            except Exception as exc:  # a single failed pass must not stop the sidecar
                print(f"refresh-public-queue: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            time.sleep(interval)
    once()
    return 0


def resolve_head(state: State, given: str) -> str:
    """A head version id from its full 64-hex form or a unique prefix of at least 12 hex characters."""
    given = given.strip().lower()
    if len(given) < 12 or any(c not in "0123456789abcdef" for c in given):
        raise V2Error("--to must be a version id or a unique prefix of at least 12 hex characters")
    found = sorted({head.version_id for head in state.heads if head.version_id.startswith(given)})
    if len(found) != 1:
        raise V2Error(f"--to {given} names {len(found)} heads; give a longer prefix" if found else f"no head starts with {given}")
    return found[0]


def cmd_revert_head(args: argparse.Namespace) -> int:
    """Operator: make an earlier folded ancestor the head again. Idle only; paid kings are untouched."""
    if not args.reason.strip():
        raise V2Error("--reason must not be empty")
    state, _, stack = read_state(args, "revert-head")  # refusals never take over the journal
    target = resolve_head(state, args.to)
    refusal = revert_refusal(state, target)
    if refusal:
        raise V2Error(refusal)
    if not args.dry_run:
        controller, stack = open_controller(args, "revert-head")
        state = controller.state
    current = state.head
    keep = next(index for index, head in enumerate(state.heads) if head.version_id == target) + 1
    target_head = state.heads[keep - 1]
    report = {
        "dry_run": bool(args.dry_run),
        "from_version_id": current.version_id,
        "to_version_id": target,
        "reason": args.reason,
        "reverted_away": [head.version_id for head in state.heads[keep:]],
        "base_hash": target_head.base_hash,
        "base_fp32_master_digest": target_head.base_fp32_master_digest,
        "kings_untouched": len(state.kings),
    }
    if stack is not None:
        report["target_checkpoint_marker"] = stack.store.exists(layout.head_checkpoint(target))
    if not args.dry_run:
        manifest = controller.revert_head(target, args.reason, now())
        report["head_version_id"] = manifest.head.version_id
        report["store_pointer"] = (stack.store.exists(layout.CURRENT) and stack.store.get(layout.CURRENT) == manifest.to_json())
    print(json.dumps(report, indent=2))
    return 0


def cmd_rearm_confirmation(args: argparse.Namespace) -> int:
    """Operator: put back the deferred crown that a no_decision confirmation dropped. Idle only; nothing is paid here."""
    from .state import rearm_batch_refusal, rearm_refusal

    if not args.reason.strip():
        raise V2Error("--reason must not be empty")
    state, _, stack = read_state(args, "rearm-confirmation")  # the dry run and refusals never take over the journal
    refusal = rearm_refusal(state, args.round)
    record = next((record for record in reversed(state.rounds) if record.round_id == args.round), None)
    pending = record.parent.pending if record is not None and record.parent is not None else None
    batch = rearm_batch_refusal(stack.store, pending) if stack is not None and pending is not None else None
    report: dict[str, Any] = {
        "dry_run": bool(args.dry_run),
        "confirmation_round_id": args.round,
        "accepted": not refusal and not batch,
        "refusal": refusal or batch or "",
        "crown_round_id": pending.crown_round_id if pending is not None else None,
        "new_version_id": pending.new_version_id[:12] if pending is not None else None,
        "batch_sha256_check": None if batch is None else ("ok" if not batch else "failed"),
        "head_version_id": state.head.version_id,
    }
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return 0
    if refusal:
        raise V2Error(refusal)
    controller, stack = open_controller(args, "rearm-confirmation")
    rearmed = controller.rearm_confirmation(args.round, args.reason, now())
    state = controller.state
    report |= {"accepted": True, "refusal": "", "batch_sha256_check": "ok", "phase": phase(state),
               "pending_king": {"crown_round_id": rearmed.crown_round_id, "new_version_id": rearmed.new_version_id[:12],
                                "parent_version_id": rearmed.parent_version_id[:12]},
               "head_version_id": state.head.version_id}
    print(json.dumps(report, indent=2))
    return 0


def cmd_retag_irt(args: argparse.Namespace) -> int:
    """Operator: aim IRT at a known head. Idle only; replay needs no new record."""
    from .irt import IRTSampler

    state, _, stack = read_state(args, "retag-irt")  # refusals never take over the journal
    if state.round is not None:
        raise V2Error(f"round {state.round.round_id} is open; retag IRT only between rounds")
    target = resolve_head(state, args.to)
    if stack is None or not isinstance(stack.sampler, IRTSampler):
        raise ConfigError("retag-irt needs a stack with an IRT sampler")
    current = stack.sampler.public_snapshot()
    if target not in current["heads"]:
        raise V2Error("the IRT table has no ability record for --to")
    if args.dry_run:
        controller = None
    else:
        controller, stack = open_controller(args, "retag-irt")
    before = stack.sampler.public_snapshot()
    snapshot_id = stack.sampler.retag(target)
    after = stack.sampler.public_snapshot()
    report = {
        "dry_run": bool(args.dry_run),
        "current": {"head_version_id": current["head_version_id"], "head_ability": current["head_ability"]},
        "target": {"head_version_id": after["head_version_id"], "head_ability": after["head_ability"]},
        "to_version_id": target,
        "head_version_id": after["head_version_id"],
        "head_ability": after["head_ability"],
        "snapshot_id": snapshot_id,
        "replayed_head_reverted": controller is not None and before["snapshot_id"] != current["snapshot_id"],
    }
    if not args.dry_run:
        controller.retag_irt(target, now())
        report["stored"] = stack.store.exists(layout.irt_snapshot(snapshot_id))
    print(json.dumps(report, indent=2))
    return 0


def cmd_round(args: argparse.Namespace) -> int:
    state, _, stack = read_state(args, "round")
    if not args.round and not state.rounds:
        raise V2Error("no round has closed yet")
    key = layout.round_file(args.round or state.rounds[-1].round_id)
    if args.json:
        print(stack.store.get(key).decode())
    else:
        print(round_text(json.loads(stack.store.get(key))))
    return 0


def changed_params(before: Params, after: Params) -> dict[str, dict[str, Any]]:
    """Each parameter whose value differs, with both values. A value of the recipe has the name ``recipe.<name>``."""

    def flat(params: Params) -> dict[str, Any]:
        data = {name: getattr(params, name) for name in (*Params.LEFT_OUT_AT_DEFAULT, *Params.LEGACY_FIELDS)} | params.to_dict()
        # The stored form leaves out a recipe field that has its default (``Recipe.LEFT_OUT_AT_DEFAULT``). Here it is shown.
        recipe = {name: getattr(params.recipe, name) for name in Recipe.LEFT_OUT_AT_DEFAULT} | data.pop("recipe")
        return data | {f"recipe.{name}": value for name, value in recipe.items()}

    old, new = flat(before), flat(after)
    return {name: {"before": old[name], "after": new[name]} for name in old.keys() | new.keys() if old[name] != new[name]}


def cmd_set_params(args: argparse.Namespace) -> int:
    controller, _ = open_controller(args, "set-params")
    before = controller.params
    # The round pins every behavior. A digest-only recovery file must not turn on new behavior by omission.
    if controller.state.round is not None and controller.state.round.decision is not None:
        try:
            data = json.loads(Path(args.params).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read params file {args.params}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError("a params override file must hold a JSON object")
        proposed = Params.from_dict(before.to_dict() | data)
    else:
        proposed = load_params(args.params)
    check_env_pin(proposed)
    controller.set_params(proposed, now())
    after = controller.params
    # A key that the file does not hold is back at its default, so the operator must see every value that moved.
    print(json.dumps({"params_hash_before": before.params_hash, "params_hash": after.params_hash, "changed": changed_params(before, after)}))
    return 0


RESULT_STORED = 3  # exit code of end-round when it ends nothing because a box result waits for run


def cmd_end_round(args: argparse.Namespace) -> int:
    controller, stack = open_controller(args, "end-round")
    record = controller.state.round
    if record is None or record.decision is not None:
        raise V2Error("no round is open and undecided; a decided round is finished by run")
    stored = [lease.lease_id for lease in record.leases if lease.status == "open" and stack.store.exists(layout.sealed_result(record.round_id, lease.lease_id))]
    if stored and not args.discard_result:
        note = f"kept: round {record.round_id} has a box result in the store ({', '.join(stored)}); run judges it."
        print(note + " Nothing was ended. --discard-result ends the round without it.", file=sys.stderr)
        return RESULT_STORED
    while (record := controller.state.round) is not None and record.decision is None:
        lease = next(lease for lease in record.leases if lease.status == "open")
        controller.fail_lease(lease.lease_id, "ended by the operator", now())
    print(json.dumps(summary(controller.state, controller.params), indent=2))
    return 0


def cmd_release_seat(args: argparse.Namespace) -> int:
    controller, _ = open_controller(args, "release-seat")
    marked = sorted((seat for seat in controller.state.queue.values() if seat.held or seat.infra_attempts), key=lambda seat: seat.reg.key)
    if not args.all:
        clean = sorted(set(args.uid) - {seat.reg.uid for seat in marked})
        if clean:
            raise V2Error(f"no seat of UID {', '.join(map(str, clean))} is held or has a counted failure; nothing was released")
        marked = [seat for seat in marked if seat.reg.uid in args.uid]
    if not marked:
        raise V2Error("no seat is held or has a counted failure; nothing was released")
    for seat in marked:
        controller.release_seat(seat.reg.key, now())
    released = [
        {"uid": seat.reg.uid, "registration_block": seat.reg.registration_block, "hotkey": seat.reg.hotkey, "was_held": seat.held, "counted_failures": seat.infra_attempts}
        for seat in marked
    ]
    print(json.dumps({"released": released}, indent=2))
    return 0


def front_report(state: State, hotkeys: list[str]) -> tuple[list[FrontMove], dict[str, Any]]:
    """What ``front-seats`` changes in this state. Refused when a round is open or a hotkey has no waiting seat."""
    if state.round is not None:
        raise V2Error(f"nothing was changed: round {state.round.round_id} is open (phase {phase(state)}). The command runs only between rounds, in phase IDLE")
    moves, order = plan_front(state.queue, state.served_hotkeys, hotkeys)
    named = {move.seat.reg.key for move in moves}
    before = {seat.reg.key: place for place, seat in enumerate(waiting(state.queue))}
    seats = [
        {
            "uid": move.seat.reg.uid,
            "hotkey": move.seat.reg.hotkey,
            "registration_block": move.seat.reg.registration_block,
            "changed": move.changed,
            "position": {"before": move.position_before, "after": move.position_after},
            "front": {"before": move.seat.front, "after": True},
            "demoted": {"before": move.seat.demoted, "after": False},
            "held": move.seat.held,
            "counted_failures": move.seat.infra_attempts,
        }
        for move in moves
    ]
    report = {
        "seats": seats,
        "seats_to_change": sum(move.changed for move in moves),
        "other_seats_whose_position_shifts": sum(1 for place, seat in enumerate(order) if seat.reg.key not in named and before[seat.reg.key] != place),
        "front_seats_after": [seat.reg.uid for seat in order if seat.front],
        "charged": 0,
    }
    return moves, report


def cmd_front_seats(args: argparse.Namespace) -> int:
    """Send waiting seats to the front, for turns outside v2 that were never judged. All or nothing, and only between rounds."""
    reason = args.reason.strip()
    if not reason:
        raise V2Error("nothing was changed: --reason is empty")
    state, _, _ = read_state(args, "front-seats")  # the journal copy in the store; this takes over nothing
    moves, report = front_report(state, args.hotkey)
    report = {"dry_run": args.dry_run, "written": False, "reason": reason} | report
    if not report["seats_to_change"]:
        print(json.dumps(report, indent=2))
        print("nothing to change: each of these seats is at the front already and is not demoted. Nothing was written.", file=sys.stderr)
        return 0
    if args.dry_run:
        print(json.dumps(report, indent=2))
        print("dry run: nothing was written, to the journal or to the store. The same command without --dryrun writes exactly this.", file=sys.stderr)
        print(
            f"BEFORE the real run: every host that reads the journal must be on this commit. On AffineValidator the weights writer and the links job read it. "
            f"A checkout that does not know the record kind {SEATS_FRONTED!r} refuses the whole journal. AFTER the real run no host can go back to an older commit.",
            file=sys.stderr,
        )
        return 0
    controller, _ = open_controller(args, "front-seats")
    again, check = front_report(controller.state, args.hotkey)
    if check != {key: report[key] for key in check}:
        raise V2Error("nothing was changed: the journal moved between the read and the takeover. Run the command again")
    controller.front_seats([move.seat.reg.key for move in again if move.changed], reason, now())
    replayed = load(Path(args.state_dir) / JOURNAL_FILE)
    report |= {"written": True, "journal_record": controller.state.last_seq, "replay_matches": replayed.queue == controller.state.queue}
    print(json.dumps(report, indent=2))
    print(f"written: journal record {controller.state.last_seq} ({SEATS_FRONTED}). No host can go back to a commit that does not know this record kind.", file=sys.stderr)
    return 0 if report["replay_matches"] else 1


CHAIN_READ_WAIT_S = 6.0  # between two tries for a chain read at a later block; a block takes 12 seconds
CHAIN_READ_TRIES = 10


def two_chain_reads(read: Callable[[], ChainSnapshot]) -> tuple[ChainSnapshot, ChainSnapshot]:
    """Two complete reads of the registrations, the second at a later block than the first."""
    first = second = read()
    for _ in range(CHAIN_READ_TRIES):
        if second.block > first.block:
            return first, second
        time.sleep(CHAIN_READ_WAIT_S)
        second = read()
    if second.block > first.block:
        return first, second
    raise InfraError(f"the chain stayed at block {first.block} for {CHAIN_READ_TRIES * CHAIN_READ_WAIT_S:g} s: there is no second read to compare with")


def _changes(plan: SyncPlan) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int, str]]]:
    """What a sync plan changes, without the clock times of a read: seats that leave, seats that enter, new hotkeys."""
    return list(plan.removed), [reg.key for reg in plan.added], [(*reg.key, reg.hotkey) for reg in plan.rehotkeyed]



def requeue_report(state: State, regs: list[Registration]) -> dict[str, Any]:
    """What ``requeue-seats`` changes in this state. Refused when a round is open or a seat cannot come back."""
    if state.round is not None:
        raise V2Error(f"nothing was changed: round {state.round.round_id} is open (phase {phase(state)}). The command runs only between rounds, in phase IDLE")
    if not regs:
        raise V2Error("nothing was changed: --seats names no registrations")
    seen: set[tuple[int, int]] = set()
    seats = []
    preview = dict(state.queue)
    for reg in regs:
        key = reg.key
        if key in seen:
            raise V2Error(f"nothing was changed: seat {key} is named twice")
        seen.add(key)
        if key not in state.served_regs:
            raise V2Error(f"nothing was changed: seat {key} was not served (it is not a dropped seat that can come back)")
        if key in state.queue:
            raise V2Error(f"nothing was changed: seat {key} is already in the queue")
        dropped = [row for row in state.queue_dropped if row.get("uid") == reg.uid and row.get("registration_block") == key[1]]
        if not dropped:
            raise V2Error(f"nothing was changed: seat {key} has no drop history")
        if any(row.get("hotkey") != reg.hotkey for row in dropped):
            raise V2Error(f"nothing was changed: seat {key} does not match its drop history")
        preview[key] = QueueEntry(reg, front=False, demoted=False)
        seats.append({
            "uid": reg.uid,
            "hotkey": reg.hotkey,
            "registration_block": reg.registration_block,
            "registered_at": reg.registered_at,
            "position_after": None,
        })
    order = waiting(preview)
    after = {seat.reg.key: place for place, seat in enumerate(order)}
    for row in seats:
        row["position_after"] = after[(row["uid"], row["registration_block"])]
    return {
        "seats": seats,
        "seats_to_change": len(seats),
        "queue_length_after": len(preview),
        "order_after": [seat.reg.uid for seat in order],
        "charged": 0,
    }


def cmd_requeue_seats(args: argparse.Namespace) -> int:
    """Put dropped seats back in registration order and clear their requeue ban. All or nothing, and only between rounds."""
    reason = args.reason.strip()
    if not reason:
        raise V2Error("nothing was changed: --reason is empty")
    try:
        payload = json.loads(Path(args.seats).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise V2Error(f"cannot read --seats file {args.seats}: {exc}") from exc
    if not isinstance(payload, list) or not payload or not all(isinstance(row, dict) for row in payload):
        raise V2Error("--seats must be a JSON array of registration objects")
    regs = [Registration.from_dict(row) for row in payload]
    state, _, _ = read_state(args, "requeue-seats")  # the journal copy in the store; this takes over nothing
    report = {"dry_run": args.dry_run, "written": False, "reason": reason} | requeue_report(state, regs)
    if args.dry_run:
        print(json.dumps(report, indent=2))
        print("dry run: nothing was written, to the journal or to the store. The same command without --dryrun writes exactly this.", file=sys.stderr)
        print(
            f"BEFORE the real run: every host that reads the journal must be on this commit. On AffineValidator the weights writer and the links job read it. "
            f"A checkout that does not know the record kind {SEATS_REQUEUED!r} refuses the whole journal. AFTER the real run no host can go back to an older commit.",
            file=sys.stderr,
        )
        return 0
    controller, _ = open_controller(args, "requeue-seats")
    again = requeue_report(controller.state, regs)
    if again != {key: report[key] for key in again}:
        raise V2Error("nothing was changed: the journal moved between the read and the takeover. Run the command again")
    controller.requeue_seats(regs, reason, now())
    replayed = load(Path(args.state_dir) / JOURNAL_FILE)
    report |= {"written": True, "journal_record": controller.state.last_seq, "replay_matches": replayed.queue == controller.state.queue}
    print(json.dumps(report, indent=2))
    print(f"written: journal record {controller.state.last_seq} ({SEATS_REQUEUED}). No host can go back to a commit that does not know this record kind.", file=sys.stderr)
    return 0 if report["replay_matches"] else 1


def cmd_force_sync(args: argparse.Namespace) -> int:
    """Apply once a chain sync that ``run`` refuses. ``run`` itself never forces a sync.

    Two guards stand in for the refusal. The changes must be the same in two
    chain reads at different blocks, so a read that is wrong for one moment
    does not pass. And the operator must give the number of seats that leave,
    as the list without ``--confirm-remove`` showed it.
    """
    controller = None
    if args.confirm_remove is None:
        state, params, stack = read_state(args, "force-sync")
    else:
        controller, stack = open_controller(args, "force-sync")
        state, params = controller.state, controller.params
    if stack.chain is None:
        raise ConfigError("this stack reads no chain, so there is no sync to apply")
    first, second = two_chain_reads(stack.chain)
    plans = [plan_sync(state.queue, state.served_regs, state.served_hotkeys, chain, params.netuid, params.burn_uid, force=True) for chain in (first, second)]
    plan = plans[1]
    if _changes(plans[0]) != _changes(plan):
        counts = " and ".join(f"remove {len(each.removed)}, add {len(each.added)} at block {chain.block}" for each, chain in zip(plans, (first, second)))
        raise InfraError(f"two chain reads give different changes of the queue ({counts}); nothing was changed. Run the command again")
    seats, leave = len(state.queue), len(plan.removed)
    print(f"chain blocks {first.block} and {second.block} ({len(second.registrations)} registrations) give the same changes to the queue of {seats} seats:")
    print(f"  remove {leave} seats, add {len(plan.added)} seats, change the hotkey of {len(plan.rehotkeyed)} seats")
    names = {FRONT: "front", BACK: "back"}
    for key in plan.removed:
        seat = state.queue[key]
        flags = names.get(zone(seat), "normal") + (", held" if seat.held else "")
        print(f"  remove uid {key[0]:>4} registration block {key[1]:>9} {seat.reg.hotkey} ({flags})")
    if seats and leave == seats:
        print(f"WARNING: not one of the {seats} seats is on this chain. A read of another network or subnet looks like this")
    if controller is None:
        print(f"nothing was changed. To apply exactly this, stop run and give the same command with --confirm-remove {leave}")
        return 0
    if args.confirm_remove != leave:
        raise V2Error(f"the chain now removes {leave} seats, not the confirmed {args.confirm_remove}; nothing was changed. Read the list again")
    applied = controller.sync_registrations(second, now(), force=True)
    if _changes(applied) != _changes(plan):
        raise V2Error("the applied changes differ from the listed ones")  # one state and one read: this cannot happen
    print(f"applied at chain block {second.block}: the queue has {len(controller.state.queue)} seats", flush=True)
    print(json.dumps(summary(controller.state, controller.params), indent=2))
    return 0


def cmd_dedup_dryrun(args: argparse.Namespace) -> int:
    """Read explicit local files only. No journal, object store, network, cache or first-seen update."""
    params = load_params(args.params) if args.params else Params()
    report = dryrun([Path(path) for path in args.batch], params, first_seen_unix=args.first_seen,
                    lora_dirs=[Path(path) for path in args.lora or ()])
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return 0


def raise_nofile_limit() -> None:
    """Give the run process room for vLLM sockets and grader worker pipes."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        print("RLIMIT_NOFILE: soft=unlimited, hard=unlimited; no change needed", file=sys.stderr, flush=True)
        return
    wanted = min(hard, 65536) if hard != resource.RLIM_INFINITY else 65536
    try:
        if wanted > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
        current, maximum = resource.getrlimit(resource.RLIMIT_NOFILE)
        print(f"RLIMIT_NOFILE: soft={current}, hard={maximum} (requested soft={wanted}, previous soft={soft})", file=sys.stderr, flush=True)
    except (OSError, ValueError) as exc:
        print(f"RLIMIT_NOFILE: could not raise soft={soft} to {wanted}, hard={hard}: {exc}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sn120_v2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    stack_help = "module:function that builds the parts: sn120_v2.assembly:stack (real) or sn120_v2.sim:stack (CPU)"

    def command(name: str, handler: Callable[[argparse.Namespace], int], stack: bool | None = None) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        sub.add_argument("--state-dir", required=True, help="directory of the journal (and of the local store, if used)")
        if stack is not None:
            sub.add_argument("--stack", required=stack, help=stack_help)
            if name not in ("bootstrap", "set-params"):
                sub.add_argument("--params", help="optional check: refused when it differs from the parameters pinned in the journal")
        return sub

    sim = command("sim", cmd_sim)
    sim.add_argument("--rounds", type=int, default=5)
    sim.add_argument("--miners", type=int, default=4, help="new registrations per round")
    sim.add_argument("--seed", type=int, default=0)
    boot = command("bootstrap", cmd_bootstrap, stack=True)
    boot.add_argument("--params", help="JSON file of parameter overrides; the result is pinned in the journal")
    boot.add_argument("--genesis", required=True, help="genesis.json (a GenesisSpec)")
    boot.add_argument("--genesis-files", required=True, help='JSON with "base_files" and "master_files": {file name: sha256}')
    boot.add_argument("--v1-import", help="v1_import.json (a V1Import)")
    boot.add_argument("--chain", help="chain.json (a ChainSnapshot) to fill the queue")
    run = command("run", cmd_run, stack=True)
    run.add_argument("--rounds", type=int, help="stop after this many rounds (default: run until stopped)")
    run.add_argument("--max-idle", type=int, help="stop after this many polls with nothing to run")
    run.add_argument("--idle-sleep", type=float, default=30.0, help="seconds between polls when nothing is ready")
    command("status", cmd_status, stack=False)
    command("publish", cmd_publish, stack=True)
    refresh = command("refresh-public-queue", cmd_refresh_public_queue, stack=True)
    refresh.add_argument("--loop", action="store_true", help="keep running: check again every --interval seconds (build the stack once)")
    refresh.add_argument("--interval", type=float, default=300, help="seconds between checks with --loop (default 300)")
    command("checkpoint", cmd_checkpoint, stack=True)
    one = command("round", cmd_round, stack=True)
    one.add_argument("--round", help="round id, such as r000001 (default: the last closed round)")
    one.add_argument("--json", action="store_true", help="print the stored JSON record instead of the text")
    dry = commands.add_parser("dedup-dryrun", help="offline duplicate/minimum-signal/null-update analysis; writes nothing")
    dry.set_defaults(handler=cmd_dedup_dryrun)
    dry.add_argument("--batch", action="append", required=True, help="frozen batch JSON; repeat in queue order")
    dry.add_argument("--lora", action="append", help="directory with adapter_model.safetensors and train_report.json, in batch order")
    dry.add_argument("--params", help="optional JSON parameter overrides; defaults to the new production defaults")
    dry.add_argument("--first-seen", type=int, action="append", help="optional UTC first-seen per batch, in batch order; default queue order")
    setp = command("set-params", cmd_set_params, stack=True)
    setp.add_argument("--params", required=True, help="JSON file of parameter overrides on the defaults; the result replaces the pinned set")
    end = command("end-round", cmd_end_round, stack=True)
    end.add_argument("--discard-result", action="store_true", help="end the round also when a box result of it is in the store; that result is never judged")
    which = command("release-seat", cmd_release_seat, stack=True).add_mutually_exclusive_group(required=True)
    which.add_argument("--uid", type=int, action="append", help="release the seat of this UID; give the flag again for more UIDs")
    which.add_argument("--all", action="store_true", help="release every seat that is held or has a counted failure")
    front = command("front-seats", cmd_front_seats, stack=True)
    front.add_argument("--hotkey", action="append", required=True, help="the hotkey (SS58 address) of a waiting seat; give the flag again for more hotkeys")
    front.add_argument("--reason", required=True, help="why these seats go to the front; the journal record keeps this text")
    front.add_argument("--dryrun", "--dry-run", dest="dry_run", action="store_true", help="print what would change; write nothing")
    requeue = command("requeue-seats", cmd_requeue_seats, stack=True)
    requeue.add_argument("--seats", required=True, help="JSON file: an array of registration objects (uid, hotkey, registration_block, registered_at)")
    requeue.add_argument("--reason", required=True, help="why these seats come back; the journal record keeps this text")
    requeue.add_argument("--dryrun", "--dry-run", dest="dry_run", action="store_true", help="print what would change; write nothing")
    back = command("revert-head", cmd_revert_head, stack=True)
    back.add_argument("--to", required=True, help="version id of a folded ancestor head (64 hex, or a unique prefix of at least 12)")
    back.add_argument("--reason", required=True, help="why the head goes back; the journal record and the head chain keep this text")
    back.add_argument("--dry-run", "--dryrun", dest="dry_run", action="store_true", help="print what would change; write nothing")
    rearm = command("rearm-confirmation", cmd_rearm_confirmation, stack=True)
    rearm.add_argument("--round", required=True, help="the closed round whose confirmation of a deferred crown was a no_decision")
    rearm.add_argument("--reason", required=True, help="why the crown is re-armed; the journal record keeps this text")
    rearm.add_argument("--dry-run", "--dryrun", dest="dry_run", action="store_true", help="print whether it would be accepted; write nothing")
    retag = command("retag-irt", cmd_retag_irt, stack=True)
    retag.add_argument("--to", required=True, help="known head version id (64 hex, or a unique prefix of at least 12)")
    retag.add_argument("--dry-run", "--dryrun", dest="dry_run", action="store_true", help="print current and target IRT tags and the would-be snapshot id; write nothing")
    force = command("force-sync", cmd_force_sync, stack=True)
    force.add_argument("--confirm-remove", type=int, metavar="N", help="apply the changes, when exactly N seats leave; without it the changes are only shown")
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except V2Error as exc:
        print(f"refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
