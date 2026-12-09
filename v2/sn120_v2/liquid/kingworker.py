"""Coordinator-assigned whole-GPU king sampling, using production inference."""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path

from ..errors import InfraError
from ..gpu.plan import code_digest, install_digest
from ..gpu.solo import SoloSettings
from ..replicate import BaseOnly, local_params
from ..store import LocalStore
from ..types import Entry, FrozenBatch, Registration, RoundTicket
from .. import layout
from ..envs.math_pool import pool_for_draw
from .pooled import PoolIdentity, sampling_params_digest
from .runner import (LiquidSoloRunner, PodKingPool, contract_for, draw_for_job,
                     fetch_head, liquid_parts, training_gpus)
from .schema import Job


def king_ticket(job: Job):
    """Use production's draw seed and null sampling, without training a miner."""
    contract = contract_for(job)
    params = local_params(contract.params, install_digest(), code_digest(), 1, round_clock=False)[0]
    draw = draw_for_job(job, params)
    positions = {task: index for index, task in enumerate(job.task_schedule)}
    if (len(positions) != len(job.task_schedule) or set(positions) != set(draw.task_ids)
            or not set(job.king_task_ids) <= set(positions)):
        raise InfraError("dedicated king assignment is absent from the immutable draw")
    selected = tuple(task for task in job.task_schedule if task in set(job.king_task_ids))
    draw = dataclasses.replace(draw, task_ids=selected,
                               weights=tuple(draw.weights[positions[task]] for task in selected))
    # The one execution-only sampling override: each assigned task contributes
    # the complete network king sample count. Prompts, round_seed and decoding
    # parameters remain production's; each (task, sample) has its usual seed.
    params = dataclasses.replace(params, n_tasks=len(selected), n_gpus=1,
                                 null_samples_per_task=job.king_samples_per_task,
                                 min_kl_seq=0.0, min_kl_tok=0.0, max_kl_tok=0.0)
    empty = Entry(0, Registration(job.uid, job.hotkey, job.registration_block),
                  FrozenBatch(job.hotkey, job.batch_sha256, "", "", 0, 0, {}, ()))
    ticket = RoundTicket("liquid-king", job.runner_id, job.pod_id, contract.head, params,
                         draw, (empty,), int(time.time()), int(time.time()) + params.lease_timeout_s)
    return contract, draw, ticket


def run_king_job(job: Job, work: Path, exchange, *, built=None):
    """Serve the confirmed head once and sample only the assigned prefix.

    The production SoloWorker continuously streams null claims through the
    liquid pool hook. No trainee exists and no miner result or seat settlement
    is produced. The caller's authenticated exchange publishes measured rows.
    """
    if job.execution_role != "king":
        raise InfraError("dedicated king execution needs its assigned role")
    contract, draw, ticket = king_ticket(job)
    deadline = int(ticket.issued_at + job.king_execution_lease_s)
    ticket = dataclasses.replace(ticket, expires_at=deadline)
    fetch_head(job, work)
    identity = PoolIdentity(contract.head.version_id, sampling_params_digest(contract.params),
                            job.vllm_version, install_digest(), contract.head.base_hash)
    pool = PodKingPool(job, work, identity, exchange=exchange)
    if built is None:
        resident = BaseOnly(LocalStore(work / "store"), work)
        resident.merged = False
        resident.tree(layout.public_base_prefix(contract.head.base_hash), contract.head.base_hash)
        built = liquid_parts(work, vgpu=job.vgpu, pool=pool_for_draw(draw.task_ids),
                             train_devices=training_gpus(job), job=job, job_draw=draw)
        built = dataclasses.replace(built, resident=resident)
    built.evaluator._liquid_pool_store = pool
    runner = LiquidSoloRunner(built.trainer, built.evaluator, lambda: 0, install_digest(),
                              settings=SoloSettings(prewarm=False, steal_block_tasks=1))
    runner._liquid_job, runner._liquid_bank, runner._liquid_pool = job, None, pool
    try:
        runner.run(ticket)
    finally:
        runner._close_resources()
        cleanup = getattr(built.evaluator, "cleanup_merged", None)
        if cleanup is not None:
            cleanup(ticket.round_id)
    pool.refresh()
    return None
