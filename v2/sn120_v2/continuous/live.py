"""Read-only production inputs and local production-code training/serving.

No production journal, mirror, weights writer or chain identity is constructed.
The public full queue and verified miner objects are the only intake source.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

from .. import layout
from ..admission import check_batch, frozen_batch, pool_grader, LazyPool
from ..canonical import sha256_hex
from ..dedup import normalized_rollouts
from ..envs.math_grader import GradePool
from ..envs.math_pool import load_pool
from ..errors import ConfigError
from ..gpu.evaluator import VllmEvaluator
from ..gpu.kl import KLRunner
from ..gpu.plan import BoxConfig
from ..gpu.trainer import LoraTrainer
from ..headlog import apply_lora, fold_head, lora_ref
from ..irt import verify_snapshot
from ..params import Params
from ..recite import PoolIndex, measure_batch, measure_rows
from ..sampling import train_seed
from ..store import get_record
from ..types import Entry, EntryResult, HeadManifest, SCORED, NULL_MODEL, Draw, RoundTicket
from .bundle import BUNDLE_FORMAT, check_bundle, data_prompts, excluded_task_ids, is_bundle, recipe_prompts, recite_rows
from .config import ContinuousConfig
from .controller import TaskSource
from .engine import Batch
from .isolation import ReadOnlyStore


class LocalOutputStore:
    """Public model reads are read-only; local artifacts are read/write."""
    def __init__(self, production, local):
        self.production, self.local = ReadOnlyStore(production), local

    def _store(self, key):
        return self.local if key.startswith("local/") else self.production

    def get(self, key): return self._store(key).get(key)
    def get_file(self, key, path): return self._store(key).get_file(key, path)
    def exists(self, key): return self._store(key).exists(key)
    def size(self, key): return self._store(key).size(key)
    def sha256(self, key): return self._store(key).sha256(key)
    def list(self, prefix): return self._store(prefix).list(prefix)
    def _output(self, key):
        if not key.startswith("local/"):
            raise ConfigError("continuous artifact writes must be below local/")
        return key

    def put(self, key, data): return self.local.put(self._output(key), data)
    def put_file(self, key, path): return self.local.put_file(self._output(key), path)
    def copy(self, source, target): return self.local.copy(self._output(source), self._output(target))
    def delete(self, key): return self.local.delete(self._output(key))


class LiveInputs:
    """Public queue source; no production journal is read or constructed."""
    def __init__(self, prod_store, local_store, work_dir: Path):
        self.store, self.local_store, self.work_dir = ReadOnlyStore(prod_store), local_store, work_dir
        self.served, self.by_hotkey, self.served_rollouts = set(), {}, set()
        self.intake_rejects = {}
        self.regs = {}  # batch_id -> Registration (FrozenBatch carries no registration)
        self.checked = {}  # batch_sha256 -> Batch or None (rejected); avoids re-grading on every refresh
        self.cont = ContinuousConfig()  # replaced by the run's config (miner_code_enabled, bundle_max_bytes)

    def load(self, snapshot_key=layout.MINING_JSON, irt_snapshot_id=None):
        self.snapshot = json.loads(self.store.get(snapshot_key))
        if self.snapshot.get("schema") != "sn120-v2-public-1":
            raise ConfigError("the live public snapshot is not a v2 snapshot")
        self.head_manifest = get_record(self.store, layout.CURRENT, HeadManifest)
        self.head = self.head_manifest.head
        if self.head.version_id != self.snapshot["head"]["head"]["version_id"]:
            raise ConfigError("public head and queue snapshot changed during the read")
        self.params = Params.from_dict(self.snapshot["params"])
        if self.params.params_hash != self.snapshot["params_hash"]:
            raise ConfigError("live params hash differs from public params")
        # The published task table is used when it is stored; ``irt_snapshot_id`` is only a fallback.
        self.irt_snapshot_id = self.snapshot["irt_snapshot_id"]
        if irt_snapshot_id and not self.store.exists(layout.irt_snapshot(self.irt_snapshot_id)):
            self.irt_snapshot_id = irt_snapshot_id
        irt = json.loads(self.store.get(layout.irt_snapshot(self.irt_snapshot_id)))
        verify_snapshot(irt)
        self.pool = self._catalog()
        anchors = tuple(self.snapshot["round"].get("anchors", {}).get("ids", ())) if self.snapshot.get("round") else ()
        tasks = {task_id: self.pool.task(task_id) for task_id in set(irt["tasks"]) | set(anchors)}
        self.task_source = TaskSource(irt, tasks, anchors)
        self.pool_index = PoolIndex((task_id, tasks[task_id].problem, tasks[task_id].answer) for task_id in irt["tasks"])
        self.grades = LazyPool(lambda: GradePool(workers=4, timeout_s=20.0))
        from ..assembly import HeadTokens
        self.tokens = HeadTokens(self.store, self.work_dir / "tokenizer", self.head_manifest)
        self.grader = pool_grader(self.pool, self.grades, chunk=4)
        return self

    def _catalog(self):
        """The rotating task catalog (base + archive + public reserve + retired archive), mirrored read-only into local work."""
        from ..envs.reserve import load_reserve
        manifest = self.store.get(layout.RESERVE_MANIFEST)
        root = self.work_dir / "public-pool" / sha256_hex(manifest) / "reserve"
        (root / "shards").mkdir(parents=True, exist_ok=True)
        (root / "MANIFEST.jsonl").write_bytes(manifest)
        (root / "withdrawn.jsonl").write_bytes(self.store.get(layout.RESERVE_WITHDRAWN))
        for line in manifest.splitlines()[:-1]:
            row = json.loads(line)
            path = root / "shards" / row["shard"]
            if not path.is_file() or sha256_hex(path.read_bytes()) != row["sha256"]:
                path.write_bytes(self.store.get(layout.reserve_shard(row["shard"], row["sha256"])))
        (root / "retired.json").write_bytes(self.store.get(layout.RETIRED_POOL))
        (root / "retired_tasks.json").write_bytes(self.store.get(layout.RETIRED_TASKS))
        _, catalog = load_reserve(root, with_catalog=True, allow_retired=True)
        return catalog

    def refresh(self, snapshot_key=layout.MINING_JSON):
        """Re-read only the public queue. Params and head stay pinned to the start of this run."""
        snapshot = json.loads(self.store.get(snapshot_key))
        if snapshot.get("schema") != "sn120-v2-public-1":
            raise ConfigError("the live public snapshot is not a v2 snapshot")
        self.snapshot = dict(self.snapshot, queue=snapshot["queue"])
        return (batch for _, _, batch in self.iter_pending())

    def pending_batches(self):
        return list(self.iter_pending())

    def iter_pending(self):
        """Yield each admitted batch as soon as it is checked (a check can take minutes)."""
        files = {row["hotkey"]: row for row in self.snapshot["queue"]["files"]["verdicts"]}
        hotkeys = set()
        from ..types import Registration
        for line_row in sorted(self.snapshot["queue"]["line"], key=lambda row: row["position"]):
            position = line_row["position"]
            verdict = files.get(line_row["hotkey"], {})
            # A training-code bundle is not an affine JSON file, so the public verdict says file_valid=false;
            # with miner code enabled such a file is fetched and recognised by its content below.
            if line_row["hotkey"] in hotkeys or line_row.get("held") or not verdict.get("batch_sha256"):
                continue
            if not verdict.get("file_valid") and not self.cont.miner_code_enabled:
                continue
            row = dict(line_row, batch_sha256=verdict["batch_sha256"])
            hotkeys.add(row["hotkey"])
            if row["batch_sha256"] in self.served:
                continue
            if row["batch_sha256"] in self.checked:
                cached = self.checked[row["batch_sha256"]]
                if cached is not None and cached.batch_id not in self.served:
                    yield position, None, cached
                continue
            self.checked[row["batch_sha256"]] = None
            raw = self.store.get(layout.miner_object(row["hotkey"]))
            if sha256_hex(raw) != row["batch_sha256"]:
                continue
            if self.cont.miner_code_enabled and is_bundle(raw):
                batch = self._intake_bundle(raw, row, position)
                if batch is not None:
                    yield position, raw, batch
                continue
            if not verdict.get("file_valid"):
                continue
            try:
                checked = check_batch(raw, row["hotkey"], self.params, tokens=self.tokens, grader=self.grader)
            except Exception as exc:
                self.intake_rejects[type(exc).__name__] = self.intake_rejects.get(type(exc).__name__, 0) + 1
                continue
            key = f"local/frozen/{checked.sha256}.json"
            if not self.local_store.exists(key):
                self.local_store.put(key, raw)
            reg = Registration(row["uid"], row["hotkey"], row["registration_block"])
            frozen = frozen_batch(checked, reg, key, self.params)
            self.regs[checked.sha256] = reg
            batch = Batch(checked.sha256, row["hotkey"], row["uid"], position, "", batch_sha256=checked.sha256, frozen=frozen,
                          excluded_tasks=self.exclusions(raw))
            normalized = normalized_rollouts(raw)
            if normalized is not None and normalized in self.served_rollouts:
                self.served.add(batch.batch_id)
                continue
            self.checked[row["batch_sha256"]] = batch
            self.by_hotkey[batch.hotkey] = batch
            yield position, raw, batch

    def exclusions(self, raw, bundle=None):
        """Pool task ids of a batch's own training prompts (recipe: as production; code: the bundle's data files)."""
        try:
            prompts = (data_prompts(raw, bundle, self.cont.bundle_max_bytes) if bundle is not None else recipe_prompts(raw))
            return excluded_task_ids(prompts, getattr(self, "pool", None))
        except Exception:  # exclusion is best-effort; a bad prompt never blocks intake
            return frozenset()

    def _bundle_batch(self, raw, hotkey, uid, position, key, registration_block=0):
        from ..types import FrozenBatch, Registration
        bundle = check_bundle(raw, hotkey, self.cont.bundle_max_bytes)
        excluded = self.exclusions(raw, bundle)
        frozen = FrozenBatch(hotkey, bundle.sha256, key, BUNDLE_FORMAT, len(excluded), 0)
        self.regs[bundle.sha256] = Registration(uid, hotkey, registration_block)
        return Batch(bundle.sha256, hotkey, uid, position, "", batch_sha256=bundle.sha256, frozen=frozen, excluded_tasks=excluded)

    def _intake_bundle(self, raw, row, position):
        """``affine-train-v1``: checked without running anything; trained later by the miner's code in the sandbox."""
        key = f"local/frozen/{row['batch_sha256']}.tar"
        try:
            batch = self._bundle_batch(raw, row["hotkey"], row["uid"], position, key, row["registration_block"])
        except Exception as exc:
            self.intake_rejects[type(exc).__name__] = self.intake_rejects.get(type(exc).__name__, 0) + 1
            return None
        if not self.local_store.exists(key):
            self.local_store.put(key, raw)
        self.checked[row["batch_sha256"]] = batch
        self.by_hotkey[batch.hotkey] = batch
        return batch

    def restore(self, journal):
        """Restore completed intake identities; serving itself needs a fresh run."""
        for record in journal:
            # Only concluded batches count as served; a seat still training or serving at a restart is retried.
            if record.kind == "seat_gated_out" or (record.kind == "seat_removed" and "batch_id" in record.data
                                                   and record.data.get("reason") != "infra"):
                self.served.add(record.data["batch_id"])
                uri = f"local/frozen/{record.data['batch_id']}.json"
                if self.local_store.exists(uri):
                    normalized = normalized_rollouts(self.local_store.get(uri))
                    if normalized is not None:
                        self.served_rollouts.add(normalized)
            elif record.kind == "king_reset":
                self.served.update(seat["batch_id"] for seat in record.data.get("seats", ()) if "batch_id" in seat)
            if record.kind == "crown_continuous":
                batch_id = record.data["batch_id"]
                self.served.add(batch_id)
                uri = f"local/frozen/{batch_id}.json"
                tar = f"local/frozen/{batch_id}.tar"
                if not self.local_store.exists(uri) and self.local_store.exists(tar):
                    self.by_hotkey[record.data["hotkey"]] = dataclasses.replace(
                        self._bundle_batch(self.local_store.get(tar), record.data["hotkey"], record.data["uid"],
                                           record.data["queue_pos"], tar),
                        lora_hash=record.data["lora_hash"])
                elif self.local_store.exists(uri):
                    raw = self.local_store.get(uri)
                    checked = check_batch(raw, record.data["hotkey"], self.params, tokens=self.tokens, grader=self.grader)
                    from ..types import Registration
                    reg = Registration(record.data["uid"], record.data["hotkey"], 0)
                    frozen = frozen_batch(checked, reg, uri, self.params)
                    self.by_hotkey[record.data["hotkey"]] = Batch(
                        batch_id, record.data["hotkey"], record.data["uid"],
                        record.data["queue_pos"], record.data["lora_hash"],
                        batch_sha256=batch_id, frozen=frozen, excluded_tasks=self.exclusions(raw),
                    )

    def mark_served(self, batch_id):
        batch = next((b for b in self.by_hotkey.values() if b.batch_id == batch_id), None)
        self.served.add(batch_id)
        if batch is not None and batch.frozen.format != BUNDLE_FORMAT:
            normalized = normalized_rollouts(self.local_store.get(batch.frozen.uri))
            if normalized is not None:
                self.served_rollouts.add(normalized)


class ProductionBackend:
    """Reuse unmodified production trainer, merge, evaluator and KL seams."""
    def __init__(self, inputs: LiveInputs, config: BoxConfig, stream_seed="continuous-local", cont_config: ContinuousConfig | None = None):
        self.inputs, self.config = inputs, config
        self.cont = cont_config or ContinuousConfig()
        self.journal_append = None  # set by the Controller: train_phase records of the one-hour rule
        self.local_store, self.params, self.head = inputs.local_store, inputs.params, inputs.head
        self.last_folded_head = self.head
        self.fold_error = None
        self.store = LocalOutputStore(inputs.store, self.local_store)
        from ..gpu.folder import LoraFolder
        self.folder = LoraFolder(self.store, config)
        self.evaluator = VllmEvaluator(self.store, config, inputs.pool, inputs.grader)
        self.kl_runner = KLRunner(config, self.evaluator.resident)
        # Public head files are read through the read-only production view; every write lands below local/.
        # One-hour rule: the recipe trainer (production code) and miner training code run under the same sandbox and clock.
        from .sandbox import verify_pins
        from .train1h import MinerCodeTrainer, SandboxedRecipeTrainer, TimedTrainer
        self.timed = TimedTrainer(self.cont, Path(config.work_dir), emit=self._journal_phase,
                                  pins=lambda gpu: verify_pins(self.cont, self.params, gpu=gpu, image_digest=config.image_digest))
        self.trainer = SandboxedRecipeTrainer(self.store, config, self._read_groups, self.timed)
        self.code_trainer = MinerCodeTrainer(self.store, config, self.cont, self.timed)
        self.models, self.by_gpu = {}, {}
        self.king_model, self.stream_seed = "null", stream_seed
        self._king_codes = []
        self._king_ticket_cache = None
        self._counter = 0
        self.gpus = []
        self.head_history = {self.head.version_id: self.head}

    def mark_served(self, batch_id):
        self.inputs.mark_served(batch_id)

    def _journal_phase(self, kind, data):
        append = getattr(self, "journal_append", None)
        if append is not None:
            append(kind, data)

    def _seed_lora_cache(self, artifact):
        """The folder reads a LoRA by its public key; a locally trained LoRA is put in the verified cache instead."""
        try:
            cache = Path(self.config.work_dir) / "cache" / artifact.lora_hash
            if cache.is_dir():
                return
            part = cache.with_name(cache.name + ".part")
            for name in artifact.files:
                self.local_store.get_file(f"{artifact.prefix}/{name}", part / name)
            part.rename(cache)
        except Exception:  # the fold then fails closed and the run keeps the last folded head
            pass

    def mark_started(self, batch_id):
        # A batch is served once: gated-out or failed batches are not retried on every queue refresh.
        self.inputs.mark_served(batch_id)

    def restore_journal(self, journal):
        self.inputs.restore(journal)

    def _ticket(self, batch, artifact, head):
        self._counter += 1
        task_ids = tuple(self.inputs.task_source.tasks)
        draw = Draw("continuous", self.stream_seed, task_ids, (1.0,) * len(task_ids))
        entry = Entry(batch.queue_pos, self._reg(batch), batch.frozen)
        ticket = RoundTicket(f"cont-{self._counter}", f"cont-{self._counter}", "continuous-local", head,
                             self.params, draw, (entry,), int(time.time()), int(time.time()) + 10**9)
        return ticket

    def train(self, batch, gpu, head_version, state_dir):
        # If a local fold failed, intake continues on the last folded head.
        head_version = self.head.version_id
        if self.head.loras:
            raise ConfigError("continuous training requires a folded head")
        from ..types import TrainRequest
        seed = train_seed(self.stream_seed, batch.batch_sha256, self.params.train_seed_scope)
        request = TrainRequest(f"cont-{batch.batch_id[:12]}", self.head, Entry(batch.queue_pos, self._reg(batch), batch.frozen),
                               self.params, seed, (gpu,), f"local/loras/{batch.batch_id}")
        from ..types import LoRAArtifact
        saved = f"local/artifacts/{batch.batch_id}-{self.head.version_id[:16]}-{seed}.json"
        artifact = None
        store = getattr(self, "local_store", None)
        if hasattr(store, "exists") and store.exists(saved):
            # A restart re-serves a LoRA this box already trained with the same head and seed (same bytes).
            artifact = LoRAArtifact.from_json(store.get(saved))
            if not all(store.exists(f"{artifact.prefix}/{name}") for name in artifact.files):
                artifact = None
        if artifact is None:
            if getattr(batch.frozen, "format", None) == BUNDLE_FORMAT:
                raw = store.get(batch.frozen.uri)
                if sha256_hex(raw) != batch.batch_sha256:
                    raise ConfigError("the frozen training bundle does not hash to its batch sha256")
                self._timed_root(state_dir)
                artifact = self.code_trainer.train(request, raw)
            else:
                self._timed_root(state_dir)
                artifact = self.trainer.train(request)
            if hasattr(store, "put"):
                store.put(saved, artifact.to_json())
        return dataclasses.replace(batch, lora_hash=artifact.lora_hash, trained_artifact=artifact), artifact

    def _timed_root(self, state_dir):
        timed = getattr(self, "timed", None)
        if timed is not None and state_dir is not None:
            timed.root = Path(state_dir)  # seats, train logs and train reports live in the run's state dir
            timed.forbidden = (str(Path(state_dir).resolve()),)

    def _reg(self, batch):
        from ..types import Registration
        known = getattr(getattr(self, "inputs", None), "regs", None) or {}
        return known.get(batch.batch_id) or getattr(batch.frozen, "reg", None) or Registration(batch.uid, batch.hotkey, 0)

    def _read_groups(self, raw, hotkey, params):
        # As production (assembly._read_groups): v4 batches train by stages, older formats by groups.
        batch = check_batch(raw, hotkey, params, tokens=self.inputs.tokens, grader=self.inputs.grader)
        return batch.frozen_stages() if batch.format == "affine-batch-v4" else batch.groups

    def prepare_crown(self, model):
        record = self.models[model]
        batch = self.inputs.by_hotkey[record["ticket"].entries[0].reg.hotkey]
        result = self.gate_check(batch, record["gpu"], record["artifact"], None)
        if result["kl"] is not None:
            record["kl"] = result["kl"]
        return result

    def _measure_kl(self, ticket, entry, null_outcomes, tested):
        """KL is exclusive: stop all local inference before using every card."""
        exclusive = getattr(self, "exclusive", None)
        if exclusive is not None:
            with exclusive():
                return self._measure_kl_now(ticket, entry, null_outcomes, tested)
        return self._measure_kl_now(ticket, entry, null_outcomes, tested)

    def _measure_kl_now(self, ticket, entry, null_outcomes, tested):
        servers = [(gpu, self.by_gpu[gpu]) for gpu in sorted(self.by_gpu)]
        for gpu, _ in servers:
            self.evaluator.close_one(gpu)
        self.by_gpu.clear()
        params = dataclasses.replace(ticket.params, n_gpus=len(self.gpus))
        ticket = dataclasses.replace(ticket, params=params)
        try:
            return self.kl_runner.measure(ticket, [entry], (null_outcomes,), {entry.queue_pos: tested})
        finally:
            for gpu, model in servers:
                self.serve_initial(gpu, model, self.config.work_dir)

    def _king_ticket(self):
        self._counter += 1
        if not self.models:
            raise ConfigError("KL needs an evaluated candidate ticket")
        first = next(iter(self.models.values()))["ticket"]
        return dataclasses.replace(first, round_id=f"cont-kl-{self._counter}",
                                   lease_id=f"cont-kl-{self._counter}", head=self.head)

    def promote(self, seat):
        """Record lineage; stacked heads require a fold before further training/KL."""
        record = self.models[seat.batch.batch_id]
        artifact, entry = record["artifact"], record["ticket"].entries[0]
        self.head = apply_lora(self.head, artifact, lora_ref(
            f"continuous-{seat.generation}", entry, artifact), int(time.time()))
        stacked = self.head
        self.head_history[stacked.version_id] = stacked
        self._seed_lora_cache(artifact)
        try:
            fold = self.folder.fold(stacked, self.params, f"local/folds/{stacked.version_id}", record["tested"])
            self.head = fold_head(stacked, fold, int(time.time()))
            self.last_folded_head = self.head
            self.head_history[self.head.version_id] = self.head
        except Exception as exc:
            # Test-only fallback: keep intake moving on the last folded head.
            self.head = self.last_folded_head
            self.fold_error = type(exc).__name__
        self.king_model = seat.batch.batch_id
        self._audit_exclusions(seat.batch)
        return stacked.version_id

    def _audit_exclusions(self, batch):
        """The crowned king's own-prompt task set is kept for audit only; it never changes the king's draws."""
        try:
            self.local_store.put(f"local/audit/king-excluded/{batch.batch_id}.json",
                                 json.dumps({"batch_id": batch.batch_id, "task_ids": sorted(batch.excluded_tasks)}).encode())
        except Exception:
            pass

    def reset_generation(self):
        for record in self.models.values():
            record["outcomes"].clear()
            record["king_outcomes"].clear()
            record["kl"] = None
        self._king_codes.clear()
        self._king_ticket_cache = None

    def gate_check(self, batch, gpu, artifact, merged):
        record = self.models[batch.batch_id]
        ticket, tested = record["ticket"], record["tested"]
        raw = self.local_store.get(batch.frozen.uri)
        if getattr(batch.frozen, "format", None) == BUNDLE_FORMAT:
            bundle = check_bundle(raw, batch.hotkey, self.cont.bundle_max_bytes)
            report = measure_rows(recite_rows(raw, bundle, self.cont.bundle_max_bytes), self.inputs.pool_index)
        else:
            report = measure_batch(raw, self.inputs.pool_index)
        if self.params.recite_max_share > 0 and report.share > self.params.recite_max_share:
            return {"ok": False, "reasons": ["recitation_share"], "recite_share": report.share}
        result = {"ok": True, "reasons": [], "recite_share": report.share, "kl": None}
        if self.params.kl_floor_on:
            record = self.models[batch.batch_id]
            if record["outcomes"] and record["king_outcomes"]:
                entry = EntryResult(batch.queue_pos, SCORED, lora=artifact, outcomes=("".join(record["outcomes"]),))
                measured = self._measure_kl(ticket, entry, "".join(record["king_outcomes"]), tested)
                result["kl"] = measured["entries"][batch.queue_pos]
                if "error" in result["kl"]:
                    result.update(ok=False, reasons=["kl_measurement"])
        return result

    def merge_and_serve(self, batch, gpu, artifact, head_version, state_dir):
        if head_version != self.head.version_id:
            raise ConfigError("merged serving requires the pinned continuous head")
        tested = self.evaluator.build_merged(f"cont-{batch.batch_id[:12]}", self.head, artifact, self.params, gpu)
        ticket = self._ticket(batch, artifact, self.head)
        # The served alias is the LoRA hash: score() addresses a candidate by artifact.lora_hash, as production does.
        self.evaluator._serve_one(self.head, self.params, 1, gpu, model=artifact.lora_hash, base_dir=tested.path)
        self.models[batch.batch_id] = {"tested": tested, "artifact": artifact, "ticket": ticket,
                                      "outcomes": [], "king_outcomes": [], "gpu": gpu}
        self.by_gpu[gpu] = batch.batch_id
        return {"base_hash": tested.base_hash, "kernel": tested.kernel}

    def serve_initial(self, gpu, model, work_dir):
        if model == "null":
            self.evaluator._serve_one(self.head, self.params, 1, gpu)
        else:
            record = self.models[model]
            self.evaluator._serve_one(record["ticket"].head, self.params, 1, gpu, model=record["artifact"].lora_hash, base_dir=record["tested"].path)
        self.by_gpu[gpu] = model

    def outcome_gate(self, model, codes, king_codes):
        record = self.models[model]
        record["outcomes"] = list(codes)
        record["king_outcomes"] = [first for first, second in king_codes]
        if not self.params.kl_floor_on or len(codes) < self.params.kl_rollouts or record.get("kl"):
            return record.get("kl")
        return None

    def score(self, gpu, task, seed, sample, params, draw, model=None):
        from ..types import EvalRequest
        if model is not None and self.by_gpu.get(gpu) != model:
            return {"code": "E", "pass": 0, "stale": True}  # the GPU was reassigned while this request waited
        model = self.by_gpu[gpu]
        ticket = self.models[model]["ticket"] if model != "null" else self._king_ticket()
        if model == "null":
            # Both copies must share one capture round and preserve sample identity.
            if self._king_ticket_cache is None:
                self._king_ticket_cache = self._king_ticket()
            ticket = self._king_ticket_cache
        artifact = () if model == "null" else (self.models[model]["artifact"],)
        # This request is local evidence, not a sealed production round result.
        request = EvalRequest(ticket.round_id, ticket.head, artifact, (task.task_id,), f"{self.stream_seed}#{task.task_id}#{draw}", 0, params)
        key = NULL_MODEL if model == "null" else artifact[0].lora_hash
        reply = self.evaluator._rollout(request, self.evaluator._solo_urls[gpu], (key, sample, 0), [])
        if reply is None:
            return {"code": "E", "pass": 0}
        code = self.evaluator._grade((task.task_id,), [(key, sample, 0)], [reply], request)[key, sample, 0]
        if model == "null":
            self._king_codes.append(code)
        else:
            self.models[model]["outcomes"].append(code)
        return {"code": code, "pass": int(code == "P")}

    def _ticket_for_king(self):
        return self._king_ticket()

    def release(self, gpu):
        self.evaluator.close_one(gpu)
        self.by_gpu.pop(gpu, None)

    def reload(self, gpu, model):
        self.serve_initial(gpu, model, self.config.work_dir)

    def close(self):
        self.trainer.close()
        self.evaluator.close()
        self.inputs.grades.close()
