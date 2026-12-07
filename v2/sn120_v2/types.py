"""Shared data types. Everything that crosses a seam is defined here.

Each type is an immutable ``Record``: it has a strict JSON round trip and a
stable digest. Types that carry a hash check it when they are built, so an
object that exists is already consistent with its own hash.

Times are whole seconds since the Unix epoch, in UTC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

from .canonical import Record, digest, is_sha256, manifest_digest, sha256_hex, to_jsonable
from .errors import ContractError, VerifyError
from .params import Params

# One rollout outcome is one character. A model's outcomes on a list of tasks
# are one string, in task order.
PASS = "P"  # resolved and correct
FAIL = "F"  # resolved and wrong
CAP = "C"  # hit the token cap with no end of sequence: unresolved, counts as not passed
ERROR = "E"  # our infrastructure failed (timeout, crash): not passed, stays in the denominator
NOT_RUN = "-"  # not scored, because the entry was dropped at an earlier look
OUTCOME_CODES = frozenset((PASS, FAIL, CAP, ERROR, NOT_RUN))

NULL_MODEL = "null"  # key of the null entry: the head M served with no adapter

# Status of one entry in a box result.
SCORED = "scored"
NO_DECISION = "no_decision"  # infrastructure failed: not charged, back to the front of the queue
SKIP = "skip"  # the frozen batch failed a check: not charged, keeps its place
NOT_TRAINED = "not_trained"  # the round's training time ended first: not charged, front of the queue, no failure counted
NOT_SCORED = "not_scored"  # the round's time limit came before the first look: not charged, front of the queue, no failure counted
# Start of the reason of the one box failure that is counted for a seat. The controller reads it in the box result.
# Boxes no longer write it (a batch that had the whole training time and did not finish is TIMED_OUT); journals from
# before keep it, and ``EntryResult.counted_for_seat`` still reads it, so their replay is unchanged.
OUT_OF_TIME = "this batch had the whole training time of the round"
# The batch had the whole training time from the lease in its first try and was still training when that time ended:
# the miner's fault. Charged, cannot win, not paid. Both an entry status and a decision status.
TIMED_OUT = "timed_out"
# Status of one entry in a round decision (NO_DECISION, SKIP, NOT_TRAINED, NOT_SCORED and TIMED_OUT also apply).
WINNER = "winner"
LOST = "lost"
DUPLICATE = "duplicate"  # a copy of an earlier entry or past king: charged, cannot win
NULL_UPDATE = "null_update"  # stored scaled update is too small: charged, cannot win


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)


def check_outcomes(outcomes: tuple[str, ...], n_tasks: int, what: str) -> None:
    """Every outcome string must cover every task with a known code."""
    for text in outcomes:
        _need(len(text) == n_tasks, f"{what}: outcome string has {len(text)} codes for {n_tasks} tasks")
        _need(OUTCOME_CODES.issuperset(text), f"{what}: unknown outcome code")


@dataclass(frozen=True)
class Registration(Record):
    """One paid chain registration. It buys exactly one seat in one round, win or lose."""

    uid: int
    hotkey: str
    registration_block: int
    registered_at: int = 0  # time of the registration block; 0 = unknown
    coldkey: str = ""  # optional owner key, for the one-entry-per-miner rule

    def __post_init__(self) -> None:
        _need(self.uid >= 0 and self.registration_block >= 0 and bool(self.hotkey), "bad registration")

    @property
    def key(self) -> tuple[int, int]:
        """(uid, registration_block): the identity of a seat."""
        return (self.uid, self.registration_block)


@dataclass(frozen=True)
class ChainSnapshot(Record):
    """A complete read of the subnet's registrations at one block. UID 0 is included here."""

    netuid: int
    block: int
    taken_at: int
    registrations: tuple[Registration, ...]

    def hotkeys(self) -> dict[int, str]:
        return {reg.uid: reg.hotkey for reg in self.registrations}


@dataclass(frozen=True)
class Verdict(Record):
    """The live check of a miner's stored file. Public: it never holds batch content or train values."""

    hotkey: str
    valid: bool
    reason: str = ""
    format: str = ""
    n_prompts: int = 0
    n_rollouts: int = 0
    batch_sha256: str = ""
    checked_at: int = 0
    rule: str = ""  # stable code of the rule that failed; empty for a valid file


@dataclass(frozen=True)
class FrozenBatch(Record):
    """A miner's file as copied and checked at round open. What is frozen is what is trained."""

    hotkey: str
    batch_sha256: str  # sha256 of the exact stored bytes
    uri: str  # private location of the frozen copy
    format: str
    n_prompts: int
    n_rollouts: int
    train: dict[str, Any] = field(default_factory=dict)  # the miner's values; apply with Recipe.for_miner(train)
    # v4 only: five {"train": {...}} slots, padded with empty recipes so the
    # ticket length does not reveal the submitted stage count. The private
    # frozen object is re-admitted at train time; its recipe overrides are
    # checked against the matching slots before any stage can execute.
    LEFT_OUT_AT_DEFAULT = ("stages",)
    OMIT_EMPTY_FACTORY_DEFAULTS = ("stages",)
    stages: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _need(is_sha256(self.batch_sha256), "FrozenBatch.batch_sha256 must be a 64-hex sha256")


@dataclass(frozen=True)
class Entry(Record):
    """One admitted seat of a round. A lower ``queue_pos`` was queued earlier and wins ties."""

    queue_pos: int
    reg: Registration
    batch: FrozenBatch

    def __post_init__(self) -> None:
        _need(self.queue_pos >= 0, "queue_pos must be zero or more")
        _need(self.batch.hotkey == self.reg.hotkey, "the frozen batch belongs to another hotkey")


@dataclass(frozen=True)
class LoRARef(Record):
    """An applied LoRA, as recorded in the head."""

    lora_hash: str
    round_id: str
    miner_hotkey: str
    miner_uid: int
    batch_sha256: str
    recipe_id: str
    rank: int


@dataclass(frozen=True)
class HeadVersion(Record):
    """The head M: a base checkpoint plus an ordered list of applied LoRAs.

    ``version_id`` is the sha256 of the canonical JSON of every other field.
    A ``HeadVersion`` with a wrong id cannot be built.
    """

    version_id: str
    parent_version_id: str | None
    base_hash: str  # manifest digest of the bf16 base files
    base_fp32_master_digest: str  # digest of the fp32 master the next fold must start from
    loras: tuple[LoRARef, ...]
    folded: bool  # True when the last winner is merged into the base and ``loras`` is empty
    round_id: str
    applied_at: int

    def __post_init__(self) -> None:
        if self.version_id != self.expected_id():
            raise VerifyError(f"head version id {self.version_id[:12]} does not match its content")
        _need(self.folded == (not self.loras), "folded must be true exactly when no LoRA is stacked")

    def expected_id(self) -> str:
        body = self.to_dict()
        del body["version_id"]
        return digest(body)

    @classmethod
    def make(
        cls,
        *,
        parent_version_id: str | None,
        base_hash: str,
        base_fp32_master_digest: str,
        loras: tuple[LoRARef, ...],
        round_id: str,
        applied_at: int,
    ) -> HeadVersion:
        body = dict(
            parent_version_id=parent_version_id,
            base_hash=base_hash,
            base_fp32_master_digest=base_fp32_master_digest,
            loras=tuple(loras),
            folded=not loras,
            round_id=round_id,
            applied_at=applied_at,
        )
        return cls(version_id=digest(to_jsonable(body)), **body)


@dataclass(frozen=True)
class HeadManifest(Record):
    """What a box or a miner downloads to fetch a head and check every file."""

    head: HeadVersion
    base_files: dict[str, str]  # {file name: sha256} of the bf16 base
    master_files: dict[str, str]  # {file name: sha256} of the fp32 master, stored apart from the base
    lora_files: dict[str, dict[str, str]]  # {lora_hash: {file name: sha256}} for each stacked LoRA

    def __post_init__(self) -> None:
        if manifest_digest(self.base_files) != self.head.base_hash:
            raise VerifyError("base files do not hash to the head's base_hash")
        stacked = [ref.lora_hash for ref in self.head.loras]
        if sorted(stacked) != sorted(self.lora_files):
            raise VerifyError("the manifest's LoRA files do not match the head's LoRA list")
        for lora_hash, files in self.lora_files.items():
            if manifest_digest(files) != lora_hash:
                raise VerifyError(f"files of LoRA {lora_hash[:12]} do not hash to its id")
        _need(bool(self.master_files), "a head manifest must list the fp32 master files")


@dataclass(frozen=True)
class Draw(Record):
    """The public task draw of a round. Looks are prefixes of ``task_ids``."""

    snapshot_id: str  # the IRT snapshot the draw was made from
    round_seed: str  # public seed of the round
    task_ids: tuple[str, ...]  # in evaluation order
    weights: tuple[float, ...]  # sampling weight of each task (1 / inclusion probability)
    # Anchors (``sn120_v2.anchors``): retired easy tasks interleaved into ``task_ids`` with weight 1.0. They are
    # evaluated like any task but never enter delta, IRT, rotation or confirmation. ``anchor_p`` is the measured
    # head record pass rate of each anchor at open. Omitted while empty: every earlier draw keeps its JSON and digest.
    LEFT_OUT_AT_DEFAULT = ("anchor_ids", "anchor_p")
    anchor_ids: tuple[str, ...] = ()
    anchor_p: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _need(len(self.task_ids) >= 1, "a draw needs at least one task")
        _need(len(self.task_ids) == len(self.weights), "a draw needs one weight per task")
        _need(len(set(self.task_ids)) == len(self.task_ids), "a draw must not repeat a task")
        _need(all(math.isfinite(w) and w > 0 for w in self.weights), "sampling weights must be positive numbers")
        _need(len(self.anchor_ids) == len(self.anchor_p), "a draw needs one record pass rate per anchor")
        _need(len(set(self.anchor_ids)) == len(self.anchor_ids) and set(self.anchor_ids) <= set(self.task_ids),
              "anchors must be distinct tasks of the draw")
        _need(len(self.anchor_ids) < len(self.task_ids), "a draw needs at least one gate task besides its anchors")
        _need(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in self.anchor_p), "anchor record pass rates must be in [0, 1]")


@dataclass(frozen=True)
class TrainReport(Record):
    """What the trainer measured while it made one LoRA."""

    seed: int
    steps: int
    loss: float
    step_norm: float  # norm of the adapter update; the step-size bound applies to this
    tokens: int
    wall_s: float
    gpu_class: str
    image_digest: str
    norm_before_cap: float = 0.0  # norm of the update before recipe.global_norm_cap cut it; 0 = not reported
    truncated_rows: int = 0  # rows cut at a training token cap
    dropped_rows: int = 0  # rows with no output token left after the cut
    # Tagged form of a non-finite value. JSON never carries NaN/Infinity; judging makes these charged null updates.
    LEFT_OUT_AT_DEFAULT = ("step_norm_nonfinite", "norm_before_cap_nonfinite")
    step_norm_nonfinite: str = ""
    norm_before_cap_nonfinite: str = ""

    def __post_init__(self) -> None:
        for name, tag in (("step_norm", self.step_norm_nonfinite), ("norm_before_cap", self.norm_before_cap_nonfinite)):
            if tag:
                _need(tag in ("nan", "inf", "-inf") and getattr(self, name) == 0.0,
                      f"{name}_nonfinite must tag a zero placeholder")
                object.__setattr__(self, name, {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}[tag])

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        for name in ("step_norm", "norm_before_cap"):
            value = getattr(self, name)
            if not math.isfinite(value):
                data[name] = 0.0
                data[f"{name}_nonfinite"] = "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
        return data


@dataclass(frozen=True)
class LoRAArtifact(Record):
    """One trained LoRA and where its files are. ``lora_hash`` is the manifest digest of ``files``."""

    lora_hash: str
    files: dict[str, str]  # {file name: sha256}
    sizes: dict[str, int]  # {file name: bytes}
    prefix: str  # object-store prefix: each file is at <prefix>/<file name>
    head_version_id: str
    batch_sha256: str
    recipe_id: str
    rank: int
    alpha: float
    target_modules: tuple[str, ...]
    report: TrainReport

    def __post_init__(self) -> None:
        if manifest_digest(self.files) != self.lora_hash:
            raise VerifyError("LoRA files do not hash to lora_hash")
        _need(sorted(self.sizes) == sorted(self.files), "a LoRA needs one size per file")


@dataclass(frozen=True)
class TrainRequest(Record):
    """Train one bounded LoRA from one frozen batch on the pinned head."""

    round_id: str
    head: HeadVersion
    entry: Entry
    params: Params  # pinned snapshot: recipe and caps
    seed: int
    gpu_ids: tuple[int, ...]
    out_prefix: str  # object-store prefix where the LoRA files must be written


@dataclass(frozen=True)
class EvalRequest(Record):
    """Score null M and the given LoRAs on one look's tasks, with the round's seeds and caps."""

    round_id: str
    head: HeadVersion
    loras: tuple[LoRAArtifact, ...]  # null M is always scored too
    task_ids: tuple[str, ...]  # the tasks of this look only
    round_seed: str  # rollout seeds come from sampling.rollout_seed(round_seed, task_id, j)
    look: int
    params: Params  # pinned snapshot: decode settings and caps
    deadline: int = 0  # Unix seconds; past it the evaluator gives up with InfraError and the chunk is not used. 0 = none
    batches: int = 0  # entries of the box's ticket, trained or not: the size of the servers' LoRA table. 0 = not given: max_loras_per_box


@dataclass(frozen=True)
class EvalChunk(Record):
    """Outcomes of one look. Keys are ``NULL_MODEL`` and each ``lora_hash``."""

    look: int
    task_ids: tuple[str, ...]
    outcomes: dict[str, tuple[str, ...]]  # per model: one string per sample index, one code per task
    image_digest: str

    def __post_init__(self) -> None:
        _need(NULL_MODEL in self.outcomes, "an eval chunk must score null M")
        for model, strings in self.outcomes.items():
            check_outcomes(strings, len(self.task_ids), f"eval chunk model {model[:12]}")
            _need(all(NOT_RUN not in text for text in strings), "an eval chunk must score every task it was given")


@dataclass(frozen=True)
class FoldArtifact(Record):
    """A folded head: the stacked LoRAs merged into a new bf16 base and a new fp32 master."""

    parent_version_id: str
    base_hash: str
    base_files: dict[str, str]  # at <prefix>/base/<file name>
    base_fp32_master_digest: str
    master_files: dict[str, str]  # at <prefix>/master/<file name>
    prefix: str
    image_digest: str

    def __post_init__(self) -> None:
        if manifest_digest(self.base_files) != self.base_hash:
            raise VerifyError("folded base files do not hash to base_hash")
        _need(is_sha256(self.base_fp32_master_digest) and bool(self.master_files), "a fold needs its fp32 master")


@dataclass(frozen=True)
class PendingKing(Record):
    """A crown awaiting the next round's fresh paired comparison, and not yet eligible for payout.

    Legacy (``deferred`` false): the crown is already installed. ``new_version_id`` is the installed stacked head
    and ``parent_version_id`` the old head that the next round scores again.

    ``deferred`` (``merge_after_confirm``): nothing is installed. ``parent_version_id`` is the head the crown's LoRA
    is re-tested on, and stays the head until the re-test. ``stacked`` is that head with the LoRA stacked and
    ``candidate`` its fold: the next round scores ``candidate`` against the unchanged head, and only a confirmation
    appends ``stacked`` and ``candidate`` to the head chain. ``new_version_id`` names ``stacked``.
    """

    LEFT_OUT_AT_DEFAULT = ("deferred", "stacked", "candidate")

    uid: int
    hotkey: str
    crown_round_id: str
    parent_version_id: str
    new_version_id: str
    batch_sha256: str
    applied_at: int
    z: float = 0.0
    deferred: bool = False
    stacked: HeadManifest | None = None
    candidate: HeadManifest | None = None

    def __post_init__(self) -> None:
        _need(type(self.deferred) is bool, "deferred must be true or false")
        if not self.deferred:
            _need(self.stacked is None and self.candidate is None, "only a deferred crown carries candidate manifests")
            return
        stacked, candidate = self.stacked, self.candidate
        _need(stacked is not None and candidate is not None, "a deferred crown names its stacked head and its fold")
        _need(stacked.head.version_id == self.new_version_id and stacked.head.parent_version_id == self.parent_version_id
              and len(stacked.head.loras) == 1 and stacked.head.round_id == self.crown_round_id,
              "a deferred crown's stacked head is its one LoRA on the head it is re-tested on")
        _need(candidate.head.folded and candidate.head.parent_version_id == self.new_version_id,
              "a deferred crown's candidate is the fold of its stacked head")


@dataclass(frozen=True)
class Carried(Record):
    """SPRT running score: an entry carried to later rounds with its running evidence (``sn120_v2.sprt.Track``).

    ``batch`` is a private pinned copy of the entry's frozen batch (``batch.uri`` names it; its sha256 is checked at
    every open). Its registration was charged in its first round; a carried seat is never charged again. Nothing of a
    carried entry is public but its uid, first round, rounds, score and pooled delta. Nothing is paid until it crowns.
    """

    LEFT_OUT_AT_DEFAULT = ("sum_w", "sum_wd")

    reg: Registration
    batch: FrozenBatch
    first_round_id: str
    score: float = 0.0  # S: the running log-likelihood ratio since its first round or its last restart
    rounds: int = 0  # k: rounds that added a step to S
    sum_delta: float = 0.0
    sum_var: float = 0.0  # sum of se^2 over those rounds
    last_z: float | None = None
    misses: int = 0  # consecutive rounds with no decision for it
    # The is-better statistics I = sum 1/v and Y = sum (z * se)/v over the same rounds. None (left out of the JSON): a
    # record written before they were kept; ``sn120_v2.state.sprt_track`` backfills them from the entry's own rounds.
    sum_w: float | None = None
    sum_wd: float | None = None

    def __post_init__(self) -> None:
        _need(self.batch.hotkey == self.reg.hotkey, "a carried entry's pinned batch belongs to another hotkey")
        _need((self.sum_w is None) == (self.sum_wd is None), "a carried entry has both sum_w and sum_wd or neither")
        _need(type(self.rounds) is int and self.rounds >= 0 and type(self.misses) is int and self.misses >= 0,
              "carried rounds and misses must be integers of at least 0")

    @property
    def uid(self) -> int:
        return self.reg.uid

    @property
    def hotkey(self) -> str:
        return self.reg.hotkey

    @property
    def batch_sha256(self) -> str:
        return self.batch.batch_sha256

    @property
    def track(self):  # -> sprt.Track (imported lazily: sprt has no record types)
        from .sprt import Track

        return Track(self.score, self.rounds, self.sum_delta, self.sum_var, self.last_z, self.misses, self.sum_w, self.sum_wd)

    def with_track(self, track) -> "Carried":
        return replace(self, score=track.score, rounds=track.rounds, sum_delta=track.sum_delta, sum_var=track.sum_var,
                       last_z=track.last_z, misses=track.misses, sum_w=track.sum_w, sum_wd=track.sum_wd)

    def public(self, tau: float | None = None) -> dict[str, Any]:
        """The only public facts of a carried entry (mining.json ``sprt.carried``). With ``tau`` (the is-better test) the
        score is M+ of its evidence, which it must have (``sn120_v2.state.sprt_track``); otherwise the Wald S."""
        score = self.score
        if tau is not None:
            from .sprt import mixture_plus

            _need(self.sum_w is not None, "an is-better score needs the carried entry's sum_w and sum_wd")
            score = mixture_plus(self.sum_wd, self.sum_w, tau)
        return {"uid": self.reg.uid, "first_round_id": self.first_round_id, "rounds": self.rounds, "score": score,
                "pooled_delta": self.track.pooled_delta}


@dataclass(frozen=True)
class ParentEval(Record):
    """The exact old merged head to score in the confirming round."""

    pending: PendingKing
    manifest: HeadManifest | None = None  # None is an explicit unavailable-parent no_decision, never a confirmation


@dataclass(frozen=True)
class Confirmation(Record):
    """Public, fresh matched-sample comparison of the installed new head and its old parent."""

    parent_version_id: str
    pending_round_id: str
    pending_uid: int
    new_version_id: str
    delta: float = 0.0
    se: float = 0.0
    z: float = 0.0
    new_pass_rate: float = 0.0
    old_pass_rate: float = 0.0
    n_tasks: int = 0
    excluded_training_prompts: int = 0
    confirmed: bool = False
    reason: str = ""
    # merge_after_confirm: this confirmation merged the deferred crown into the head. Omitted while false.
    LEFT_OUT_AT_DEFAULT = ("merged",)
    merged: bool = False


@dataclass(frozen=True)
class RoundTicket(Record):
    """Everything one box needs to run its leased part of a round. Its digest pins all of it."""

    round_id: str
    lease_id: str
    box_id: str
    head: HeadVersion
    params: Params
    draw: Draw
    entries: tuple[Entry, ...]
    issued_at: int
    expires_at: int
    LEFT_OUT_AT_DEFAULT = ("parent",)
    parent: ParentEval | None = None  # old parent head for the previous crown's fresh confirmation; omitted when absent

    def __post_init__(self) -> None:
        _need(len(self.entries) >= 1, "a ticket needs at least one entry")
        positions = [entry.queue_pos for entry in self.entries]
        _need(positions == sorted(set(positions)), "ticket entries must be in queue order, without repeats")
        _need(self.expires_at > self.issued_at, "a lease must expire after it is issued")

    @classmethod
    def from_json(cls, raw: bytes | str) -> RoundTicket:
        """A ticket that is read back keeps the hash of its stored bytes as its seal.

        A later version of the code may add a field to ``Params`` or to a
        ticket type. The stored ticket of a round that is still open then
        still matches the seal in the journal, and its result still answers it.
        """
        ticket = super().from_json(raw)
        object.__setattr__(ticket, "_sealed", sha256_hex(raw if isinstance(raw, bytes) else raw.encode()))
        return ticket

    def digest(self) -> str:
        return getattr(self, "_sealed", "") or super().digest()


KL_FIELDS = ("kl_seq", "kl_seq_se", "kl_tok", "kl_k", "kl_tokens")


def check_kl(record: Any, what: str, prefix: str = "") -> None:
    """The five measurement fields are present together and physically meaningful."""
    def value(name):
        return getattr(record, prefix + name)

    present = {name for name in KL_FIELDS if value(name) is not None}
    _need(not present or present == set(KL_FIELDS), f"{what}: KL fields must be present together")
    for name in ("kl_seq", "kl_seq_se", "kl_tok"):
        metric = value(name)
        _need(metric is None or (type(metric) in (int, float) and math.isfinite(metric) and metric >= 0), f"{what}: {name} must be finite and nonnegative")
    if present:
        _need(type(value("kl_k")) is int and value("kl_k") >= 1, f"{what}: kl_k must be a positive integer")
        _need(type(value("kl_tokens")) is int and value("kl_tokens") >= value("kl_k"), f"{what}: kl_tokens must cover every sampled rollout")
    if isinstance(record, EntryResult):
        _need(not present or record.status == SCORED, "only a scored entry carries KL measurements")


@dataclass(frozen=True)
class EntryResult(Record):
    """What a box reports for one entry."""

    queue_pos: int
    status: str  # SCORED, NO_DECISION, SKIP, NOT_TRAINED, NOT_SCORED or TIMED_OUT
    reason: str = ""
    lora: LoRAArtifact | None = None
    outcomes: tuple[str, ...] = ()  # one string per sample index over the round's task order
    eliminated_at_look: int | None = None
    attempts: int = 1
    LEFT_OUT_AT_DEFAULT = ("tested_base_hash", "tested_fold_kernel", "kl_seq", "kl_seq_se", "kl_tok", "kl_k", "kl_tokens")
    tested_base_hash: str = ""
    tested_fold_kernel: str = ""
    kl_seq: float | None = None
    kl_seq_se: float | None = None
    kl_tok: float | None = None
    kl_k: int | None = None
    kl_tokens: int | None = None

    def __post_init__(self) -> None:
        _need(self.status in (SCORED, NO_DECISION, SKIP, NOT_TRAINED, NOT_SCORED, TIMED_OUT), f"unknown entry status {self.status!r}")
        _need((self.status == SCORED) == (self.lora is not None), "exactly the scored entries carry a LoRA")
        _need(self.status == SCORED or bool(self.reason), "a no_decision or skip entry must give a reason")
        check_kl(self, "entry")

    @property
    def counted_for_seat(self) -> bool:
        """True for the one box failure that is counted for a seat: the batch had the whole training time and did not finish.

        A training job that failed is never counted: out of memory, a crash of the job, any other error.
        The box cannot tell whether the box or the file caused it, so the seat does not pay for it.
        Only results from before ``TIMED_OUT`` carry this reason; a timed-out entry is charged, not counted.
        """
        return self.status == NO_DECISION and self.reason.startswith(OUT_OF_TIME)


@dataclass(frozen=True)
class BoxResult(Record):
    """The sealed result of one lease. Its digest is the seal. The box never picks the winner."""

    LEFT_OUT_AT_DEFAULT = (*tuple(f"null_{name}" for name in KL_FIELDS), "parent_outcomes", "parent_error")

    round_id: str
    lease_id: str
    box_id: str
    ticket_digest: str  # digest of the ticket this result answers
    head_version_id: str  # the head the box trained and scored against
    image_digest: str
    null_outcomes: tuple[str, ...]  # null M over the round's task order
    entries: tuple[EntryResult, ...]
    started_at: int
    finished_at: int
    stopped_at_limit: bool = False  # the round's time limit ended the scoring before the full draw
    phase_s: dict[str, int] = field(default_factory=dict)  # wall seconds of each phase on the box: training, evaluation
    null_kl_seq: float | None = None
    null_kl_seq_se: float | None = None
    null_kl_tok: float | None = None
    null_kl_k: int | None = None
    null_kl_tokens: int | None = None
    parent_outcomes: tuple[str, ...] = ()  # null_samples fresh strings; historical one-sample results remain readable
    parent_error: str = ""  # parent-only infrastructure failure; ordinary entry judging remains valid

    def __post_init__(self) -> None:
        check_kl(self, "null", prefix="null_")


@dataclass(frozen=True)
class Score(Record):
    """One LoRA against the king, with optional field-relative final-look measurements."""

    LEFT_OUT_AT_DEFAULT = ("field_delta", "field_se", "field_z", "anchor_delta", "anchor_se", "anchor_z",
                           "anchor_n_scored", "anchor_king_pass", "anchor_entry_pass", "anchor_check")

    n_tasks: int  # tasks this LoRA was scored on
    delta: float  # weighted mean of (LoRA pass rate - null M pass rate) per task
    se: float  # standard error of delta
    z: float  # delta / se, and 0.0 when se is 0
    pass_rate: float
    null_pass_rate: float
    cap_rate: float  # share of this LoRA's rollouts that hit the token cap
    null_cap_rate: float
    cover: float  # share of this LoRA's rollouts that resolved without an infrastructure error
    eligible: bool
    reasons: tuple[str, ...] = ()  # why it is not eligible; empty when it is
    field_delta: float | None = None
    field_se: float | None = None
    field_z: float | None = None
    # Paired estimate over the scored anchors only (never part of delta); None when the round has no anchors.
    anchor_delta: float | None = None
    anchor_se: float | None = None
    anchor_z: float | None = None
    anchor_n_scored: int | None = None
    anchor_king_pass: float | None = None
    anchor_entry_pass: float | None = None
    anchor_check: str = ""  # "passed", "vetoed" or "not evaluated: ..." (fail-open)


@dataclass(frozen=True)
class EntryDecision(Record):
    """The controller's decision for one entry."""

    LEFT_OUT_AT_DEFAULT = KL_FIELDS

    queue_pos: int
    uid: int
    hotkey: str
    registration_block: int
    batch_sha256: str
    status: str  # WINNER, LOST, DUPLICATE, NULL_UPDATE, TIMED_OUT, NO_DECISION, SKIP, NOT_TRAINED or NOT_SCORED
    reason: str = ""
    lora_hash: str = ""
    score: Score | None = None
    eliminated_at_look: int | None = None
    kl_seq: float | None = None
    kl_seq_se: float | None = None
    kl_tok: float | None = None
    kl_k: int | None = None
    kl_tokens: int | None = None

    def __post_init__(self) -> None:
        _need(self.status in (WINNER, LOST, DUPLICATE, NULL_UPDATE, TIMED_OUT, NO_DECISION, SKIP, NOT_TRAINED, NOT_SCORED), f"unknown decision status {self.status!r}")
        check_kl(self, "decision")

    @property
    def charged(self) -> bool:
        """True when the entry's registration is used up, including a copy, a null update or a timed-out batch."""
        return self.status in (WINNER, LOST, DUPLICATE, NULL_UPDATE, TIMED_OUT)


@dataclass(frozen=True)
class RoundDecision(Record):
    """The settled outcome of a round. At most one winner. No winner means M stays."""

    round_id: str
    head_version_id: str
    winner_queue_pos: int | None
    entries: tuple[EntryDecision, ...]
    n_tasks: int
    null_pass_rate: float
    null_cap_rate: float
    reason: str = ""
    # Public evidence only: keeper/dropped identities, SHA, stage, similarity and first_seen; never batch content.
    LEFT_OUT_AT_DEFAULT = ("duplicate_clusters", "sprt")
    duplicate_clusters: tuple[dict[str, Any], ...] = ()
    # SPRT running score: every tracked seat's outcome (``sn120_v2.sprt.outcome_row``); empty when the mode is off.
    sprt: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        winners = [entry.queue_pos for entry in self.entries if entry.status == WINNER]
        expected = [] if self.winner_queue_pos is None else [self.winner_queue_pos]
        _need(winners == expected, "a round decision has at most one winner, named by winner_queue_pos")

    @property
    def winner(self) -> EntryDecision | None:
        return next((entry for entry in self.entries if entry.status == WINNER), None)


@dataclass(frozen=True)
class King(Record):
    """A round winner that was applied to the head."""

    uid: int
    hotkey: str  # the hotkey that earned it; it is paid only while still registered on ``uid``
    round_id: str  # a v2 round id, or "v1-e<epoch>" for a king imported at cutover
    head_version_id: str  # the head this king produced; "" for an imported king
    applied_at: int
    z: float = 0.0


@dataclass(frozen=True)
class QueueEntry(Record):
    """One waiting seat and its queue flags."""

    reg: Registration
    leased: bool = False  # in an open round now
    front: bool = False  # sent back to the front after a no_decision
    demoted: bool = False  # moved to the back: no valid file for too long
    infra_attempts: int = 0  # how many no_decision outcomes this seat has had
    held: bool = False  # parked for the operator after too many no_decision outcomes


@dataclass(frozen=True)
class WeightReceipt(Record):
    """Result of one attempt to set chain weights."""

    status: str  # "set" or "deferred"
    block: int
    reason: str = ""

    def __post_init__(self) -> None:
        _need(self.status in ("set", "deferred"), f"unknown weight receipt status {self.status!r}")


@dataclass(frozen=True)
class V1Import(Record):
    """State carried over from v1 at cutover, already checked by the cutover import."""

    source: str  # what was read, for the journal
    chain_block: int
    kings: tuple[King, ...]  # oldest first
    served_regs: tuple[tuple[int, int], ...]  # (uid, registration_block) seats that already had their turn
    served_hotkeys: tuple[str, ...]  # hotkeys that already had their turn
    demoted: tuple[tuple[int, int], ...] = ()  # seats v1 had moved to the back
    front: tuple[tuple[int, int], ...] = ()  # seats v1 owed a retry ahead of the queue
