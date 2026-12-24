# Generator task quality gate

`gate.py` is a stdlib-only, fail-closed policy and state tool for SN120 generator
judge requests. It requires Python 3.10 or newer. It neither calls an LLM nor
writes the production ledger: the box loop supplies request JSONL and verdict
JSONL, then ingests the final verdicts emitted here.

Judge A is the first independent sample and Judge B the second. The same relay
can run both. This tool only consumes their public rows.

## Policy

| Judge A | Judge B | Result |
|---|---|---|
| Missing or `undecided` | Any | No row; pending A |
| Any reject, including `low_confidence`, `format_mismatch`, `trivial`, or `bad_key` | Not run | Final A reject row |
| Pass (`ok`, `high`/`medium`) | Missing or `undecided` | No row; cached A pass, pending B |
| Pass | Any reject | Final B reject row, including B's category |
| Pass | Pass | Final pass copied from A; confidence is the lower of A and B |

`high > medium`. No other combination can produce a pass. There is no
single-sample pass path.

An isolated undecided response increments that judge's consecutive undecided
count. A conclusive response resets that judge's count. At
`--max-undecided N` (default 3), planning gives up and finalization emits a
reject with category `undecided`, so a poison task cannot loop forever. The
`GEN_QUALITY_GATE_MAX_UNDECIDED` environment variable or `--max-undecided` can
change the planning limit; explicit CLI values take precedence over the
variable.

To distinguish a judge outage from isolated poison tasks, an absorbed batch of
at least 10 valid, current rows with at least 50% undecided responses is an
**outage**. It increments `outage_batches`, but does **not** increment per-task
attempts or start the per-task retry gap. The latest outage causes status
`BREACH` with reason `judge outage`. Degraded batches below the outage
threshold still consume attempts; 20 or more rows above `--degraded-rate`
(default 0.25) also breach status.

### Request and verdict validation

Requests are keyed by `<id>|<content_sha>`. Verdicts must have exactly the six
public keys `category`, `confidence`, `content_sha`, `guard_version`, `id`, and
`verdict`. A pass must have category `ok` and confidence `high` or `medium`; a
reject must have a non-empty, non-`ok` category.

- Rows not in the current request set are ignored and counted as `stale`.
- When `--guard-version` is supplied, other versions are ignored and counted as
  `version_mismatch`.
- Empty, missing, unreadable, or torn verdict files never crash the tool and
  never admit a task. Valid rows before a torn row can still be absorbed;
  missing evidence stays pending.
- Duplicate verdicts replace the cached row for that judge. This allows a later
  conclusive retry to replace an undecided row. Already finalized tasks do not
  change.

## State

`--state PATH` is one atomically replaced JSON file (temporary file, flush,
`fsync`, and rename). State entries contain:

- `a`, `b`: cached public verdict rows or `null`;
- `undecided_a`, `undecided_b`: consecutive isolated undecided counts;
- `last_undecided_at`: last isolated undecided timestamp, used to throttle
  retries; `null` after a conclusive result;
- `first_seen`: UTC timestamp when the request key entered state;
- `final`, `finalized_at`: final row and UTC finalization timestamp, or `null`.

All timestamps use `YYYY-MM-DDTHH:MM:SSZ`. A missing state starts empty. A
corrupt state is moved to `PATH.corrupt-<UTC timestamp>`, reported on stderr,
and replaced by empty state without silently treating absent evidence as a
pass. If the corrupt file cannot be preserved, the command fails instead of
overwriting it.

Planning omits an undecided task until `--retry-gap-s` has elapsed (default 900
seconds). Use `--retry-gap-s 0` only when an immediate retry is intended.
Outage batches remain immediately retryable. A plan tag is the first 12 hex
characters of the output SHA-256, followed by the maximum attempt count among
included tasks; therefore a new undecided attempt cannot reuse the previous
job tag.

## CLI

Each successful command prints exactly one JSON object on stdout. Diagnostics
go to stderr.

```sh
python3 ops/gen_quality_gate/gate.py plan-a \
  --req REQ.jsonl --state STATE.json --out REQ_A.jsonl \
  [--max-undecided 3] [--retry-gap-s 900]
python3 ops/gen_quality_gate/gate.py absorb-a \
  --req REQ.jsonl --verdicts A.jsonl --state STATE.json [--guard-version V]
python3 ops/gen_quality_gate/gate.py plan-b \
  --req REQ.jsonl --state STATE.json --out REQ_B.jsonl \
  [--max-undecided 3] [--retry-gap-s 900]
python3 ops/gen_quality_gate/gate.py absorb-b \
  --req REQ.jsonl --verdicts B.jsonl --state STATE.json [--guard-version V]
python3 ops/gen_quality_gate/gate.py finalize \
  --req REQ.jsonl --state STATE.json --out FINAL.jsonl --all \
  [--stats STATS.jsonl] [--status STATUS.json] \
  [--stall-s 21600] [--degraded-rate 0.25]
python3 ops/gen_quality_gate/gate.py gc --state STATE.json --keep-days 14
```

`plan-a` selects requests without conclusive cached A evidence. `plan-b`
selects requests with an A pass and no conclusive cached B evidence. Both skip
finalized tasks and throttled retries. Their summaries contain `n`, `tag`, and
`gave_up`.

`absorb-a`/`absorb-b` validate and cache evidence, update attempts and outage
metadata, and resolve conclusive decisions. Their summaries include absorbed,
undecided, ignored, stale, version-mismatch, and outage counts.

`finalize` **only emits rows for `(id, content_sha)` pairs in its current
`--req` file**, never other entries in state:

- `--all` emits every finalized row in that request set, including rows
  finalized in earlier runs. This is the cheap, normal path for retrying ingest
  against a freshly exported reserve request set. Production ingest remains
  responsible for idempotent consumption.
- Without `--all`, only newly finalized rows are emitted. Subsequent calls do
  not replay them. A small internal emission cursor preserves rows resolved by
  absorb or give-up planning until their request next reaches finalize.

Final JSONL rows have sorted keys, one row per line. The summary includes
`counts` (also available as `categories`) for emitted final categories,
`n_pass`, `n_reject`, `reject_rate`, `a_counts`, `b_counts`, `b_disagree`,
`b_disagree_rate`, undecided counts, pending counts, oldest pending age,
validation counters, and `outage_batches`. `b_disagree_rate` is A-pass/B-reject
decisions divided by conclusive B responses following an A pass; undecided B
responses are excluded from its denominator.

`--stats` appends that summary with an `at` timestamp as one JSON line.
`--status` atomically writes `status`, `checked_at`, `reasons`, `pending_a`,
`pending_b`, `oldest_pending_age_s`, and `outage_batches`. Pending status and
age cover the **whole state**, not only the current request file. Status is
`BREACH` when the oldest pending task exceeds `--stall-s`, the latest batch is
an outage, or the latest batch has at least 20 rows and its undecided ratio is
strictly greater than `--degraded-rate`.

`gc` removes only finalized entries whose `finalized_at` is older than the
retention period. It retains pending tasks and recent finalized tasks.

## Failure modes

- **Missing/torn evidence or judge failure:** no pass is inferred; unresolved
  tasks remain pending.
- **Judge-wide outage:** no retry attempts are consumed; status reports an
  outage.
- **Repeated isolated undecided responses:** bounded retries, then final
  reject `undecided`.
- **A/B disagreement:** B's reject is preserved, including its category and
  confidence; A's pass cannot override it.
- **Crash while writing state or output:** atomic replacement avoids exposing
  partial JSON files; rerun planning/absorption/finalization with the same
  evidence.
- **Corrupt state:** preserve the corrupt file, log, and restart empty. External
  ledger and request history can be used by the operator to reconstruct work.

**`bad_key` is always rejected. There is no automatic re-key.** Re-keying
changes `content_sha` and requires validator-side support; this tool must not
turn it into a new task or bypass consensus.

## Tests

The tests use pytest and temporary paths only; no network or credentials are
required.

```sh
python3 -m pytest ops/gen_quality_gate -q
```

Coverage includes every reject category, confidence reduction, retry limits,
outages, retry throttling, missing/torn inputs, stale/version mismatches,
request-scoped idempotent finalization, corrupt-state recovery, atomic writes,
statistics, status breaches, retention, and randomized A/B combinations.
